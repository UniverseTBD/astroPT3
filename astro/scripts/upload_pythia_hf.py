#!/usr/bin/env python3
"""Upload Pythia-schedule HF checkpoints to a Hugging Face Hub model repository.

Supports both single-file (``model.safetensors``) and sharded
(``model-*.safetensors`` + ``model.safetensors.index.json``) HF checkpoints.

By default (post-run publish), publishes the final step (and optional ``README.md``)
to ``main``, aligns ``step{final:06d}`` to ``main``, and uploads each earlier step to
its own zero-padded branch ``step{step:06d}``. With ``--no-main`` (mid-run periodic
offload), uploads every discovered step strictly to its ``step{step:06d}`` branch
without modifying ``main``.

Idempotent and rate-limit aware: checks remote branch commits before uploading,
retries HTTP 429/5xx honoring ``Retry-After``, and (when cleanup flags are passed)
deletes local directories only after verifying the step is committed on the target
Hub repository.

Usage::

    python astro/scripts/upload_pythia_hf.py --hf-dir /path/to/hf --repo-id org/astropt3-85m
    python astro/scripts/upload_pythia_hf.py --hf-dir /path/to/hf --repo-id org/astropt3-7b \
        --no-main --delete-hf-after-upload --delete-source-ckpts /path/to/ckpts --keep-full 2
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError


def call_with_retry(fn, desc: str, *, max_attempts: int = 8, sleep_fn=time.sleep):
    """Execute ``fn`` with exponential backoff and ``Retry-After`` support on 429/5xx."""
    delay = 5.0
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except HfHubHTTPError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in (429, 500, 502, 503, 504) and attempt < max_attempts:
                retry_after = None
                if getattr(exc, "response", None) is not None:
                    ra = exc.response.headers.get("Retry-After")
                    if ra and ra.isdigit():
                        retry_after = float(ra)
                wait = max(delay, retry_after or 0.0)
                print(
                    f"[retry {attempt}/{max_attempts}] {desc}: HTTP {status}, sleeping {wait:.0f}s...",
                    flush=True,
                )
                sleep_fn(wait)
                delay = min(delay * 2.0, 300.0)
            else:
                raise


def hf_checkpoint_files(step_dir: Path) -> list[Path] | None:
    """Return ordered list of required HF checkpoint files, or None if incomplete."""
    config_path = step_dir / "config.json"
    if not config_path.is_file():
        return None
    single = step_dir / "model.safetensors"
    if single.is_file():
        return [config_path, single]
    index_path = step_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return None
    try:
        index = json.loads(index_path.read_text())
    except (OSError, ValueError):
        return None
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    shards = sorted({str(v) for v in weight_map.values()})
    shard_paths = [step_dir / shard for shard in shards]
    if not all(p.is_file() for p in shard_paths):
        return None
    return [config_path, index_path, *shard_paths]


def discover_hf_steps(hf_dir: Path) -> dict[int, Path]:
    """Return ``{step: step_dir}`` for all complete HF step directories in ``hf_dir``."""
    found: dict[int, Path] = {}
    if not hf_dir.is_dir():
        return found
    for entry in hf_dir.iterdir():
        if entry.is_dir() and entry.name.startswith("step") and entry.name[4:].isdigit():
            if hf_checkpoint_files(entry) is not None:
                found[int(entry.name[4:])] = entry
    return dict(sorted(found.items()))


def _protected_source_steps(source_ckpt_dir: Path, keep_full: int) -> tuple[int, set[int]] | None:
    """Return ``(latest_step, protected_steps)`` for Nanotron source ckpts, or None if unsafe."""
    if keep_full < 1:
        raise ValueError("keep_full must be >= 1 when deleting source checkpoints")
    latest_file = source_ckpt_dir / "latest.txt"
    if not latest_file.is_file():
        return None
    try:
        latest_step = int(latest_file.read_text().strip())
    except (OSError, ValueError):
        return None
    if latest_step <= 0:
        return None

    completed: list[int] = []
    for entry in source_ckpt_dir.iterdir():
        if not entry.is_dir() or not entry.name.isdigit():
            continue
        step = int(entry.name)
        if entry.name == str(step) and step <= latest_step:
            if (entry / "model").is_dir() and (entry / "model_config.json").is_file():
                completed.append(step)
    completed.sort()
    protected = set(completed[-keep_full:]) | {latest_step}
    return latest_step, protected


def _branch_name(step: int, pad_width: int) -> str:
    return f"step{step:0{pad_width}d}"


def _commit_ops_for_step(step_dir: Path, *, readme_path: Path | None = None) -> list[CommitOperationAdd]:
    files = hf_checkpoint_files(step_dir)
    if files is None:
        raise ValueError(f"Incomplete HF checkpoint directory: {step_dir}")
    ops: list[CommitOperationAdd] = []
    if readme_path is not None:
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_path)))
    for path in files:
        ops.append(CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path)))
    return ops


def upload_steps(
    hf_dir: Path,
    repo_id: str,
    *,
    private: bool = False,
    readme_path: Path | None = None,
    publish_main: bool = True,
    pad_width: int = 6,
    throttle_s: float = 0.5,
    delete_hf_after_upload: bool = False,
    delete_source_ckpts: Path | None = None,
    keep_full: int = 2,
    dry_run: bool = False,
    api: Any = None,
    sleep_fn=time.sleep,
) -> dict[str, list[int]]:
    """Upload complete HF step dirs to ``repo_id`` and optionally clean up verified steps."""
    if delete_source_ckpts is not None and keep_full < 1:
        raise ValueError("--keep-full must be >= 1 when --delete-source-ckpts is set")

    step_dirs = discover_hf_steps(hf_dir)
    if not step_dirs:
        raise SystemExit(f"No complete step* HF dirs found in {hf_dir}")
    steps = list(step_dirs)
    final_step = steps[-1]

    result: dict[str, list[int]] = {
        "uploaded": [],
        "skipped": [],
        "deleted_hf": [],
        "deleted_source": [],
    }

    if dry_run:
        result["uploaded"] = list(steps)
        if delete_hf_after_upload:
            result["deleted_hf"] = list(steps)
        if delete_source_ckpts is not None:
            guard = _protected_source_steps(delete_source_ckpts, keep_full)
            if guard is not None:
                latest_step, protected = guard
                result["deleted_source"] = [
                    s for s in steps if s <= latest_step and s not in protected and (delete_source_ckpts / str(s)).is_dir()
                ]
        return result

    if api is None:
        api = HfApi()

    call_with_retry(
        lambda: api.create_repo(
            repo_id=repo_id,
            repo_type="model",
            private=private,
            exist_ok=True,
        ),
        f"create_repo({repo_id})",
        sleep_fn=sleep_fn,
    )

    verified_remote: set[int] = set()
    if publish_main:
        final_dir = step_dirs[final_step]
        final_branch = _branch_name(final_step, pad_width)
        main_ops = _commit_ops_for_step(final_dir, readme_path=readme_path)
        main_msg = f"Upload final checkpoint (step {final_step})" + (" and model card" if readme_path else "")
        call_with_retry(
            lambda: api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                revision="main",
                operations=main_ops,
                commit_message=main_msg,
            ),
            "commit main",
            sleep_fn=sleep_fn,
        )
        call_with_retry(
            lambda: api.create_branch(
                repo_id=repo_id,
                repo_type="model",
                branch=final_branch,
                revision="main",
                exist_ok=True,
            ),
            f"create_branch({final_branch})",
            sleep_fn=sleep_fn,
        )
        verified_remote.add(final_step)
        result["uploaded"].append(final_step)

    refs = call_with_retry(
        lambda: api.list_repo_refs(repo_id=repo_id, repo_type="model"),
        "list_repo_refs",
        sleep_fn=sleep_fn,
    )
    existing_branches = {b.name for b in refs.branches}

    branch_steps = [s for s in steps if not (publish_main and s == final_step)]
    t0 = time.perf_counter()
    for idx, step in enumerate(branch_steps, 1):
        branch = _branch_name(step, pad_width)
        step_dir = step_dirs[step]
        expected_msg = f"Upload checkpoint step {step}"

        already_uploaded = False
        if branch in existing_branches:
            commits = call_with_retry(
                lambda b=branch: api.list_repo_commits(repo_id=repo_id, repo_type="model", revision=b),
                f"list_commits({branch})",
                sleep_fn=sleep_fn,
            )
            if commits and commits[0].title == expected_msg:
                already_uploaded = True
        else:
            call_with_retry(
                lambda b=branch: api.create_branch(
                    repo_id=repo_id,
                    repo_type="model",
                    branch=b,
                    revision="main",
                    exist_ok=True,
                ),
                f"create_branch({branch})",
                sleep_fn=sleep_fn,
            )
            existing_branches.add(branch)

        if already_uploaded:
            result["skipped"].append(step)
            verified_remote.add(step)
        else:
            ops = _commit_ops_for_step(step_dir)
            call_with_retry(
                lambda b=branch, o=ops, m=expected_msg: api.create_commit(
                    repo_id=repo_id,
                    repo_type="model",
                    revision=b,
                    operations=o,
                    commit_message=m,
                ),
                f"commit {branch}",
                sleep_fn=sleep_fn,
            )
            result["uploaded"].append(step)
            verified_remote.add(step)
            if len(result["uploaded"]) <= 5 or len(result["uploaded"]) % 10 == 0 or idx == len(branch_steps):
                dt = time.perf_counter() - t0
                print(
                    f"[{idx:3d}/{len(branch_steps)}] {branch} uploaded "
                    f"(uploaded={len(result['uploaded'])} skipped={len(result['skipped'])} elapsed={dt:.0f}s)",
                    flush=True,
                )
            if throttle_s > 0:
                sleep_fn(throttle_s)

        if delete_hf_after_upload and step in verified_remote and step_dir.is_dir():
            shutil.rmtree(step_dir)
            result["deleted_hf"].append(step)

    if delete_hf_after_upload and publish_main and final_step in verified_remote:
        final_dir = step_dirs[final_step]
        if final_dir.is_dir():
            shutil.rmtree(final_dir)
            result["deleted_hf"].append(final_step)

    if delete_source_ckpts is not None:
        guard = _protected_source_steps(delete_source_ckpts, keep_full)
        if guard is not None:
            latest_step, protected = guard
            for step in sorted(verified_remote):
                if step > latest_step or step in protected:
                    continue
                src_dir = delete_source_ckpts / str(step)
                if src_dir.is_dir():
                    shutil.rmtree(src_dir)
                    result["deleted_source"].append(step)

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", type=Path, required=True, help="Directory containing converted step* HF dirs")
    parser.add_argument("--repo-id", required=True, help="Target HF model repo (e.g. UniverseTBD/astropt3-85m)")
    parser.add_argument("--private", action="store_true", help="Create HF repo as private")
    parser.add_argument(
        "--readme",
        type=Path,
        default=None,
        help="Optional README.md to upload to main (auto-uses <hf-dir>/README.md if present)",
    )
    parser.add_argument(
        "--no-main",
        action="store_true",
        help="Upload every step to its stepXXXXXX branch without updating main (safe for mid-run offload)",
    )
    parser.add_argument("--pad-width", type=int, default=6, help="Zero-pad width for branch names (default: 6)")
    parser.add_argument("--throttle-s", type=float, default=0.5, help="Pause between branch commits in seconds")
    parser.add_argument(
        "--delete-hf-after-upload",
        action="store_true",
        help="Delete each local converted HF step dir after verified upload to --repo-id",
    )
    parser.add_argument(
        "--delete-source-ckpts",
        type=Path,
        default=None,
        help="Optional Nanotron checkpoints root; deletes verified uploaded steps older than --keep-full",
    )
    parser.add_argument(
        "--keep-full",
        type=int,
        default=2,
        help="Newest completed Nanotron checkpoints to protect when --delete-source-ckpts is set (>=1)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report planned actions without uploading or deleting")
    args = parser.parse_args(argv)

    readme_path = args.readme
    if readme_path is not None:
        if not readme_path.is_file():
            raise SystemExit(f"Missing README.md at {readme_path}")
    elif not args.no_main and (args.hf_dir / "README.md").is_file():
        readme_path = args.hf_dir / "README.md"

    res = upload_steps(
        args.hf_dir,
        args.repo_id,
        private=args.private,
        readme_path=readme_path,
        publish_main=not args.no_main,
        pad_width=args.pad_width,
        throttle_s=args.throttle_s,
        delete_hf_after_upload=args.delete_hf_after_upload,
        delete_source_ckpts=args.delete_source_ckpts,
        keep_full=args.keep_full,
        dry_run=args.dry_run,
    )
    prefix = "[dry-run] " if args.dry_run else ""
    print(f"{prefix}COMPLETE: https://huggingface.co/{args.repo_id} | {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
