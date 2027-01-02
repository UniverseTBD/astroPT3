#!/usr/bin/env python3
"""Upload Pythia-schedule HF checkpoints to a Hugging Face Hub model repository.

Supports single-file and sharded safetensors checkpoints. By default publishes the
newest step (and optional ``README.md``) to ``main``, aligns ``step{final:06d}`` to
``main``, and uploads earlier steps to ``step{step:06d}`` branches. With ``--no-main``
(mid-run offload), uploads every step strictly to its ``step{step:06d}`` branch.

Usage::

    python astro/scripts/upload_pythia_hf.py --hf-dir /path/to/hf --repo-id org/astropt3-85m
    python astro/scripts/upload_pythia_hf.py --hf-dir /path/to/hf --repo-id org/astropt3-7b \
        --no-main --delete-hf-after-upload --delete-source-ckpts /path/to/ckpts --keep-full 2
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from batch_convert_pythia_hf import hf_checkpoint_files  # noqa: E402
from prune_checkpoints import completed_steps, parse_protect_steps, read_latest_step  # noqa: E402

THROTTLE_S = 0.5


def call_with_retry(fn, desc: str, *, max_attempts: int = 8, sleep_fn=time.sleep):
    """Execute ``fn`` with exponential backoff and ``Retry-After`` support on 429/5xx."""
    delay = 5.0
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except HfHubHTTPError as exc:
            resp = getattr(exc, "response", None)
            status = getattr(resp, "status_code", None)
            if status not in (429, 500, 502, 503, 504) or attempt >= max_attempts:
                raise
            ra = resp.headers.get("Retry-After") if resp is not None else None
            wait = max(delay, float(ra) if ra and ra.isdigit() else 0.0)
            print(f"[retry {attempt}/{max_attempts}] {desc}: HTTP {status}, sleeping {wait:.0f}s...", flush=True)
            sleep_fn(wait)
            delay = min(delay * 2.0, 300.0)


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


def _protected_source_steps(
    source_ckpt_dir: Path, keep_full: int, protect_steps: Iterable[int] = ()
) -> tuple[int, set[int]] | None:
    if keep_full < 1:
        raise ValueError("keep_full must be >= 1 when deleting source checkpoints")
    protect = set(protect_steps)
    if any(isinstance(s, bool) or s <= 0 for s in protect):
        raise ValueError("protect_steps must be positive integers")
    latest = read_latest_step(source_ckpt_dir)
    if latest is None:
        return None
    completed = completed_steps(source_ckpt_dir, latest)
    return latest, set(completed[-keep_full:]) | {latest} | protect


def _commit_ops(step_dir: Path, *, readme_path: Path | None = None) -> list[CommitOperationAdd]:
    files = hf_checkpoint_files(step_dir)
    if files is None:
        raise ValueError(f"Incomplete HF checkpoint directory: {step_dir}")
    ops = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_path))] if readme_path else []
    ops.extend(CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p)) for p in files)
    return ops


def upload_steps(
    hf_dir: Path,
    repo_id: str,
    *,
    private: bool = False,
    readme_path: Path | None = None,
    publish_main: bool = True,
    delete_hf_after_upload: bool = False,
    delete_source_ckpts: Path | None = None,
    keep_full: int = 2,
    protect_steps: Iterable[int] = (),
    api: Any = None,
    sleep_fn=time.sleep,
) -> dict[str, list[int]]:
    """Upload complete HF step dirs to ``repo_id`` and optionally clean up verified steps."""
    if delete_source_ckpts is not None and keep_full < 1:
        raise ValueError("--keep-full must be >= 1 when --delete-source-ckpts is set")
    protect = set(protect_steps)
    if any(isinstance(s, bool) or s <= 0 for s in protect):
        raise ValueError("protect_steps must be positive integers")

    step_dirs = discover_hf_steps(hf_dir)
    if not step_dirs:
        raise SystemExit(f"No complete step* HF dirs found in {hf_dir}")
    steps = list(step_dirs)
    final_step = steps[-1]
    api = api or HfApi()

    call_with_retry(
        lambda: api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True),
        f"create_repo({repo_id})",
        sleep_fn=sleep_fn,
    )

    result: dict[str, list[int]] = {"uploaded": [], "skipped": [], "deleted_hf": [], "deleted_source": []}
    verified_remote: set[int] = set()

    if publish_main:
        final_dir = step_dirs[final_step]
        final_branch = f"step{final_step:06d}"
        main_ops = _commit_ops(final_dir, readme_path=readme_path)
        main_msg = f"Upload final checkpoint (step {final_step})" + (" and model card" if readme_path else "")
        call_with_retry(
            lambda: api.create_commit(
                repo_id=repo_id, repo_type="model", revision="main", operations=main_ops, commit_message=main_msg
            ),
            "commit main",
            sleep_fn=sleep_fn,
        )
        call_with_retry(
            lambda: api.create_branch(
                repo_id=repo_id, repo_type="model", branch=final_branch, revision="main", exist_ok=True
            ),
            f"create_branch({final_branch})",
            sleep_fn=sleep_fn,
        )
        verified_remote.add(final_step)
        result["uploaded"].append(final_step)
        if delete_hf_after_upload and final_dir.is_dir():
            shutil.rmtree(final_dir)
            result["deleted_hf"].append(final_step)

    refs = call_with_retry(lambda: api.list_repo_refs(repo_id=repo_id, repo_type="model"), "list_repo_refs", sleep_fn=sleep_fn)
    existing_branches = {b.name for b in refs.branches}
    branch_steps = [s for s in steps if not (publish_main and s == final_step)]

    t0 = time.perf_counter()
    for idx, step in enumerate(branch_steps, 1):
        branch = f"step{step:06d}"
        step_dir = step_dirs[step]
        expected_msg = f"Upload checkpoint step {step}"

        already_uploaded = False
        if branch in existing_branches:
            commits = call_with_retry(
                lambda b=branch: api.list_repo_commits(repo_id=repo_id, repo_type="model", revision=b),
                f"list_commits({branch})",
                sleep_fn=sleep_fn,
            )
            already_uploaded = bool(commits and commits[0].title == expected_msg)
        else:
            call_with_retry(
                lambda b=branch: api.create_branch(
                    repo_id=repo_id, repo_type="model", branch=b, revision="main", exist_ok=True
                ),
                f"create_branch({branch})",
                sleep_fn=sleep_fn,
            )
            existing_branches.add(branch)

        if already_uploaded:
            result["skipped"].append(step)
        else:
            ops = _commit_ops(step_dir)
            call_with_retry(
                lambda b=branch, o=ops, m=expected_msg: api.create_commit(
                    repo_id=repo_id, repo_type="model", revision=b, operations=o, commit_message=m
                ),
                f"commit {branch}",
                sleep_fn=sleep_fn,
            )
            result["uploaded"].append(step)
            if len(result["uploaded"]) <= 5 or len(result["uploaded"]) % 10 == 0 or idx == len(branch_steps):
                print(
                    f"[{idx:3d}/{len(branch_steps)}] {branch} uploaded "
                    f"(uploaded={len(result['uploaded'])} skipped={len(result['skipped'])} "
                    f"elapsed={time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
            sleep_fn(THROTTLE_S)

        verified_remote.add(step)
        if delete_hf_after_upload and step_dir.is_dir():
            shutil.rmtree(step_dir)
            result["deleted_hf"].append(step)

    if delete_source_ckpts is not None:
        guard = _protected_source_steps(delete_source_ckpts, keep_full, protect)
        if guard is not None:
            latest_step, protected = guard
            for step in sorted(verified_remote):
                if step > latest_step:
                    continue
                src_dir = delete_source_ckpts / str(step)
                if step not in protected:
                    if src_dir.is_dir():
                        shutil.rmtree(src_dir)
                        result["deleted_source"].append(step)
                elif delete_hf_after_upload and step in protect and src_dir.is_dir():
                    # Mark verified upload in hf_dir so batched --limit converts skip retained protected steps.
                    (hf_dir / f".uploaded_step{step}").touch()

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", type=Path, required=True, help="Directory containing converted step* HF dirs")
    parser.add_argument("--repo-id", required=True, help="Target HF model repo (e.g. UniverseTBD/astropt3-85m)")
    parser.add_argument("--private", action="store_true", help="Create HF repo as private")
    parser.add_argument("--readme", type=Path, default=None, help="Optional README.md for main (defaults to <hf-dir>/README.md)")
    parser.add_argument("--no-main", action="store_true", help="Upload only to stepXXXXXX branches without modifying main")
    parser.add_argument("--delete-hf-after-upload", action="store_true", help="Delete local HF step dirs after verified upload")
    parser.add_argument("--delete-source-ckpts", type=Path, default=None, help="Delete verified Nanotron ckpts older than --keep-full")
    parser.add_argument("--keep-full", type=int, default=2, help="Newest Nanotron checkpoints to protect when deleting sources (>=1)")
    parser.add_argument(
        "--protect-steps",
        action="append",
        default=[],
        help="Comma-separated Nanotron checkpoint steps to protect from --delete-source-ckpts (e.g. 80000,100000)",
    )
    args = parser.parse_args(argv)

    if args.delete_source_ckpts is not None and args.keep_full < 1:
        parser.error("--keep-full must be >= 1 when --delete-source-ckpts is set")
    try:
        protect_steps = parse_protect_steps(args.protect_steps)
    except ValueError as exc:
        parser.error(str(exc))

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
        delete_hf_after_upload=args.delete_hf_after_upload,
        delete_source_ckpts=args.delete_source_ckpts,
        keep_full=args.keep_full,
        protect_steps=protect_steps,
    )
    print(f"COMPLETE: https://huggingface.co/{args.repo_id} | {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
