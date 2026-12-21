#!/usr/bin/env python3
"""Prune optimizer states and optionally offload older Pythia checkpoints to HF Hub.

Keeps the newest ``--keep-full`` completed checkpoints (determined strictly by
``latest.txt``) intact for Slurm resume, and strips ``optimizer/`` (~85% of bytes)
from older checkpoints while leaving ``model/`` and metadata untouched for
``nanotron/tools/astropt3/convert_nanotron_to_hf.py``.

Usage (one-shot or sidecar beside a Slurm job on node 0)::

    python astro/scripts/prune_checkpoints.py --checkpoints-dir /path/to/ckpts --keep-full 2
    python astro/scripts/prune_checkpoints.py --checkpoints-dir /path/to/ckpts --keep-full 2 --watch 60 &
    python astro/scripts/prune_checkpoints.py --checkpoints-dir /path/to/ckpts --keep-full 2 \
        --hf-repo UniverseTBD/astropt3-7b --delete-after-upload
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CONVERTER_SCRIPT = REPO_ROOT / "nanotron/tools/astropt3/convert_nanotron_to_hf.py"
UPLOADED_LEDGER = ".uploaded_steps.json"


def read_latest_step(checkpoints_dir: Path) -> int | None:
    """Return the latest committed step from ``latest.txt``, or None if absent/unreadable."""
    latest_file = checkpoints_dir / "latest.txt"
    if not latest_file.is_file():
        return None
    try:
        step = int(latest_file.read_text().strip())
    except (OSError, ValueError):
        return None
    return step if step > 0 else None


def completed_steps(checkpoints_dir: Path, latest_step: int) -> list[int]:
    """Return sorted numeric checkpoint steps ``<= latest_step`` (ignoring in-progress saves)."""
    steps: list[int] = []
    if not checkpoints_dir.is_dir():
        return steps
    for entry in checkpoints_dir.iterdir():
        if not entry.is_dir() or not entry.name.isdigit():
            continue
        step = int(entry.name)
        if step <= latest_step and ((entry / "model").is_dir() or (entry / "checkpoint_metadata.json").is_file()):
            steps.append(step)
    return sorted(steps)


def _load_uploaded(checkpoints_dir: Path) -> set[int]:
    ledger = checkpoints_dir / UPLOADED_LEDGER
    if not ledger.is_file():
        return set()
    try:
        data = json.loads(ledger.read_text())
    except (OSError, ValueError):
        return set()
    return {int(x) for x in data} if isinstance(data, list) else set()


def _save_uploaded(checkpoints_dir: Path, uploaded: set[int]) -> None:
    ledger = checkpoints_dir / UPLOADED_LEDGER
    tmp = checkpoints_dir / f"{UPLOADED_LEDGER}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(sorted(uploaded), indent=2) + "\n")
    tmp.replace(ledger)


def _upload_step(
    api: Any,
    repo_id: str,
    step_dir: Path,
    step: int,
    *,
    convert_hf: bool,
    private: bool,
    staging_root: Path | None,
) -> None:
    branch = f"step-{step}"
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.create_branch(repo_id=repo_id, branch=branch, repo_type="model", exist_ok=True)
    if convert_hf:
        if staging_root is not None:
            staging_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"hf-step-{step}-", dir=staging_root) as tmpdir:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--nproc-per-node=1",
                    "--rdzv-backend=c10d",
                    "--rdzv-endpoint=localhost:0",
                    str(CONVERTER_SCRIPT),
                    f"--checkpoint_path={step_dir}",
                    f"--save_path={tmpdir}",
                ],
                check=True,
            )
            api.upload_folder(
                folder_path=tmpdir,
                repo_id=repo_id,
                repo_type="model",
                revision=branch,
                commit_message=f"Add HF checkpoint step {step}",
            )
    else:
        api.upload_folder(
            folder_path=str(step_dir),
            repo_id=repo_id,
            repo_type="model",
            revision=branch,
            ignore_patterns=["optimizer/**"],
            commit_message=f"Add Nanotron weights checkpoint step {step}",
        )


def prune_once(
    checkpoints_dir: Path,
    *,
    keep_full: int = 2,
    hf_repo: str | None = None,
    convert_hf: bool = False,
    delete_after_upload: bool = False,
    private: bool = True,
    staging_root: Path | None = None,
    dry_run: bool = False,
    api: Any = None,
) -> dict[str, list[int]]:
    """Strip optimizer states (and optionally offload) for checkpoints older than ``keep_full``."""
    if keep_full < 1:
        raise ValueError("keep_full must be >= 1 so latest.txt stays resumable")
    if delete_after_upload and not hf_repo:
        raise ValueError("--delete-after-upload requires --hf-repo")

    result: dict[str, list[int]] = {"pruned_optimizer": [], "uploaded": [], "deleted": []}
    latest_step = read_latest_step(checkpoints_dir)
    if latest_step is None:
        return result

    steps = completed_steps(checkpoints_dir, latest_step)
    if len(steps) <= keep_full:
        return result

    protected = set(steps[-keep_full:])
    candidates = [s for s in steps if s not in protected]
    uploaded = _load_uploaded(checkpoints_dir) if hf_repo else set()
    if hf_repo and api is None and not dry_run:
        from huggingface_hub import HfApi

        api = HfApi()

    for step in candidates:
        step_dir = checkpoints_dir / str(step)
        if not step_dir.is_dir():
            continue

        if hf_repo and step not in uploaded:
            if dry_run:
                result["uploaded"].append(step)
            else:
                _upload_step(
                    api,
                    hf_repo,
                    step_dir,
                    step,
                    convert_hf=convert_hf,
                    private=private,
                    staging_root=staging_root,
                )
                uploaded.add(step)
                _save_uploaded(checkpoints_dir, uploaded)
                result["uploaded"].append(step)

        if hf_repo and delete_after_upload and (dry_run or step in uploaded):
            if not dry_run:
                shutil.rmtree(step_dir)
            result["deleted"].append(step)
            continue

        opt_dir = step_dir / "optimizer"
        if opt_dir.is_dir():
            if not dry_run:
                shutil.rmtree(opt_dir)
            result["pruned_optimizer"].append(step)

    return result


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--keep-full", type=int, default=2, help="newest completed checkpoints to keep full (>=1)")
    parser.add_argument("--hf-repo", default=None, help="optional HF model repo (e.g. UniverseTBD/astropt3-7b)")
    parser.add_argument("--convert-hf", action="store_true", help="convert Nanotron -> HF before uploading (needs GPU)")
    parser.add_argument("--delete-after-upload", action="store_true", help="remove local step dir after verified upload")
    parser.add_argument("--public", action="store_true", help="create HF repo as public (default: private)")
    parser.add_argument("--staging-dir", type=Path, default=None, help="temp dir for --convert-hf output")
    parser.add_argument("--watch", type=float, default=0.0, help="poll interval in seconds (0 = run once)")
    parser.add_argument("--parent-pid", type=int, default=None, help="stop watching once this PID exits")
    parser.add_argument("--dry-run", action="store_true", help="report actions without deleting or uploading")
    args = parser.parse_args(argv)

    stop = False

    def _handle_signal(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    def run_pass() -> None:
        res = prune_once(
            args.checkpoints_dir,
            keep_full=args.keep_full,
            hf_repo=args.hf_repo,
            convert_hf=args.convert_hf,
            delete_after_upload=args.delete_after_upload,
            private=not args.public,
            staging_root=args.staging_dir,
            dry_run=args.dry_run,
        )
        if any(res.values()):
            prefix = "[dry-run] " if args.dry_run else ""
            print(f"{prefix}prune_checkpoints {args.checkpoints_dir}: {res}", flush=True)

    run_pass()
    while args.watch > 0 and not stop:
        if args.parent_pid is not None and not _pid_alive(args.parent_pid):
            break
        time.sleep(args.watch)
        run_pass()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
