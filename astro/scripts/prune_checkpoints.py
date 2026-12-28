#!/usr/bin/env python3
"""Prune optimizer states from older completed Nanotron checkpoints.

Keeps the newest ``--keep-full`` completed checkpoints (strictly determined by
``latest.txt``) intact for training resume, and deletes ``optimizer/`` from
older checkpoints while leaving ``model/`` and metadata untouched for later
HF conversion.

Usage (one-shot or background sidecar)::

    python astro/scripts/prune_checkpoints.py --checkpoints-dir /path/to/ckpts --keep-full 2
    python astro/scripts/prune_checkpoints.py --checkpoints-dir /path/to/ckpts --keep-full 2 --watch 60 --parent-pid $$ &
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import os
import shutil
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

LOCK_FILE = ".prune_checkpoints.lock"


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
    """Return sorted completed checkpoint steps ``<= latest_step`` (ignoring in-progress saves)."""
    steps: list[int] = []
    if not checkpoints_dir.is_dir():
        return steps
    for entry in checkpoints_dir.iterdir():
        if not entry.is_dir() or not entry.name.isdigit():
            continue
        step = int(entry.name)
        if entry.name != str(step) or step > latest_step:
            continue
        if (entry / "model").is_dir() and (entry / "model_config.json").is_file():
            steps.append(step)
    return sorted(steps)


@contextmanager
def _acquire_lock(checkpoints_dir: Path) -> Iterator[bool]:
    """Acquire a non-blocking advisory lock; fall back cleanly if FS locking is unsupported."""
    lock_path = checkpoints_dir / LOCK_FILE
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    locked = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError:
            yield False
            return
        except OSError as exc:
            if exc.errno not in (errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOSYS):
                raise
        yield True
    finally:
        if locked:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def parse_protect_steps(values: Iterable[str] | None) -> set[int]:
    """Parse comma-separated positive step numbers (empty items ignored)."""
    steps: set[int] = set()
    for raw in values or ():
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                step = int(token)
            except ValueError as exc:
                raise ValueError(f"invalid step in --protect-steps: {token!r}") from exc
            if step <= 0:
                raise ValueError(f"--protect-steps must be positive integers, got {step}")
            steps.add(step)
    return steps


def prune_once(
    checkpoints_dir: Path,
    *,
    keep_full: int = 2,
    protect_steps: Iterable[int] = (),
    dry_run: bool = False,
) -> list[int]:
    """Strip ``optimizer/`` from completed checkpoints older than the newest ``keep_full``."""
    if keep_full < 1:
        raise ValueError("keep_full must be >= 1 so latest.txt stays resumable")
    protect = set(protect_steps)
    if any(isinstance(s, bool) or s <= 0 for s in protect):
        raise ValueError("protect_steps must be positive integers")
    if not checkpoints_dir.is_dir() or read_latest_step(checkpoints_dir) is None:
        return []

    def _run() -> list[int]:
        latest_step = read_latest_step(checkpoints_dir)
        if latest_step is None:
            return []

        steps = completed_steps(checkpoints_dir, latest_step)
        if len(steps) <= keep_full:
            return []

        protected = set(steps[-keep_full:]) | {latest_step} | protect
        pruned: list[int] = []
        for step in steps:
            if step in protected:
                continue
            opt_dir = checkpoints_dir / str(step) / "optimizer"
            if opt_dir.is_dir():
                if not dry_run:
                    shutil.rmtree(opt_dir)
                pruned.append(step)
        return pruned

    if dry_run:
        return _run()

    with _acquire_lock(checkpoints_dir) as acquired:
        if not acquired:
            return []
        return _run()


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
    parser.add_argument(
        "--protect-steps",
        action="append",
        default=[],
        help="comma-separated checkpoint steps to always keep full (e.g. 80000,100000)",
    )
    parser.add_argument("--watch", type=float, default=0.0, help="poll interval in seconds (0 = run once)")
    parser.add_argument("--parent-pid", type=int, default=None, help="stop watching once this PID exits")
    parser.add_argument("--dry-run", action="store_true", help="report steps that would be pruned without deleting")
    args = parser.parse_args(argv)

    if args.keep_full < 1:
        parser.error("--keep-full must be >= 1")
    if args.watch < 0:
        parser.error("--watch must be >= 0")
    try:
        protect_steps = parse_protect_steps(args.protect_steps)
    except ValueError as exc:
        parser.error(str(exc))

    stop = False

    def _handle_signal(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    def run_pass(*, ignore_errors: bool) -> None:
        try:
            pruned = prune_once(
                args.checkpoints_dir,
                keep_full=args.keep_full,
                protect_steps=protect_steps,
                dry_run=args.dry_run,
            )
        except OSError as exc:
            if not ignore_errors:
                raise
            print(f"prune_checkpoints warning ({args.checkpoints_dir}): {exc}", file=sys.stderr, flush=True)
            return
        if pruned:
            prefix = "[dry-run] " if args.dry_run else ""
            print(f"{prefix}prune_checkpoints {args.checkpoints_dir}: pruned optimizer/ for steps {pruned}", flush=True)

    run_pass(ignore_errors=args.watch > 0)
    while args.watch > 0 and not stop:
        parent_exited = False
        deadline = time.monotonic() + args.watch
        while not stop:
            if args.parent_pid is not None and not _pid_alive(args.parent_pid):
                parent_exited = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(1.0, remaining))
        if stop:
            break
        run_pass(ignore_errors=True)
        if parent_exited:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
