"""Offline unit tests for checkpoint optimizer pruning."""

from __future__ import annotations

import fcntl
import os
import signal
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prune_checkpoints as pc  # pyright: ignore[reportMissingImports]


def _make_ckpt(root: Path, step: int, *, with_optimizer: bool = True) -> Path:
    step_dir = root / str(step)
    (step_dir / "model").mkdir(parents=True)
    (step_dir / "model" / "w.safetensors").write_bytes(b"weights")
    (step_dir / "model_config.json").write_text("{}")
    (step_dir / "checkpoint_metadata.json").write_text("{}")
    if with_optimizer:
        (step_dir / "optimizer").mkdir()
        (step_dir / "optimizer" / "opt.safetensors").write_bytes(b"optimizer-state")
    return step_dir


def test_prune_strips_older_optimizers_and_protects_latest_and_in_progress(tmp_path):
    # Missing directory and missing latest.txt => strict no-op.
    assert pc.prune_once(tmp_path / "does-not-exist", keep_full=1) == []
    _make_ckpt(tmp_path, 1)
    assert pc.prune_once(tmp_path, keep_full=1) == []
    assert (tmp_path / "1/optimizer").is_dir()

    for step in (2, 4, 8, 16):
        _make_ckpt(tmp_path, step)
    # Latest committed is 8; step 16 simulates an in-progress checkpoint save.
    (tmp_path / "latest.txt").write_text("8\n")

    # Dry-run reports candidates without mutating anything or creating a lockfile.
    assert pc.prune_once(tmp_path, keep_full=2, dry_run=True) == [1, 2]
    assert (tmp_path / "1/optimizer").is_dir() and (tmp_path / "2/optimizer").is_dir()
    assert not (tmp_path / pc.LOCK_FILE).exists()

    # Real pass strips optimizer/ on steps 1 & 2, keeps 4 & 8 full, ignores in-progress 16.
    assert pc.prune_once(tmp_path, keep_full=2) == [1, 2]
    for pruned in (1, 2):
        assert not (tmp_path / str(pruned) / "optimizer").exists()
        assert (tmp_path / str(pruned) / "model/w.safetensors").is_file()
        assert (tmp_path / str(pruned) / "model_config.json").is_file()
    for kept in (4, 8, 16):
        assert (tmp_path / str(kept) / "optimizer/opt.safetensors").is_file()

    # Re-running is idempotent.
    assert pc.prune_once(tmp_path, keep_full=2) == []


def test_prune_ignores_incomplete_dirs_and_respects_lock(tmp_path):
    for step in (1, 2):
        _make_ckpt(tmp_path, step)
    # Step 4 has metadata only (no model/ or model_config.json) and must not displace step 2.
    broken = tmp_path / "4"
    broken.mkdir()
    (broken / "checkpoint_metadata.json").write_text("{}")
    (tmp_path / "latest.txt").write_text("4\n")
    assert pc.completed_steps(tmp_path, 4) == [1, 2]
    assert pc.prune_once(tmp_path, keep_full=2) == []
    assert (tmp_path / "1/optimizer").is_dir()

    # Add real step 4; while another process holds the lock, prune_once skips cleanly.
    _make_ckpt(tmp_path, 4)
    lock_fd = os.open(tmp_path / pc.LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert pc.prune_once(tmp_path, keep_full=2) == []
        assert (tmp_path / "1/optimizer").is_dir()
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    # Once unlocked, step 1 is pruned normally.
    assert pc.prune_once(tmp_path, keep_full=2) == [1]
    assert not (tmp_path / "1/optimizer").exists()


def test_watch_survives_transient_error_and_stops_cleanly_on_signal_or_parent_exit(tmp_path, monkeypatch):
    for step in (1, 2, 4):
        _make_ckpt(tmp_path, step)
    (tmp_path / "latest.txt").write_text("4\n")

    # 1) Transient OSError on first pass does not crash --watch; exits after parent_pid dies.
    calls = {"count": 0}
    orig_prune_once = pc.prune_once

    def flaky_prune_once(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("transient filesystem error")
        return orig_prune_once(*args, **kwargs)

    monkeypatch.setattr(pc, "prune_once", flaky_prune_once)
    monkeypatch.setattr(pc, "_pid_alive", lambda _pid: False)
    rc = pc.main(["--checkpoints-dir", str(tmp_path), "--keep-full", "2", "--watch", "5", "--parent-pid", "999999"])
    assert rc == 0
    assert calls["count"] == 2  # initial flaky pass + final pass on parent exit
    assert not (tmp_path / "1/optimizer").exists()

    # 2) SIGTERM during sleep exits without running an extra post-signal pass.
    calls["count"] = 0
    monkeypatch.setattr(pc, "prune_once", lambda *a, **kw: calls.__setitem__("count", calls["count"] + 1) or [])
    monkeypatch.setattr(pc, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(pc.time, "sleep", lambda _s: os.kill(os.getpid(), signal.SIGTERM))
    rc = pc.main(["--checkpoints-dir", str(tmp_path), "--keep-full", "2", "--watch", "60"])
    assert rc == 0
    assert calls["count"] == 1  # only the initial pass before sleep, none after SIGTERM


def test_prune_protect_steps_keeps_named_steps_full(tmp_path):
    for step in (79000, 80000, 81000, 82000, 83000):
        _make_ckpt(tmp_path, step)
    (tmp_path / "latest.txt").write_text("83000\n")

    assert pc.parse_protect_steps(["", "80000, 100000", "80000"]) == {80000, 100000}

    rc = pc.main(
        [
            "--checkpoints-dir",
            str(tmp_path),
            "--keep-full",
            "2",
            "--protect-steps",
            "80000,100000",
        ]
    )
    assert rc == 0
    for pruned in (79000, 81000):
        assert not (tmp_path / str(pruned) / "optimizer").exists()
    for kept in (80000, 82000, 83000):
        assert (tmp_path / str(kept) / "optimizer/opt.safetensors").is_file()


def test_prune_rejects_invalid_arguments(tmp_path):
    with pytest.raises(ValueError, match="keep_full"):
        pc.prune_once(tmp_path, keep_full=0)
    with pytest.raises(ValueError, match="protect_steps"):
        pc.prune_once(tmp_path, keep_full=1, protect_steps=[0])
    with pytest.raises(SystemExit):
        pc.main(["--checkpoints-dir", str(tmp_path), "--keep-full", "0"])
    with pytest.raises(SystemExit):
        pc.main(["--checkpoints-dir", str(tmp_path), "--watch", "-1"])
    with pytest.raises(SystemExit):
        pc.main(["--checkpoints-dir", str(tmp_path), "--protect-steps", "abc"])
    with pytest.raises(SystemExit):
        pc.main(["--checkpoints-dir", str(tmp_path), "--protect-steps", "0"])
