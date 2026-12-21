"""Offline unit tests for checkpoint optimizer pruning and HF Hub offload."""

from __future__ import annotations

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
    # No latest.txt => strict no-op.
    _make_ckpt(tmp_path, 1)
    assert pc.prune_once(tmp_path, keep_full=1) == {"pruned_optimizer": [], "uploaded": [], "deleted": []}
    assert (tmp_path / "1/optimizer").is_dir()

    for step in (2, 4, 8, 16):
        _make_ckpt(tmp_path, step)
    # Latest committed is 8; step 16 simulates an in-progress checkpoint save.
    (tmp_path / "latest.txt").write_text("8\n")

    # Dry-run reports candidates without mutating anything.
    dry = pc.prune_once(tmp_path, keep_full=2, dry_run=True)
    assert dry == {"pruned_optimizer": [1, 2], "uploaded": [], "deleted": []}
    assert (tmp_path / "1/optimizer").is_dir() and (tmp_path / "2/optimizer").is_dir()

    # Real pass strips optimizer/ on steps 1 & 2, keeps 4 & 8 full, ignores in-progress 16.
    res = pc.prune_once(tmp_path, keep_full=2)
    assert res == {"pruned_optimizer": [1, 2], "uploaded": [], "deleted": []}
    for pruned in (1, 2):
        assert not (tmp_path / str(pruned) / "optimizer").exists()
        assert (tmp_path / str(pruned) / "model/w.safetensors").is_file()
        assert (tmp_path / str(pruned) / "model_config.json").is_file()
    for kept in (4, 8, 16):
        assert (tmp_path / str(kept) / "optimizer/opt.safetensors").is_file()

    # Re-running is idempotent.
    assert pc.prune_once(tmp_path, keep_full=2) == {"pruned_optimizer": [], "uploaded": [], "deleted": []}


def test_prune_hf_offload_and_delete_only_after_verified_upload(tmp_path):
    for step in (1, 2, 4):
        _make_ckpt(tmp_path, step)
    (tmp_path / "latest.txt").write_text("4\n")

    class _FakeHfApi:
        def __init__(self, fail_step: int | None = None):
            self.fail_step = fail_step
            self.branches: list[str] = []
            self.uploads: list[tuple[str, str, list[str] | None]] = []

        def create_repo(self, **kwargs):
            pass

        def create_branch(self, repo_id, branch, **kwargs):
            self.branches.append(branch)

        def upload_folder(self, *, folder_path, revision, ignore_patterns=None, **kwargs):
            if self.fail_step is not None and revision == f"step-{self.fail_step}":
                raise RuntimeError("transient Hub failure")
            self.uploads.append((Path(folder_path).name, revision, ignore_patterns))

    # Failed upload on step 2 must NOT delete step 2 or record it uploaded.
    failing_api = _FakeHfApi(fail_step=2)
    with pytest.raises(RuntimeError, match="transient Hub failure"):
        pc.prune_once(tmp_path, keep_full=1, hf_repo="org/model", delete_after_upload=True, api=failing_api)
    assert not (tmp_path / "1").exists()  # step 1 succeeded before step 2 failed
    assert (tmp_path / "2/model/w.safetensors").is_file()
    assert (tmp_path / "2/optimizer/opt.safetensors").is_file()
    assert (tmp_path / "4/optimizer/opt.safetensors").is_file()

    # Subsequent retry skips already-uploaded step 1, uploads and deletes step 2, keeps 4 intact.
    ok_api = _FakeHfApi()
    res = pc.prune_once(tmp_path, keep_full=1, hf_repo="org/model", delete_after_upload=True, api=ok_api)
    assert res == {"pruned_optimizer": [], "uploaded": [2], "deleted": [2]}
    assert ok_api.uploads == [("2", "step-2", ["optimizer/**"])]
    assert not (tmp_path / "2").exists()
    assert (tmp_path / "4/optimizer/opt.safetensors").is_file()


def test_prune_rejects_invalid_arguments(tmp_path):
    with pytest.raises(ValueError, match="keep_full"):
        pc.prune_once(tmp_path, keep_full=0)
    with pytest.raises(ValueError, match="delete-after-upload"):
        pc.prune_once(tmp_path, keep_full=1, delete_after_upload=True)
