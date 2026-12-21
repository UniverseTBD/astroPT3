"""Offline unit tests for batch Pythia HF conversion and HF Hub publishing."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import HfHubHTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batch_convert_pythia_hf as bc  # pyright: ignore[reportMissingImports]
import upload_pythia_hf as up  # pyright: ignore[reportMissingImports]


def _make_nanotron_ckpt(root: Path, step: int, *, complete: bool = True) -> Path:
    step_dir = root / str(step)
    step_dir.mkdir(parents=True, exist_ok=True)
    if complete:
        (step_dir / "model").mkdir(exist_ok=True)
        (step_dir / "model" / "w.safetensors").write_bytes(b"nt")
        (step_dir / "model_config.json").write_text("{}")
    return step_dir


def _make_hf_single(root: Path, name: str) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text('{"model_type": "astropt3"}')
    (d / "model.safetensors").write_bytes(b"single")
    return d


def _make_hf_sharded(root: Path, name: str, *, missing_shard: bool = False) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text('{"model_type": "astropt3"}')
    index = {
        "metadata": {},
        "weight_map": {
            "layer0.weight": "model-00001-of-00002.safetensors",
            "layer1.weight": "model-00002-of-00002.safetensors",
        },
    }
    (d / "model.safetensors.index.json").write_text(json.dumps(index))
    (d / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
    if not missing_shard:
        (d / "model-00002-of-00002.safetensors").write_bytes(b"shard2")
    return d


def test_batch_convert_discovery_respects_latest_keep_full_and_sharded_completion(tmp_path):
    ckpts = tmp_path / "nt"
    for step in (1, 2, 4, 8, 16):
        _make_nanotron_ckpt(ckpts, step)
    _make_nanotron_ckpt(ckpts, 3, complete=False)
    (ckpts / "latest.txt").write_text("8\n")

    # Ignores incomplete step 3 and in-progress step 16 (> latest.txt=8).
    assert bc.discover_steps(ckpts) == [1, 2, 4, 8]
    assert bc.discover_steps(ckpts, keep_full=2) == [1, 2]
    assert bc.discover_steps(ckpts, respect_latest=False) == [1, 2, 4, 8, 16]

    hf = tmp_path / "hf"
    single = _make_hf_single(hf, "step1")
    sharded_ok = _make_hf_sharded(hf, "step2")
    sharded_bad = _make_hf_sharded(hf, "step4", missing_shard=True)
    assert bc.is_converted_hf_dir(single)
    assert bc.is_converted_hf_dir(sharded_ok)
    assert not bc.is_converted_hf_dir(sharded_bad)

    manifest_path = bc.write_steps_manifest(hf, ckpts)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["steps"] == [1, 2]
    assert manifest["subdirs"] == ["step1", "step2"]

    # Pending selection skips already-converted steps (1, 2), keeps incomplete (4) + unconverted (8), and respects --limit.
    assert bc.select_pending_steps([1, 2, 4, 8], hf) == [4, 8]
    assert bc.select_pending_steps([1, 2, 4, 8], hf, limit=1) == [4]
    with pytest.raises(ValueError, match="limit"):
        bc.select_pending_steps([1, 2, 4, 8], hf, limit=0)
    with pytest.raises(SystemExit):
        bc.main(["--ckpt-root", str(ckpts), "--out-dir", str(hf), "--limit", "0"])


def test_upload_supports_sharded_files_idempotency_and_safe_cleanup(tmp_path):
    hf = tmp_path / "hf"
    nt = tmp_path / "nt"
    _make_hf_single(hf, "step1")
    _make_hf_sharded(hf, "step2")
    _make_hf_sharded(hf, "step4")
    _make_hf_sharded(hf, "step8", missing_shard=True)  # incomplete => ignored
    readme = hf / "README.md"
    readme.write_text("# Model Card\n")

    for step in (1, 2, 4, 8):
        _make_nanotron_ckpt(nt, step)
    (nt / "latest.txt").write_text("4\n")

    class _FakeHfApi:
        def __init__(self, fail_branch: str | None = None):
            self.fail_branch = fail_branch
            self.branches: dict[str, list[str]] = {"main": []}
            self.commits: list[tuple[str, list[str], str]] = []

        def create_repo(self, **kwargs):
            pass

        def create_branch(self, *, branch, revision="main", **kwargs):
            self.branches.setdefault(branch, list(self.branches.get(revision, [])))

        def list_repo_refs(self, **kwargs):
            return SimpleNamespace(branches=[SimpleNamespace(name=b) for b in self.branches])

        def list_repo_commits(self, *, revision, **kwargs):
            return [SimpleNamespace(title=t) for t in reversed(self.branches.get(revision, []))]

        def create_commit(self, *, revision, operations, commit_message, **kwargs):
            if self.fail_branch == revision:
                raise RuntimeError(f"boom on {revision}")
            paths = sorted(op.path_in_repo for op in operations)
            self.commits.append((revision, paths, commit_message))
            self.branches.setdefault(revision, []).append(commit_message)

    # 1) Mid-run mode (--no-main) with failure on step000002: step1 uploaded & deleted, step2 intact.
    api_fail = _FakeHfApi(fail_branch="step000002")
    with pytest.raises(RuntimeError, match="boom on step000002"):
        up.upload_steps(
            hf,
            "org/model",
            publish_main=False,
            throttle_s=0.0,
            delete_hf_after_upload=True,
            delete_source_ckpts=nt,
            keep_full=1,
            api=api_fail,
        )
    assert not (hf / "step1").exists()
    assert (hf / "step2").is_dir()
    assert (nt / "1").is_dir()  # source deletion runs only after loop completes without error

    # Re-create step1 to verify remote-commit idempotency on retry; full publish to main + cleanup.
    _make_hf_single(hf, "step1")
    api_ok = _FakeHfApi()
    api_ok.branches["step000001"] = ["Upload checkpoint step 1"]

    res = up.upload_steps(
        hf,
        "org/model",
        readme_path=readme,
        publish_main=True,
        throttle_s=0.0,
        delete_hf_after_upload=True,
        delete_source_ckpts=nt,
        keep_full=2,
        api=api_ok,
    )
    assert res["skipped"] == [1]
    assert res["uploaded"] == [4, 2]
    assert sorted(res["deleted_hf"]) == [1, 2, 4]
    # Source cleanup deletes step 1 only: steps 2 and 4 are protected by keep_full=2, step 8 > latest.txt=4.
    assert res["deleted_source"] == [1]
    assert not (nt / "1").exists()
    assert (nt / "2").is_dir() and (nt / "4").is_dir() and (nt / "8").is_dir()

    # Verify sharded files were committed to both main (step4) and step000002.
    by_rev = {rev: paths for rev, paths, _ in api_ok.commits}
    assert by_rev["main"] == [
        "README.md",
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
    ]
    assert by_rev["step000002"] == [
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
    ]


def test_call_with_retry_honors_retry_after():
    slept: list[float] = []
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] == 1:
            resp = SimpleNamespace(status_code=429, headers={"Retry-After": "12"}, request=None)
            raise HfHubHTTPError("rate limited", response=resp)
        return "ok"

    assert up.call_with_retry(flaky, "test", sleep_fn=slept.append) == "ok"
    assert slept == [12.0]
