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
        "weight_map": {
            "layer0.weight": "model-00001-of-00002.safetensors",
            "layer1.weight": "model-00002-of-00002.safetensors",
        }
    }
    (d / "model.safetensors.index.json").write_text(json.dumps(index))
    (d / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
    if not missing_shard:
        (d / "model-00002-of-00002.safetensors").write_bytes(b"shard2")
    return d


def test_batch_convert_discovery_sharded_and_limit(tmp_path):
    ckpts = tmp_path / "nt"
    for step in (1, 2, 4, 8, 16):
        _make_nanotron_ckpt(ckpts, step)
    _make_nanotron_ckpt(ckpts, 3, complete=False)

    # Without latest.txt, discovers all completed steps; with latest.txt=8, ignores 16.
    assert bc.discover_steps(ckpts) == [1, 2, 4, 8, 16]
    (ckpts / "latest.txt").write_text("8\n")
    assert bc.discover_steps(ckpts) == [1, 2, 4, 8]
    assert bc.discover_steps(ckpts, keep_full=2) == [1, 2]

    hf = tmp_path / "hf"
    assert bc.hf_checkpoint_files(_make_hf_single(hf, "step1")) is not None
    assert bc.hf_checkpoint_files(_make_hf_sharded(hf, "step2")) is not None
    assert bc.hf_checkpoint_files(_make_hf_sharded(hf, "step4", missing_shard=True)) is None

    assert bc.select_pending_steps([1, 2, 4, 8], hf) == [4, 8]
    assert bc.select_pending_steps([1, 2, 4, 8], hf, limit=1) == [4]
    with pytest.raises(ValueError, match="limit"):
        bc.select_pending_steps([1, 2, 4, 8], hf, limit=0)
    with pytest.raises(SystemExit):
        bc.main(["--ckpt-root", str(ckpts), "--out-dir", str(hf), "--limit", "0"])


def test_upload_sharded_idempotency_and_safe_cleanup(tmp_path):
    hf, nt = tmp_path / "hf", tmp_path / "nt"
    _make_hf_single(hf, "step1")
    _make_hf_sharded(hf, "step2")
    _make_hf_sharded(hf, "step4")
    _make_hf_sharded(hf, "step8", missing_shard=True)
    readme = hf / "README.md"
    readme.write_text("# Model Card\n")

    for step in (1, 2, 4, 8):
        _make_nanotron_ckpt(nt, step)
    (nt / "latest.txt").write_text("4\n")

    class _FakeHfApi:
        def __init__(self, fail_branch: str | None = None):
            self.fail_branch = fail_branch
            self.branches: dict[str, list[str]] = {"main": []}
            self.commits: dict[str, list[str]] = {}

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
            self.commits[revision] = sorted(op.path_in_repo for op in operations)
            self.branches.setdefault(revision, []).append(commit_message)

    # Mid-run (--no-main) failure on step000002: step1 uploaded & HF deleted, step2 & all sources intact.
    with pytest.raises(RuntimeError, match="boom on step000002"):
        up.upload_steps(
            hf,
            "org/model",
            publish_main=False,
            delete_hf_after_upload=True,
            delete_source_ckpts=nt,
            keep_full=1,
            api=_FakeHfApi(fail_branch="step000002"),
            sleep_fn=lambda _: None,
        )
    assert not (hf / "step1").exists() and (hf / "step2").is_dir() and (nt / "1").is_dir()

    # Retry with step1 already on remote: skips step1, uploads main (step4) + step2, cleans up safely.
    _make_hf_single(hf, "step1")
    api_ok = _FakeHfApi()
    api_ok.branches["step000001"] = ["Upload checkpoint step 1"]
    res = up.upload_steps(
        hf,
        "org/model",
        readme_path=readme,
        publish_main=True,
        delete_hf_after_upload=True,
        delete_source_ckpts=nt,
        keep_full=2,
        api=api_ok,
        sleep_fn=lambda _: None,
    )
    assert res["skipped"] == [1]
    assert res["uploaded"] == [4, 2]
    assert sorted(res["deleted_hf"]) == [1, 2, 4]
    assert res["deleted_source"] == [1]
    assert not (nt / "1").exists() and (nt / "2").is_dir() and (nt / "4").is_dir() and (nt / "8").is_dir()
    assert api_ok.commits["main"] == [
        "README.md",
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
    ]
    assert api_ok.commits["step000002"] == [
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


def test_upload_protect_steps_uploads_hf_but_preserves_source_ckpt(tmp_path, monkeypatch):
    hf, nt = tmp_path / "hf", tmp_path / "nt"
    for step in (79000, 80000, 81000, 82000):
        _make_hf_single(hf, f"step{step}")
        _make_nanotron_ckpt(nt, step)
    (nt / "latest.txt").write_text("82000\n")

    class _FakeHfApi:
        def __init__(self):
            self.branches: dict[str, list[str]] = {"main": []}

        def create_repo(self, **kwargs):
            pass

        def create_branch(self, *, branch, revision="main", **kwargs):
            self.branches.setdefault(branch, list(self.branches.get(revision, [])))

        def list_repo_refs(self, **kwargs):
            return SimpleNamespace(branches=[SimpleNamespace(name=b) for b in self.branches])

        def list_repo_commits(self, *, revision, **kwargs):
            return [SimpleNamespace(title=t) for t in reversed(self.branches.get(revision, []))]

        def create_commit(self, *, revision, operations, commit_message, **kwargs):
            self.branches.setdefault(revision, []).append(commit_message)

    api = _FakeHfApi()
    res = up.upload_steps(
        hf,
        "org/model",
        publish_main=False,
        delete_hf_after_upload=True,
        delete_source_ckpts=nt,
        keep_full=1,
        protect_steps={80000, 100000},
        api=api,
        sleep_fn=lambda _: None,
    )
    assert res["uploaded"] == [79000, 80000, 81000, 82000]
    assert res["deleted_hf"] == [79000, 80000, 81000, 82000]
    assert res["deleted_source"] == [79000, 81000]
    assert not (nt / "79000").exists() and not (nt / "81000").exists()
    assert (nt / "80000").is_dir() and (nt / "82000").is_dir()

    # Next batched --limit=1 convert must skip already-uploaded protected 80000 instead of livelocking.
    _make_nanotron_ckpt(nt, 83000)
    (nt / "latest.txt").write_text("83000\n")
    assert bc.select_pending_steps(bc.discover_steps(nt, keep_full=1), hf, limit=1) == [82000]

    # Verify CLI --protect-steps wiring forwards the parsed set to upload_steps.
    hf_cli, nt_cli = tmp_path / "hf_cli", tmp_path / "nt_cli"
    for step in (79000, 80000, 81000):
        _make_hf_single(hf_cli, f"step{step}")
        _make_nanotron_ckpt(nt_cli, step)
    (nt_cli / "latest.txt").write_text("81000\n")
    monkeypatch.setattr(up, "HfApi", _FakeHfApi)
    monkeypatch.setattr(up.time, "sleep", lambda _: None)
    rc = up.main(
        [
            "--hf-dir",
            str(hf_cli),
            "--repo-id",
            "org/model",
            "--no-main",
            "--delete-hf-after-upload",
            "--delete-source-ckpts",
            str(nt_cli),
            "--keep-full",
            "1",
            "--protect-steps",
            "80000,100000",
        ]
    )
    assert rc == 0
    assert not (nt_cli / "79000").exists()
    assert (nt_cli / "80000").is_dir() and (nt_cli / "81000").is_dir()
    assert (hf_cli / ".uploaded_step80000").is_file()

    with pytest.raises(SystemExit):
        up.main(["--hf-dir", str(hf), "--repo-id", "org/model", "--protect-steps", "-5"])
