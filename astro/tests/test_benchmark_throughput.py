"""Runner/config checks without importing nanotron's GPU dependencies."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_throughput as bench  # pyright: ignore[reportMissingImports]


@pytest.fixture
def baseline(monkeypatch):
    monkeypatch.delenv("NANOTRON_BENCHMARK", raising=False)
    return yaml.safe_load((bench.REPO / "astro/configs/nanotron/astropt3-85m.yaml").read_text())


def test_overrides_preserve_workload_schedules_and_explicit_initialization(baseline, tmp_path):
    baseline["checkpoints"].update(resume_checkpoint_path=str(tmp_path), load_optimizer=False)
    baseline["profiler"] = {"active": 2}
    baseline["s3_upload"] = {"upload_s3_path": "s3://not-used"}
    baseline["lighteval"] = {"eval_interval": 1}
    before = copy.deepcopy(baseline)
    effective, overrides = bench.prepare_config(baseline, tmp_path / "result", 1, 2, 3)
    assert baseline == before
    for key in ("model", "optimizer", "data_stages", "logging"):
        assert effective[key] == baseline[key]
    # one GPU runs the recipe's per-GPU workload at DP=1
    assert effective["parallelism"] == {**baseline["parallelism"], "dp": 1}
    assert overrides["parallelism.dp"] == 1
    assert effective["tokens"]["train_steps"] == 10000
    assert effective["checkpoints"]["resume_checkpoint_path"] == str(tmp_path)
    assert effective["checkpoints"]["load_optimizer"] is False
    assert effective["checkpoints"]["checkpoint_interval"] == 0
    assert effective["checkpoints"]["checkpoint_schedule"] is None
    assert not effective["checkpoints"]["save_final_state"]
    assert not effective["checkpoints"]["save_initial_state"]
    assert all(effective[key] is None for key in ("profiler", "lighteval", "s3_upload"))
    assert overrides["trainer.max_steps"] == 5
    assert overrides["trainer.benchmark"] is True


@pytest.mark.parametrize("world,warmup,steps,match", [
    (2, 1, 2, "WORLD_SIZE"), (1, 0, 2, "warmup-steps"),
    (1, 1, 0, "steps"), (1, 1, None, "horizon"),
])
def test_invalid_launch_is_rejected(baseline, tmp_path, world, warmup, steps, match):
    steps = baseline["tokens"]["train_steps"] if steps is None else steps
    with pytest.raises(ValueError, match=match):
        bench.prepare_config(baseline, tmp_path, world, warmup, steps)


def test_remote_resume_must_be_staged_locally(baseline, tmp_path):
    baseline["checkpoints"]["resume_checkpoint_path"] = "s3://bucket/checkpoint"
    with pytest.raises(ValueError, match="resume"):
        bench.prepare_config(baseline, tmp_path, 1, 1, 1)


def test_unsupported_parallelism_is_rejected(baseline, tmp_path):
    baseline["parallelism"]["pp"] = 2
    with pytest.raises(ValueError, match="PP=CP=EP=1"):
        bench.prepare_config(baseline, tmp_path, 2, 1, 1)


def test_legacy_early_exit_mode_is_rejected(baseline, tmp_path, monkeypatch):
    monkeypatch.setenv("NANOTRON_BENCHMARK", "1")
    with pytest.raises(ValueError, match="NANOTRON_BENCHMARK"):
        bench.prepare_config(baseline, tmp_path, 1, 1, 1)


def test_output_must_be_new_and_retains_exact_baseline(baseline, tmp_path):
    output = tmp_path / "result"
    text = "# Preserve comments too\n" + yaml.safe_dump(baseline)
    effective, _ = bench.prepare_config(baseline, output, 1, 1, 1)
    bench.create_output(output, text, effective, {"schema_version": 1})
    assert (output / "baseline.yaml").read_text() == text
    assert yaml.safe_load((output / "effective.yaml").read_text()) == effective
    assert json.loads((output / "result.json").read_text())["status"] == "partial"
    with pytest.raises(FileExistsError):
        bench.create_output(output, "replaced", effective, {})
    assert (output / "baseline.yaml").read_text() == text


def test_private_catalog_options_only_reach_loader(baseline, tmp_path, monkeypatch):
    import torch
    import torch.distributed as dist
    from astropt3.data.nanotron_loader import load_with_catalog_access

    stream = baseline["data_stages"][0]["data"]["dataset"]["catalog_stream"]
    stream["anchors"][0].update(
        repo="https://user:TEST_SECRET_138@host/catalog?key=TEST_SECRET_138",
        storage_options={"anon": False, "secret": "TEST_SECRET_138", "client_kwargs": {"aws_session_token": "TEST_SECRET_138"}},
        mosaic={"root": "https://host/data?sig=TEST_SECRET_138", "path_template": "{root}/{tileid}?sig=TEST_SECRET_138"},
    )
    recipe = tmp_path / "input.yaml"
    recipe.write_text(yaml.safe_dump(baseline))
    output = tmp_path / "run"
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.setenv(name, "1" if name == "WORLD_SIZE" else "0")
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(dist, "init_process_group", lambda **kw: None)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda *args, **kw: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    def train(*args, runtime_stream):
        assert runtime_stream == stream
        saved = yaml.safe_load((output / "effective.yaml").read_text())
        dataset = SimpleNamespace(**saved["data_stages"][0]["data"]["dataset"])
        assert dataset.catalog_stream["anchors"][0]["storage_options"] == {"anon": False}
        data = SimpleNamespace(dataset=dataset)
        trainer = SimpleNamespace(config=SimpleNamespace(data_stages=[SimpleNamespace(data=data)]))
        captured = load_with_catalog_access(trainer, lambda t: t.config.data_stages[0].data.dataset, runtime_stream)
        assert captured.catalog_stream == stream
        assert data.dataset is dataset and "TEST_SECRET_138" not in str(dataset)
        raise RuntimeError("stop before training")

    monkeypatch.setattr(bench, "run_training", train)
    with pytest.raises(RuntimeError, match="stop before training"):
        bench.main(["--config-file", str(recipe), "--output", str(output)])
    for path in output.iterdir():
        assert "TEST_SECRET_138" not in path.read_text(), path


def test_stale_node_local_output_is_rejected(tmp_path):
    old_manifest = {"schema_version": 1, "run_id": "previous-invocation"}
    (tmp_path / "run.json").write_text(json.dumps(old_manifest))
    with pytest.raises(ValueError, match="run ID"):
        bench.validate_output(tmp_path, {**old_manifest, "run_id": "new-invocation"})
    bench.validate_output(tmp_path, old_manifest)


@pytest.mark.parametrize("fail", [None, "train", "resume"])
def test_runner_reuses_train_and_records_failure(tmp_path, monkeypatch, fail):
    import torch.distributed as dist

    calls = []

    class Trainer:
        def __init__(self, path, *, benchmark):
            calls.append(("setup", benchmark))
            resume = "missing-checkpoint" if fail == "resume" else None
            self.config = SimpleNamespace(tokens=SimpleNamespace(train_steps=100),
                                          checkpoints=SimpleNamespace(resume_checkpoint_path=resume),
                                          save_as_yaml=lambda path: calls.append("resolved"))
            self.init_checkpoint_path = None  # nanotron could not resolve the resume
            self.metadata = SimpleNamespace(last_train_step=20)
            self.parallel_context = SimpleNamespace(dp_pg=None, tp_pg=None)
            self.telemetry_started_at = 10.0

        def train(self, dataloaders, *, max_steps):
            calls.append(("train", max_steps, self.config.tokens.train_steps))
            if fail == "train":
                raise RuntimeError("training failure")

    monkeypatch.setitem(sys.modules, "run_train", SimpleNamespace(
        DistributedTrainer=Trainer, get_dataloader=lambda trainer: {"stage": object()},
    ))
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(bench, "capture_context", lambda *args: {})
    state = {"rank": 0}
    if fail:
        with pytest.raises((RuntimeError, ValueError), match="failure|random initialization"):
            bench.run_training(tmp_path, 2, 3, state, 0.0)
    else:
        bench.run_training(tmp_path, 2, 3, state, 0.0)
    saved = json.loads((tmp_path / "rank0.json").read_text())
    assert saved["status"] == ("failed" if fail else "complete")
    assert (("train", 5, 100) in calls) is (fail != "resume")
    if not fail:
        assert saved["start_step"] == 20
        assert saved["startup_s"] == 10.0


@pytest.mark.parametrize("name,vram,peak", [
    ("NVIDIA H200 NVL", 150_000_000_000, 835.5),
    ("NVIDIA H200 SXM", 150_000_000_000, 989.5),
    ("NVIDIA H100 NVL", 100_000_000_000, 835.5),
    ("NVIDIA H100 80GB HBM3", 85_000_000_000, 989.5),
    ("NVIDIA A100-SXM4-80GB", 85_000_000_000, 312.0),
    ("NVIDIA A100 80GB PCIe", 85_000_000_000, 312.0),
    ("NVIDIA H200", 150_000_000_000, None),  # ambiguous variant
    ("NVIDIA H200 NVL MIG 1g.18gb", 18_000_000_000, None),
    ("NVIDIA H200 NVL", 18_000_000_000, None),  # slice with a full-device name
    ("unknown GPU", 150_000_000_000, None),
])
def test_dense_bf16_peak_uses_exact_gpu_variant(name, vram, peak):
    assert bench.gpu_peak(name, vram) == peak


def test_nic_speeds_keep_up_physical_links_only(tmp_path, monkeypatch):
    stats = {name: SimpleNamespace(isup=up, speed=speed) for name, up, speed in [
        ("eth0", True, 10000), ("unknown", True, -1), ("down", False, 100000), ("veth0", True, 400000),
    ]}
    for name in ("eth0", "unknown", "down"):
        (tmp_path / name / "device").mkdir(parents=True)
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(net_if_stats=lambda: stats))
    assert bench.nic_link_speeds(tmp_path) == {"eth0": 10000, "unknown": None}


def test_flop_capture_undoes_world_size_and_records_model_costs(monkeypatch):
    model_config = object()
    def modality_costs(config):
        assert config is model_config
        return {"legacy_north_g": 123.0}
    def flops(seconds, sequence, batch):
        assert (seconds, sequence, batch) == (1.0, 8, 1)
        return 2.0, 2.0
    monkeypatch.setitem(sys.modules, "nanotron.models.astropt3", SimpleNamespace(
        modality_flops_per_token=modality_costs))
    trainer = SimpleNamespace(
        parallel_context=SimpleNamespace(world_pg=SimpleNamespace(size=lambda: 4)),
        sequence_length=8, model_config=model_config,
        config=SimpleNamespace(model=SimpleNamespace(dtype="torch.bfloat16")),
        unwrapped_model=SimpleNamespace(get_flops_per_sec=flops),
    )
    assert bench.capture_flop_estimate(trainer) == {
        "dtype": "torch.bfloat16", "backbone_flops_per_token": 1e12,
        "modality_forward_flops_per_token": {"legacy_north_g": 123.0},
    }


def test_capture_reports_actual_catalog_policy(monkeypatch):
    spec = {"catalogs": [{"name": "sdss", "repo": "offline/sdss"}], "min_catalogs": 1}
    dataset = SimpleNamespace(
        catalog_stream=SimpleNamespace(spec=spec),
        config=SimpleNamespace(modalities=[{"name": "custom_mode"}]),
    )
    fake_torch = SimpleNamespace(
        __version__="test", version=SimpleNamespace(cuda=None),
        cuda=SimpleNamespace(current_device=lambda: 0, get_device_properties=lambda _: SimpleNamespace(
            name="offline device", total_memory=1234,
        )),
    )
    trainer = SimpleNamespace(
        config=SimpleNamespace(model=SimpleNamespace(init_method=object())),
        init_checkpoint_path=None,
    )
    monkeypatch.setattr(bench, "capture_flop_estimate", lambda _: {})
    monkeypatch.setattr(bench, "nic_link_speeds", dict)
    monkeypatch.setattr(bench, "revision", lambda _: {})
    context = bench.capture_context(fake_torch, trainer, SimpleNamespace(dataset=dataset, num_workers=0))
    report = context["loader"]
    assert report["modalities"] == dataset.config.modalities
    assert report["catalog_stream"] == spec
    spec["catalogs"][0]["storage_options"] = {"headers": {"Authorization": "private"}}
    context = bench.capture_context(fake_torch, trainer, SimpleNamespace(dataset=dataset, num_workers=0))
    assert "private" not in json.dumps(context)
    assert not {"legacy_catalog", "legacy_columns", "desi_catalog", "desi_columns"} & report.keys()
