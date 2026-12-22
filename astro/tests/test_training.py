"""Offline checks for YAML-driven N-modal training and launchers."""

import copy
import json
import os
import shlex
import shutil
import subprocess
import sys
from contextlib import closing, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml
from legacy_fixture import make_record

from astropt3.data import catalog_stream
from astropt3.data.echo import echo_draw
from astropt3.tokenization import BOS_ID, PAD_ID

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train as run  # pyright: ignore[reportMissingImports] -- scripts added above


@pytest.fixture
def default_recipe():
    return yaml.safe_load(run.DEFAULT_CONFIG.read_text())


@pytest.fixture
def default_stream(default_recipe):
    hf = run.loader.hf_config_from_modalities(
        default_recipe["model"]["model_config"]["modalities"]
    )
    spec = default_recipe["data_stages"][0]["data"]["dataset"]["catalog_stream"]
    return catalog_stream.CatalogStream(spec, hf)


@pytest.mark.parametrize("recipe", sorted(run.DEFAULT_CONFIG.parent.glob("*.yaml")), ids=lambda path: path.stem)
def test_all_recipes_use_configured_catalog_loader(recipe):
    config = yaml.safe_load(recipe.read_text())
    tokens = config["tokens"]
    for stage in config["data_stages"]:
        data = stage["data"]
        assert data["dataset"]["catalog_stream"]["catalogs"]
        assert "crossmatch_desi" not in data["dataset"]
        batches = run.loader.build_astropt3_dataloader(
            SimpleNamespace(**data["dataset"]), SimpleNamespace(**config["model"]["model_config"]),
            tokens["micro_batch_size"], tokens["sequence_length"], 0, 1,
        )
        assert isinstance(batches.dataset.catalog_stream, catalog_stream.CatalogStream)
        assert batches.dataset.echo_factor == data["dataset"].get("echo_factor", 1)


@pytest.mark.parametrize("crossmatch", [False, True])
def test_training_rejects_retired_selection(tmp_path, default_recipe, crossmatch):
    default_recipe["data_stages"][0]["data"]["dataset"]["crossmatch_desi"] = crossmatch
    with pytest.raises(ValueError, match="crossmatch_desi is removed"):
        run.prepare_config(default_recipe, tmp_path / "run")


def test_default_recipe_keeps_reserved_modality_tokens(default_recipe):
    model = default_recipe["model"]["model_config"]
    modalities = {m["name"]: m for m in model["modalities"]}
    assert model["vocab_size"] == 256
    assert modalities["spectra"]["token_ids"] == [223, 224, 225]
    assert modalities["sdss_spectra"]["token_ids"] == [223, 224, 225]
    rgb = modalities["galaxies"]
    assert rgb["image_format"] == "rgb" and "band" not in rgb
    assert rgb["token_ids"] == [23, 24, 25]
    assert (rgb["input_size"], rgb["patch_size"], rgb["max_positions"], rgb["image_crop"], rgb["image_resize"]) == (
        48, 4, 576, 0, 96,
    )
    used_ids = {i for m in modalities.values() for i in m["token_ids"]}
    assert used_ids.isdisjoint(range(11, 14))
    assert used_ids.isdisjoint(range(38, 56))
    assert used_ids.isdisjoint(range(142, 148))
    assert used_ids.isdisjoint(range(211, 214))
    for source, key, prefix, bands in (
        ("legacy_north", "image", "des", "grz"),
        ("legacy_south", "legacy_south_image", "des", "griz"),
        ("hsc", "hsc_image", "hsc", "grizy"),
    ):
        for band in bands:
            modality = modalities[f"{source}_{band}"]
            assert modality["token_ids"] == [220, 221, 222]
            assert modality["source"] == source and modality["record_keys"] == [key]
            assert modality["band"] == f"{prefix}-{band}"
            assert (modality["input_size"], modality["patch_size"], modality["max_positions"]) == (64, 8, 144)
    assert sum(m["family"] == "scalar" for m in modalities.values()) == 40
    assert len(modalities) == 55


def test_training_caps_loader_workers_on_one_gpu(tmp_path, default_recipe):
    default_recipe["data_stages"][0]["data"]["num_loading_workers"] = 8
    config = run.prepare_config(default_recipe, tmp_path / "run")
    assert config["data_stages"][0]["data"]["num_loading_workers"] == 4


@pytest.mark.parametrize("count", [1, 4])
def test_prepare_config_preserves_recipe_modalities_horizon_and_workers(tmp_path, default_recipe, count):
    modalities = default_recipe["model"]["model_config"]["modalities"][:count]
    for index, modality in enumerate(modalities):
        modality["name"] = f"survey_{index}"
        modality.pop("token_ids")
    default_recipe["model"]["model_config"]["modalities"] = modalities
    default_recipe["tokens"]["train_steps"] = 123
    default_recipe["data_stages"][0]["data"]["num_loading_workers"] = 2
    before = copy.deepcopy(default_recipe)
    config = run.prepare_config(default_recipe, tmp_path / "custom", tmp_path / "resume")
    assert default_recipe == before
    for section in ("model", "tokens", "optimizer", "logging"):
        assert config[section] == before[section]
    assert config["parallelism"] == {**before["parallelism"], "dp": 1}
    assert config["data_stages"][0]["data"]["num_loading_workers"] == 2
    assert config["general"]["run"] == "custom"
    assert config["checkpoints"] == {
        **before["checkpoints"], "checkpoints_path": str(tmp_path / "custom/checkpoints"),
        "resume_checkpoint_path": str(tmp_path / "resume"),
    }


@pytest.mark.parametrize(
    "configured,override,expected",
    [(None, None, 1), (4, None, 4), (4, 2, 2), (3, 1, 1)],
)
def test_echo_config_has_one_saved_source_of_truth(tmp_path, default_recipe, configured, override, expected):
    baseline = default_recipe
    dataset = baseline["data_stages"][0]["data"]["dataset"]
    if configured is None:
        dataset.pop("echo_factor", None)
    else:
        dataset["echo_factor"] = configured
    before = copy.deepcopy(baseline)
    config = run.prepare_config(baseline, tmp_path / "output", echo_factor=override)
    assert baseline == before
    restored = yaml.safe_load(yaml.safe_dump(config))
    assert restored["data_stages"][0]["data"]["dataset"]["echo_factor"] == expected
    assert run.wandb_config(restored, None)["echo_factor"] == expected


@pytest.mark.parametrize("factor", [0, -1, True, 1.5, "2"])
def test_echo_config_rejects_invalid_yaml_values(tmp_path, default_recipe, factor):
    baseline = default_recipe
    baseline["data_stages"][0]["data"]["dataset"]["echo_factor"] = factor
    with pytest.raises(ValueError, match="positive integer"):
        run.prepare_config(baseline, tmp_path / "output")


def test_wandb_config_keeps_training_settings_without_local_provenance(tmp_path, default_recipe):
    baseline = default_recipe
    config = run.prepare_config(baseline, tmp_path / "output", tmp_path / "resume")
    config["general"]["benchmark_csv_path"] = str(tmp_path / "benchmark.csv")
    config["provenance"] = {"commit": "private-commit", "source": str(tmp_path)}
    config["model"]["init_method"] = {"path": str(tmp_path / "init-checkpoint")}
    before = copy.deepcopy(config)
    payload = run.wandb_config(config, 1)
    assert config == before
    assert set(payload) == {"training", "stream", "max_steps", "echo_factor", "echo_order", "throughput_policy"}
    assert payload["echo_factor"] == 4
    assert str(tmp_path) not in json.dumps(payload)
    assert "private-commit" not in json.dumps(payload)
    assert "provenance" not in json.dumps(payload)
    assert payload["training"]["model"] == {
        key: value for key, value in config["model"].items() if key != "init_method"
    }
    assert payload["training"]["optimizer"] == config["optimizer"]
    assert payload["training"]["tokens"]["train_steps"] == 100_000
    assert payload["training"]["seed"] == config["general"]["seed"]
    assert payload["training"]["checkpoints"]["checkpoint_interval"] == 1000
    assert payload["stream"]["min_catalogs"] == 3
    assert payload["stream"]["how"] == "outer"
    serialized = json.dumps(payload)
    assert "catalog_stream" not in serialized
    assert "catalogs" not in payload["stream"]
    assert "anchors" not in payload["stream"]
    stream = config["data_stages"][0]["data"]["dataset"]["catalog_stream"]
    for catalog in stream["anchors"] + stream["catalogs"]:
        assert catalog["repo"] not in serialized
        assert catalog["repo"].split("@")[0] not in serialized
    assert payload["max_steps"] == 1
    payload["training"]["model"]["dtype"] = "changed"
    assert config == before


def sdss_spectrum():
    return {
        "flux": np.ones(512, dtype=np.float32),
        "lambda": (4000 * 10 ** (np.arange(512) * 1e-4)).astype(np.float32),
        "mask": np.zeros(512, dtype=bool),
    }


def hsc_image():
    flux = np.broadcast_to(
        np.linspace(-0.2, 1.0, 160, dtype=np.float32), (5, 160, 160)
    ).copy()
    return {
        "band": [f"hsc-{band}" for band in "grizy"],
        "flux": flux,
        "scale": np.full(5, 0.168, dtype=np.float32),
    }


class OfflineCatalogBatches(run.loader.PackedMicroBatches):
    """Keep real worker serialization/packing; replace only external records."""

    def _open_draws(self, worker, *, stop=None):
        assert worker is not None and worker.id == 0
        assert self.catalog_stream is not None
        record = make_record(1, image_only_fraction=0.0)
        record["spectrum_sdss"] = sdss_spectrum()
        record["hsc_image"] = hsc_image()
        while True:
            yield 0, iter([record])


def test_spawned_worker_includes_hsc(monkeypatch, default_recipe):
    monkeypatch.delenv("ASTROPT3_TELEMETRY_DIR", raising=False)
    monkeypatch.setattr(run.loader, "PackedMicroBatches", OfflineCatalogBatches)
    config = default_recipe
    batches = run.loader.build_astropt3_dataloader(
        dataset_args=SimpleNamespace(**{
            **config["data_stages"][0]["data"]["dataset"], "echo_factor": 1,
        }),
        model_config=SimpleNamespace(**config["model"]["model_config"]),
        micro_batch_size=1,
        sequence_length=1536,
        dp_rank=0,
        dp_size=1,
        num_workers=1,
        multiprocessing_context="spawn",
    )
    iterator = iter(batches)
    try:
        batch = next(iterator)
        assert batch["input_ids"].shape == (1, 1536)
        for band in "grizy":
            indices = batch[f"hsc_{band}_indices"]
            assert batch[f"hsc_{band}_values"].shape == (144, 64)
            assert indices.shape == (144,) and indices.dtype == torch.long
            assert (batch["input_ids"].reshape(-1)[indices] == 221).all()
        assert all(
            torch.isfinite(value).all()
            for key, value in batch.items()
            if key.endswith("_values")
        )
        assert all(isinstance(value, torch.Tensor) for value in batch.values())
    finally:
        iterator._shutdown_workers()


@pytest.mark.parametrize(
    "bad_field", ["shape", "bands", "scale", "missing_scale", "nan", "inf"]
)
def test_decoder_rejects_invalid_hsc_payloads(default_stream, bad_field):
    image = hsc_image()
    if bad_field == "shape":
        image["flux"] = image["flux"][:, :-1, :]
    elif bad_field == "bands":
        image["band"] = image["band"][::-1]
    elif bad_field == "scale":
        image["scale"][0] = 0.262
    elif bad_field == "missing_scale":
        del image["scale"]
    else:
        image["flux"][0, 80, 80] = float(bad_field)
    star = default_stream.stars[0]
    mapped: dict = {"object_id_hsc": "hsc-only"}
    mapped.update(
        {
            f"image_hsc.{field}": np.asarray(image.get(field))
            for field in star.nested["image_hsc"]
        }
    )
    with pytest.raises(ValueError, match="HSC Wide"):
        star.decode_row(mapped)


@pytest.mark.parametrize("args,tp,message", [
    (["--hsc-wide"], 1, "unrecognized arguments"),
    (["--echo-factor", "0"], 1, "positive integer"),
    (["--echo-factor", "-1"], 1, "positive integer"),
    (["--echo-factor", "1.5"], 1, "invalid int value"),
    ([], 2, "requires TP=PP=CP=EP=1"),
    (["--echo-factor", "3"], 2, "requires TP=PP=CP=EP=1"),
    (["--max-steps", "124"], 1, "max-steps must be in 1..123"),
])
def test_cli_rejects_invalid_input_before_outputs(monkeypatch, tmp_path, default_recipe, capsys,
                                                args, tp, message):
    default_recipe["tokens"]["train_steps"] = 123
    default_recipe["parallelism"]["tp"] = tp
    config_file = tmp_path / "recipe.yaml"
    config_file.write_text(yaml.safe_dump(default_recipe))
    output = tmp_path / "output"
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.delenv("NANOTRON_BENCHMARK", raising=False)
    monkeypatch.setattr(sys, "argv", ["train.py", "--config-file", str(config_file),
                                     "--output", str(output), *args])
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


def write_resume(path, model_config, *, echo_factor=None, step=64, legacy_crossmatch=None):
    checkpoint = path / str(step)
    checkpoint.mkdir(parents=True)
    (path / "latest.txt").write_text(f"{step}\n")
    (checkpoint / "model_config.json").write_text(json.dumps(model_config))
    dataset = {} if echo_factor is None else {"echo_factor": echo_factor}
    if legacy_crossmatch is not None:
        dataset["crossmatch_desi"] = legacy_crossmatch
    (checkpoint / "config.yaml").write_text(yaml.safe_dump({
        "data_stages": [{"data": {"dataset": dataset}}],
    }))


@pytest.mark.parametrize("count,factor,legacy_crossmatch", [(1, None, False), (4, 4, True)])
def test_resume_normalizes_modalities_and_preserves_legacy_checkpoint(
    tmp_path, default_recipe, default_stream, count, factor, legacy_crossmatch,
):
    model = default_recipe["model"]["model_config"]
    model["modalities"] = model["modalities"][:count]
    model["modalities"][0].update(name="legacy_patches")
    model["modalities"][0].pop("token_ids", None)
    saved = copy.deepcopy(model)
    registry = run.loader.hf_config_from_modalities(model["modalities"]).modality_registry()
    saved["modalities"] = list(reversed(registry.to_list()))
    write_resume(tmp_path, saved, echo_factor=factor, legacy_crossmatch=legacy_crossmatch)
    path = tmp_path / "64/config.yaml"
    before = path.read_bytes()
    restored_factor = run.validate_resume(tmp_path, model)
    assert restored_factor == (1 if factor is None else factor)
    config = run.prepare_config(default_recipe, tmp_path / "run", tmp_path, echo_factor=restored_factor)
    dataset = config["data_stages"][0]["data"]["dataset"]
    assert dataset["echo_factor"] == restored_factor
    assert dataset["catalog_stream"] == default_stream.spec
    assert "crossmatch_desi" not in dataset
    assert path.read_bytes() == before


@pytest.mark.parametrize("field,value", [
    ("missing", None), ("name", "renamed"), ("token_ids", [148, 149, 150]),
    ("source", "desi"), ("input_size", 3), ("max_positions", 512), ("band", "des-r"),
    ("pos_type", "index"),
])
def test_resume_rejects_generic_modality_mismatches(tmp_path, default_recipe, field, value):
    model = default_recipe["model"]["model_config"]
    if field == "band":
        # Exercise a valid config mismatch, not rejection of a fixed marker's identity.
        model["modalities"][0].update(name="custom_band")
    saved = copy.deepcopy(model)
    if field == "missing":
        saved["modalities"].pop(0)
    else:
        target_name = {
            "band": "custom_band",
            "token_ids": "gwh_redshift",
            "input_size": "gwh_redshift",
            "pos_type": "gwh_redshift",
        }.get(field, "sdss_spectra")
        next(m for m in saved["modalities"] if m["name"] == target_name)[field] = value
    write_resume(tmp_path, saved)
    with pytest.raises(ValueError, match="Checkpoint modalities differ"):
        run.validate_resume(tmp_path, model)


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["-1"],
        ["0,1"],
        ["invalid"],
        ["1", "extra"],
        ["1", ""],
        ["1", "--hsc-wide"],
        ["1", "--no-hsc-wide"],
        ["1", "0"],
        ["1", "-2"],
        ["1", "1.5"],
        ["1", "2", "3"],
        ["1", "--config-file"],
        ["1", "--config-file", ""],
        ["1", "--config-file", "recipe.yaml", "2"],
    ],
)
def test_launcher_rejects_invalid_gpu_arguments(args):
    result = subprocess.run(
        ["bash", str(run.REPO / "astro/scripts/run_train.bash"), *args],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "GPU_INDEX" in result.stderr


@pytest.mark.parametrize("echo_arg", [None, "2", "03"])
@pytest.mark.parametrize("custom_config", [False, True])
def test_launcher_selects_gpu_and_starts_full_run_without_offline_flags(tmp_path, monkeypatch, echo_arg, custom_config):
    monkeypatch.delenv("ASTROPT3_ENV", raising=False)
    repo = tmp_path / "repo"
    script = repo / "astro/scripts/run_train.bash"
    script.parent.mkdir(parents=True)
    script.write_text((run.REPO / "astro/scripts/run_train.bash").read_text())
    config_file = repo / "astro/configs/nanotron" / run.DEFAULT_CONFIG.name
    config_file.parent.mkdir(parents=True)
    config_file.write_text(run.DEFAULT_CONFIG.read_text())
    config_args = []
    if custom_config:
        config_file = tmp_path / "recipes/custom two-modal.yaml"
        config_file.parent.mkdir()
        config_file.write_text(run.DEFAULT_CONFIG.read_text())
        config_args = ["--config-file", str(config_file.relative_to(tmp_path))]
    result = subprocess.run(["bash", str(script), "3"], capture_output=True, text=True)
    assert result.returncode == 1
    assert "Requires" in result.stderr

    environment = tmp_path / "gpu env" if custom_config else repo / ".venv-astropt3"
    python = environment / "bin/python"
    python.parent.mkdir(parents=True)
    # Use a harmless installed binary; temporary filesystems may be mounted noexec.
    echo = shutil.which("echo")
    assert echo is not None
    python.symlink_to(echo)
    result = subprocess.run(
        ["bash", "-x", str(script), "3", *([echo_arg] if echo_arg else []), *config_args],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "NANOTRON_BENCHMARK": "1",
            "PYTHONPATH": "existing",
            **({"ASTROPT3_ENV": str(environment.relative_to(tmp_path))} if custom_config else {}),
        },
    )
    lines = result.stdout.splitlines()
    assert lines[0] == "GPU: 3"
    output = lines[1].removeprefix("Output: ")
    trace = next(
        shlex.split(line[2:])
        for line in result.stderr.splitlines()
        if line.startswith("+ exec env ")
    )
    assert trace[:8] == [
        "exec",
        "env",
        "-u",
        "HF_HUB_OFFLINE",
        "-u",
        "HF_DATASETS_OFFLINE",
        "-u",
        "NANOTRON_BENCHMARK",
    ]
    assert "CUDA_VISIBLE_DEVICES=3" in trace
    assert not any(arg.startswith("PYTHONPATH=") for arg in trace)
    assert trace[trace.index(str(python)) + 1 :] == [
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=1",
        "--rdzv-backend=c10d",
        "--rdzv-endpoint=127.0.0.1:0",
        "--max-restarts=0",
        "astro/scripts/train.py",
        "--config-file",
        str(config_file.resolve()),
        "--output",
        output,
        *(["--echo-factor", echo_arg] if echo_arg else []),
    ]
    assert Path(output).parent == tmp_path / "astroPTv3_telemetry"
    assert Path(output).name.startswith(f"{config_file.stem}-echo{echo_arg or 'config'}-")
    assert not Path(output).exists()


def test_slurm_launcher_uses_live_catalogs_without_starting_a_job(tmp_path):
    activate = tmp_path / "gpuenv/bin/activate"
    activate.parent.mkdir(parents=True)
    activate.write_text(
        f"export PATH={shlex.quote(str(Path(sys.executable).parent))}:$PATH\n"
        "scontrol() { printf 'test-node\\n'; }\n"
        "srun() {\n"
        "  printf 'offline=%s/%s\\n' \"${HF_HUB_OFFLINE-unset}\" \"${HF_DATASETS_OFFLINE-unset}\"\n"
        "  printf 'triton=%s\\n' \"${TRITON_CACHE_DIR-unset}\"\n"
        "  printf 'inductor=%s\\n' \"${TORCHINDUCTOR_CACHE_DIR-unset}\"\n"
        "  printf '%s\\n' \"$@\"\n"
        "}\n"
    )
    result = subprocess.run(
        ["bash", str(run.REPO / "astro/scripts/launch_slurm.sbatch"), str(run.DEFAULT_CONFIG)],
        check=True, capture_output=True, text=True,
        env={
            **os.environ, "ASTROPT3_ENV": str(activate.parent.parent),
            "SLURM_JOB_ID": "123", "SLURM_JOB_NODELIST": "test-node",
            "SLURM_NNODES": "1", "SLURM_GPUS_PER_NODE": "1", "DRY_RUN_STEPS": "",
            "CHECKPOINTS_ROOT": "", "AUTO_RESUME": "0",
            "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        },
    )
    lines = result.stdout.splitlines()
    assert "offline=unset/unset" in lines
    assert any(line.startswith("triton=") and "triton_cache_123" in line for line in lines)
    assert any(line.startswith("inductor=") and "inductor_cache_123" in line for line in lines)
    assert "--kill-on-bad-exit=1" in lines
    assert lines[-3:] == ["nanotron/run_train.py", "--config-file", str(run.DEFAULT_CONFIG)]


def test_slurm_launcher_auto_resumes_cleans_partials_and_skips_completed(tmp_path):
    activate = tmp_path / "venv/bin/activate"
    activate.parent.mkdir(parents=True)
    activate.write_text(
        f"export PATH={shlex.quote(str(Path(sys.executable).parent))}:$PATH\n"
        "scontrol() { printf 'node001\\nnode002\\n'; }\n"
        "srun() {\n"
        "  printf 'srun_invoked\\n'\n"
        "  printf '%s\\n' \"$@\"\n"
        "}\n"
    )
    ckpt_root = tmp_path / "ckpts"
    run_ckpt = ckpt_root / "astropt3-85m"
    run_ckpt.mkdir(parents=True)
    (run_ckpt / "latest.txt").write_text("1000\n")
    partial_dir = run_ckpt / "2000"
    partial_dir.mkdir()
    telem_dir = tmp_path / "telem"

    base_env = {
        **os.environ,
        "ASTROPT3_ENV": str(activate.parent.parent),
        "ASTROPT3_TELEMETRY_DIR": str(telem_dir),
        "CHECKPOINTS_ROOT": str(ckpt_root),
        "SLURM_JOB_ID": "456",
        "SLURM_JOB_NODELIST": "node[001-002]",
        "SLURM_NNODES": "2",
        "SLURM_GPUS_PER_NODE": "4",
        "DRY_RUN_STEPS": "",
    }

    # 1) Auto-resume sets resume_checkpoint_path and removes partial dirs > latest.txt.
    res = subprocess.run(
        ["bash", str(run.REPO / "astro/scripts/launch_slurm.sbatch"), str(run.DEFAULT_CONFIG)],
        check=True, capture_output=True, text=True, env=base_env,
    )
    lines = res.stdout.splitlines()
    assert "srun_invoked" in lines
    effective = Path(lines[-1])
    assert effective == telem_dir / "effective-config.yaml"
    cfg = yaml.safe_load(effective.read_text())
    assert cfg["checkpoints"]["checkpoints_path"] == str(run_ckpt)
    assert cfg["checkpoints"]["resume_checkpoint_path"] == str(run_ckpt)
    assert not partial_dir.exists()

    # 2) DRY_RUN_STEPS writes to shared telemetry dir and clears resume_checkpoint_path.
    dry = subprocess.run(
        ["bash", str(run.REPO / "astro/scripts/launch_slurm.sbatch"), str(run.DEFAULT_CONFIG)],
        check=True, capture_output=True, text=True, env={**base_env, "DRY_RUN_STEPS": "10"},
    )
    dry_cfg = yaml.safe_load(Path(dry.stdout.splitlines()[-1]).read_text())
    assert dry_cfg["tokens"]["train_steps"] == 10
    assert dry_cfg["checkpoints"]["checkpoints_path"] == f"{run_ckpt}-dryrun"
    assert dry_cfg["checkpoints"]["resume_checkpoint_path"] is None

    # 3) Completed run (latest.txt >= train_steps) exits 0 without invoking srun.
    (run_ckpt / "latest.txt").write_text("100000\n")
    done = subprocess.run(
        ["bash", str(run.REPO / "astro/scripts/launch_slurm.sbatch"), str(run.DEFAULT_CONFIG)],
        check=True, capture_output=True, text=True, env=base_env,
    )
    assert "ALREADY COMPLETE" in done.stdout
    assert "srun_invoked" not in done.stdout


def echo_record(record, index, factor):
    """Make a hand-counted step record for the wall-time aggregation tests."""
    result = {**record, "echo_index": index, "echo_factor": factor}
    for prefix, include in (("fresh", index == 0), ("replayed", index != 0)):
        for key in ("micro_batches", "tokens_nonpad", "rows"):
            result[f"{prefix}_{key}"] = record[key] if include else 0
        for key in ("loss_tokens", "target_values"):
            result[f"{prefix}_{key}"] = {
                name: count if include else 0 for name, count in record[key].items()
            }
    return result


def echo_loader(batches, config, *, echo_factor=1, seed=42):
    return run.telemetry.TelemetryLoader(
        echo_draw(batches, config, echo_factor=echo_factor, seed=seed), enabled=False,
    )


@pytest.mark.parametrize("start_step", [0, 100])
def test_throughput_counts_wall_time_across_warmup_echoes_and_resume(start_step):
    names = ("legacy_patches", "desi_flux", "hsc_patches")
    meter = run.Throughput(names, train_steps=start_step + 13, start_step=start_step)
    base = {
        "micro_batches": 1, "tokens_nonpad": 100, "rows": 2,
        "step_seconds": 10.0, "loader_wait_s": 8.0, "utilisation_packing": 0.8,
        "loss_tokens": {"legacy_patches": 70, "hsc_patches": 10}, "target_values": {},
    }
    warmup = meter.observe(start_step + 10, echo_record(base, 0, 2))
    assert warmup["throughput/warmup"]
    assert "throughput/cumulative_nonpad_tokens_per_s" not in warmup
    replay = meter.observe(start_step + 11, echo_record(
        {**base, "step_seconds": 2.0, "loader_wait_s": 0.0}, 1, 2))
    assert replay["throughput/cumulative_fresh_nonpad_tokens_per_s"] == 0
    assert replay["data/fresh_legacy_patches_loss_tokens"] == 0
    fresh = echo_record({**base, "tokens_nonpad": 300}, 0, 2)
    metrics = meter.observe(start_step + 12, fresh)
    assert metrics["data/stall_fraction"] == 0.8
    for kind in ("rolling", "cumulative"):
        assert metrics[f"throughput/{kind}_nonpad_tokens_per_s"] == pytest.approx(400 / 12)
    assert metrics["throughput/cumulative_fresh_nonpad_tokens_per_s"] == pytest.approx(300 / 12)
    assert metrics["throughput/cumulative_rows_per_s"] == pytest.approx(4 / 12)
    assert metrics["throughput/cumulative_fresh_rows_per_s"] == pytest.approx(2 / 12)
    assert {key for key in metrics if key.endswith("_loss_tokens")} == {
        f"data/{prefix}{name}_loss_tokens" for name in names for prefix in ("", "fresh_", "replayed_")
    }
    for name, count in zip(names, (70, 0, 10), strict=True):
        assert metrics[f"data/{name}_loss_tokens"] == count
        assert metrics[f"data/{name}_token_fraction"] == pytest.approx(count / 80)
    assert metrics["throughput/eta_hours"] == pytest.approx(6 / 3600)
    assert meter.observe(start_step + 13, fresh)["throughput/eta_hours"] == 0
    assert meter.observe(start_step + 14, fresh)["throughput/eta_hours"] == 0
    for duration in (0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="duration"):
            meter.observe(start_step + 15, {**fresh, "step_seconds": duration})


@pytest.fixture
def echo_batch(default_recipe):
    """Multiple objects per row, unequal spans, four surveys and absent modalities."""
    from astropt3.data.packing import ObjectSequencer, PackedCollator

    names = {"legacy_north_g", "spectra", "sdss_spectra", "hsc_g"}
    modalities = default_recipe["model"]["model_config"]["modalities"]
    hf = run.loader.hf_config_from_modalities([m for m in modalities if m["name"] in names])
    full = make_record(1, image_only_fraction=0.0)
    full.update(spectrum_sdss=sdss_spectrum(), hsc_image=hsc_image())
    records = [
        full,
        {"object_id": "image-only", "image": full["image"]},
        {"object_id": "spectrum-only", "spectrum": full["spectrum"]},
        {**full, "object_id": "another-full"},
    ]
    objects = [ObjectSequencer(hf).build(record) for record in records]
    packed = PackedCollator(hf, seq_len=1024).collate_rows(
        [objects[:2], objects[2:], []]
    )
    return hf, run.loader.flatten_packed_batch(packed, hf, 1024)


def test_echo_shuffle_preserves_multi_object_rows_and_patch_alignment(echo_batch):
    config, batch = echo_batch
    before = {key: value.clone() for key, value in batch.items()}
    changed = False
    for echoed in echo_loader([batch], config, echo_factor=3, seed=42):
        seq_len = echoed["input_ids"].shape[1]
        flat_ids = echoed["input_ids"].reshape(-1)
        by_placeholder: dict[int, torch.Tensor] = {}
        for name in config.modality_registry().names():
            _, placeholder, _ = config.modality_registry().get_config(name).token_ids
            indices = echoed[f"{name}_indices"]
            assert (flat_ids[indices] == placeholder).all()
            mask = torch.zeros_like(flat_ids, dtype=torch.bool)
            mask[indices] = True
            prev = by_placeholder.get(placeholder)
            if prev is not None:
                assert not (prev & mask).any()
                by_placeholder[placeholder] = prev | mask
            else:
                by_placeholder[placeholder] = mask
            assert echoed[f"{name}_values"] is batch[f"{name}_values"]
            assert echoed[f"{name}_positions"] is batch[f"{name}_positions"]
        for placeholder, union_mask in by_placeholder.items():
            assert torch.equal(union_mask, flat_ids == placeholder)
        assert echoed["position_ids"] is batch["position_ids"]
        assert echoed["cu_seqlens"] is batch["cu_seqlens"]
        for r_idx, (old_row, new_row) in enumerate(
            zip(batch["input_ids"].tolist(), echoed["input_ids"].tolist(), strict=True)
        ):
            row_offset = r_idx * seq_len
            starts = [i for i, token in enumerate(old_row) if token == BOS_ID]
            ends = starts[1:] + [old_row.index(PAD_ID)] if starts else []
            for start, end in zip(starts, ends, strict=True):
                old_spans, new_spans = {}, {}
                lo, hi = row_offset + start, row_offset + end
                for name in config.modality_registry().names():
                    for src, row, spans in ((batch, old_row, old_spans), (echoed, new_row, new_spans)):
                        idx = src[f"{name}_indices"]
                        positions = idx[(idx >= lo) & (idx < hi)] - row_offset
                        if len(positions):
                            a, b = int(positions[0]) - 1, int(positions[-1]) + 1
                            spans[name] = row[a:b + 1]
                assert old_spans == new_spans
                assert new_row[start] == BOS_ID
                if len(old_spans) == 1:
                    assert old_row[start:end] == new_row[start:end]
                changed |= old_row[start:end] != new_row[start:end]
            assert new_row[len(new_row) - new_row.count(PAD_ID):] == [PAD_ID] * new_row.count(PAD_ID)
    assert changed
    for key in before:
        assert torch.equal(batch[key], before[key])


@pytest.mark.parametrize("factor,hsc_only", [(2, True), (3, False)])
def test_echo_runs_independent_model_optimizer_updates(echo_batch, tiny_config, factor, hsc_only):
    from astropt3 import AstroPT3Config, AstroPT3Model
    from astropt3.data.packing import ObjectSequencer, PackedCollator

    config, batch = echo_batch
    if hsc_only:
        sequence = ObjectSequencer(config).build({"object_id": "hsc-only", "hsc_image": hsc_image()})
        batch = run.loader.flatten_packed_batch(PackedCollator(config, seq_len=512)([sequence]), config, 512)
    model = AstroPT3Model(AstroPT3Config(**{
        **tiny_config.to_dict(), "modalities": config.modalities, "vocab_size": config.vocab_size,
    })).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    snapshots = []
    original = {key: value.clone() for key, value in batch.items()}
    for echoed in echo_loader([batch], config, echo_factor=factor):
        # CPU counterpart of nanotron's non-mutating top-level device transfer.
        moved = {key: value.to("cpu", copy=True, memory_format=torch.contiguous_format,
                               non_blocking=True) for key, value in echoed.items()}
        optimizer.zero_grad()
        result = model(**run.loader.regroup_micro_batch(moved, config.modality_registry().names()))
        assert torch.isfinite(result.loss)
        assert set(result.modality_losses) == ({"hsc_g"} if hsc_only else set(config.modality_registry().names()))
        weights = {"image": 1.0, "spectrum": 1.0, "scalar": 0.1}
        families = result.family_losses
        torch.testing.assert_close(result.loss, sum(weights[f] * families[f] for f in families)
                                   / sum(weights[f] for f in families))
        result.loss.backward()
        for module in (model.flows["photon_2d"], model.decoders["photon_2d"]):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        optimizer.step()
        snapshots.append(next(model.parameters()).detach().clone())
    assert len(snapshots) == factor
    assert all(not torch.equal(a, b) for a, b in zip(snapshots[:-1], snapshots[1:], strict=True))
    for key in batch:
        assert torch.equal(batch[key], original[key])


@pytest.mark.gpu
def test_pinned_echo_cache_survives_nanotron_device_transfer(echo_batch):
    sanity_check_dataloader = pytest.importorskip("nanotron.data.dataloader").sanity_check_dataloader

    config, batch = echo_batch
    pinned = {key: value.pin_memory() for key, value in batch.items()}
    before = {key: value.clone() for key, value in pinned.items()}
    echoed = echo_loader([pinned], config, echo_factor=3)
    for cpu_batch in echoed:
        assert all(value.is_pinned() for value in cpu_batch.values())
        transferred = next(sanity_check_dataloader(
            iter([cpu_batch]), None,  # pyright: ignore[reportArgumentType] -- no process groups used with checks disabled
            SimpleNamespace(general=SimpleNamespace(ignore_sanity_checks=True)),  # pyright: ignore[reportArgumentType] -- only this config field is read
        ))
        torch.cuda.synchronize()
        for key, value in transferred.items():
            assert isinstance(value, torch.Tensor)
            assert value.device.type == "cuda"
            torch.testing.assert_close(value.cpu(), cpu_batch[key])
        transferred_ids = transferred["input_ids"]
        assert isinstance(transferred_ids, torch.Tensor)
        transferred_ids.zero_()
        for key in before:
            assert torch.equal(pinned[key], before[key])


def test_echo_telemetry_counts_and_wait_attribution(echo_batch, monkeypatch, tmp_path):
    config, batch = echo_batch
    clock = [0.0]
    monkeypatch.setenv(run.telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(run.telemetry.time, "perf_counter", lambda: clock[0])

    def source():
        for _ in range(2):
            clock[0] += 5.0
            yield from echo_draw([batch], config, echo_factor=3, seed=42)

    wrapped = run.telemetry.instrument(source(), echo_factor=3)
    assert isinstance(wrapped, run.telemetry.TelemetryLoader)
    run.telemetry.drain_step()
    records = []
    for _ in wrapped:
        record = run.telemetry.drain_step()
        records.append(record)
        run.telemetry.write_step(len(records), record)
    assert [r["loader_wait_s"] for r in records] == [5, 0, 0, 5, 0, 0]
    assert [r["echo_index"] for r in records] == [0, 1, 2, 0, 1, 2]
    assert sum(r["fresh_micro_batches"] for r in records) == 2
    assert sum(r["replayed_micro_batches"] for r in records) == 4
    assert sum(r["fresh_rows"] for r in records) == 8
    assert sum(r["replayed_rows"] for r in records) == 16
    saved = [json.loads(line) for line in (tmp_path / "steps.rank0.jsonl").read_text().splitlines()]
    assert [r["echo_index"] for r in saved] == [0, 1, 2, 0, 1, 2]


@pytest.mark.parametrize("custom_config,resuming,override,expected_factor,nonfinite", [
    (False, False, None, 4, None),
    (True, True, None, 3, None),
    (True, True, 2, 2, None),
    (True, False, None, 4, "loss"),
    (True, False, None, 4, "grad"),
])
def test_main_wires_echo_accounting_and_restarts_mid_group(
    monkeypatch, tmp_path, default_recipe, custom_config, resuming, override, expected_factor, nonfinite,
):
    monkeypatch.syspath_prepend(str(run.REPO / "nanotron/src"))
    source_record = make_record(1, image_only_fraction=0.0)
    source_record.update(spectrum_sdss=sdss_spectrum(), hsc_image=hsc_image())
    config_args = []
    if custom_config:
        modalities = default_recipe["model"]["model_config"]["modalities"]
        modalities = [m for m in modalities if m["name"] in {"legacy_north_g", "spectra"}]
        for index, name in enumerate(("legacy_patches", "desi_flux")):
            modalities[index].update(name=name)
            modalities[index].pop("token_ids", None)
        default_recipe["model"]["model_config"]["modalities"] = modalities
        default_recipe["tokens"]["train_steps"] = 123
        default_recipe["logging"]["iteration_step_info_interval"] = 10
        default_recipe["optimizer"]["clip_grad"] = 1.0 if nonfinite == "grad" else None
        default_recipe["data_stages"][0]["data"]["num_loading_workers"] = 0
        config_file = tmp_path / "custom.yaml"
        config_file.write_text(yaml.safe_dump(default_recipe))
        config_args = ["--config-file", str(config_file)]
    names = [modality["name"] for modality in default_recipe["model"]["model_config"]["modalities"]]
    resume = tmp_path / "checkpoints"
    if resuming:
        write_resume(resume, default_recipe["model"]["model_config"], echo_factor=3, step=2)
    output, consumed = tmp_path / "run", []

    class FakeTrainer:
        def __init__(self, effective, benchmark):
            config = yaml.safe_load(Path(effective).read_text())
            assert config["tokens"] == default_recipe["tokens"]
            self.init_checkpoint_path = config["checkpoints"]["resume_checkpoint_path"]
            self.metadata = SimpleNamespace(last_train_step=2 if self.init_checkpoint_path else 0)
            self.rng_restored = bool(self.init_checkpoint_path)
            self.num_params = {"total": 1}
            self.dataset_args = SimpleNamespace(**config["data_stages"][0]["data"]["dataset"])
            self.model_config = SimpleNamespace(modality_names=lambda: names, **config["model"]["model_config"])
            self.config = SimpleNamespace(
                save_as_yaml=lambda path: path.write_text(yaml.safe_dump(config)),
                optimizer=SimpleNamespace(**config["optimizer"]),
            )
            self.log_interval = config["logging"]["iteration_step_info_interval"]
            self.lr_scheduler = SimpleNamespace(get_last_lr=lambda: [0.001])

        def training_step(self, dataloader):
            next(dataloader)
            step = self.metadata.last_train_step + 1
            loss = torch.tensor(float("nan") if nonfinite == "loss" and step == 2 else float(step))
            if self.config.optimizer.clip_grad is not None:
                self.grad_norm_unclipped = torch.tensor(
                    float("nan") if nonfinite == "grad" and step == 2 else 2.0,
                )
            outputs = []
            for loss_sum, count in ((6, 3), (8, 1), (0, 0)):
                stats = torch.zeros(len(names) + 3, 2, dtype=torch.float64)
                stats[0] = torch.tensor([loss_sum, count])
                outputs.append({"loss_stats": stats})
            return outputs, loss, None, None

        def train_step_logs(self, *args):
            pass

        def train(self, dataloaders, max_steps, enable_validation):
            assert enable_validation  # still on when using LoggedTrainer(..., benchmark=True)
            with closing(iter(dataloaders["stage"])) as iterator:
                for index in range(max_steps):
                    result = self.training_step(iterator)
                    self.metadata.last_train_step += 1
                    self.validation_metrics = {"val/image_family_loss": -0.25} if index == 0 else {}
                    if (self.metadata.last_train_step - 1) % self.log_interval == 0:
                        self.train_step_logs(*result)
                    record = {**run.telemetry.drain_step(), "step_seconds": 1.0}
                    run.telemetry.write_step(self.metadata.last_train_step, record)

    class Source(run.loader.PackedMicroBatches):
        def _open_draws(self, worker, *, stop=None):
            for epoch in range(3):
                consumed.append(epoch)
                yield epoch, iter([source_record])

    def get_dataloader(trainer):
        return {"stage": run.loader.build_astropt3_dataloader(
            trainer.dataset_args, trainer.model_config, 1, 1536, 0, 1,
            num_workers=0, multiprocessing_context=None,
        )}

    tracker = Mock(url="https://wandb.ai/test/echo", id="test", summary={})
    init = Mock(return_value=nullcontext(tracker))
    for name, attributes in {
        "run_train": {"DistributedTrainer": FakeTrainer, "get_dataloader": get_dataloader},
        "benchmark_throughput": {"revision": lambda path: {}},
        "wandb": {"init": init, "Settings": lambda **kwargs: kwargs},
    }.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(run.loader, "PackedMicroBatches", Source)
    monkeypatch.setattr(run.telemetry, "write_step", run.telemetry.write_step)
    monkeypatch.setattr(run.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(run.torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(run.torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(run.torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.delenv("NANOTRON_BENCHMARK", raising=False)
    monkeypatch.delenv("ASTROPT3_TELEMETRY_DIR", raising=False)
    monkeypatch.setattr(sys, "argv", ["train.py", "--output", str(output), "--max-steps", "2", *config_args,
                                     *(["--echo-factor", str(override)] if override else []),
                                     *(["--resume-from", str(resume)] if resuming else [])])
    with pytest.raises(ValueError, match="Non-finite") if nonfinite else nullcontext():
        run.main()
    state = json.loads((output / "run.json").read_text())
    logged = [(call.kwargs["step"], call.args[0]) for call in tracker.log.call_args_list]
    if nonfinite:
        assert state["status"] == "failed"
        assert state["completed_steps"] == 1
        assert [step for step, _ in logged] == [1]
        return
    records = [json.loads(line) for line in (output / "telemetry/steps.rank0.jsonl").read_text().splitlines()]
    assert consumed[:1] == [0] and len(consumed) <= 2
    assert [record["echo_index"] for record in records] == [0, 1]
    assert [record["fresh_micro_batches"] for record in records] == [1, 0]
    assert [step for step, _ in logged] == ([3, 4] if resuming else [1, 2])
    for step, metrics in logged:
        assert metrics["train/loss"] == step
        assert metrics[f"train/{names[0]}_loss"] == 3.5
        assert metrics[f"loss_count/{names[0]}"] == 4
        assert metrics[f"loss_count/{names[1]}"] == 0
        assert f"train/{names[1]}_loss" not in metrics
        assert metrics["train/lr"] == 0.001
        assert ("train/grad_norm" in metrics) == (default_recipe["optimizer"]["clip_grad"] is not None)
    assert [metrics.get("val/image_family_loss") for _, metrics in logged] == [-0.25, None]
    assert [metrics["data/echo_index"] for _, metrics in logged] == [0, 1]
    payload = init.call_args.kwargs["config"]
    assert payload["echo_factor"] == expected_factor
    assert "catalog_stream" not in json.dumps(payload)
    assert {key for key in logged[0][1] if key.endswith("_token_fraction")} == {
        f"data/{name}_token_fraction" for name in names
    }
    assert state["echo_factor"] == expected_factor
    assert state["target_steps"] == default_recipe["tokens"]["train_steps"]
    for filename in ("effective.yaml", "resolved.yaml"):
        effective = yaml.safe_load((output / filename).read_text())
        assert effective["data_stages"][0]["data"]["dataset"]["echo_factor"] == expected_factor
    assert state["status"] == "startup-check-passed"
    if resuming:
        assert state["rng_restored"]
