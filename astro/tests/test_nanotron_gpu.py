"""Phase 3 GPU verification (gpu-marked; excluded from the default CPU run).

Covers the plan's Phase 3 gates:

- tiny-config HF<->nanotron conversion + forward-loss parity on a fixed
  synthetic batch (bf16 tolerance: nanotron rotates at absolute row positions
  while HF restarts per object — RoPE is relative so the scores agree, but
  float trajectories differ; plus flash-attn vs sdpa);
- replicated-module gradients with curriculum noise across TP=2
  (scripts/tp2_grad_check.py; skipped with fewer than 2 visible GPUs);
- network-marked 50-step nanotron run on live catalogs whose final
  checkpoint converts, loads via ``AutoModel.from_pretrained`` and reproduces
  the val loss.

Environment: nanotron (editable ../nanotron) + flash-attn + astropt3 on a
CUDA machine — the ``[train]`` extra. flash-attn has no prebuilt wheel for
every torch/cuda combo; a torch 2.8 + cu12 venv with the matching
Dao-AILab release wheel works on A100 (see docs/training.md §1). Run:

    pytest -m gpu tests/test_nanotron_gpu.py -v
"""

import importlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict
from itertools import count, islice
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from legacy_fixture import TINY_CATALOG_STREAM, make_record

from astropt3.configuration_astropt3 import DEFAULT_MODALITIES
from astropt3.tokenization import required_vocab_size

pytestmark = pytest.mark.gpu

ASTRO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ASTRO_DIR.parent
NANOTRON_DIR = REPO_ROOT / "nanotron"
TOOLS_DIR = NANOTRON_DIR / "tools" / "astropt3"

MBS = 2
SEQ_LEN = 896
# bf16 forward parity: different-but-equivalent RoPE position conventions and
# flash-attn vs sdpa kernels bound the achievable agreement
REL_TOL = 3e-2
LOSS_RE = re.compile(r"lm_loss: ([0-9.eE+-]+)")


def run_train(config: dict, workdir: Path, name: str, timeout: int = 5400) -> str:
    """Run a bounded Nanotron training job with an ephemeral rendezvous port."""
    config_path = workdir / f"{name}.yaml"
    try:
        config_path.write_text(yaml.safe_dump(config))
    except OSError as error:
        raise RuntimeError(f"cannot write {config_path}") from error
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=1",
            "--rdzv-backend=c10d",
            "--rdzv-endpoint=localhost:0",
            str(NANOTRON_DIR / "run_train.py"),
            "--config-file",
            str(config_path),
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "CUDA_DEVICE_MAX_CONNECTIONS": "1"},
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    return result.stdout


def losses_from(stdout: str) -> list[float]:
    return [float(m) for m in LOSS_RE.findall(stdout)]


def _load_yaml(path: Path) -> dict:
    try:
        value = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise RuntimeError(f"cannot load YAML from {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping in {path}")
    return value


def _load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot load JSON from {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping in {path}")
    return value


def _dist_env(port: int = 29123) -> dict:
    env = {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    }
    for key, value in env.items():
        os.environ.setdefault(key, value)
    return env


def make_nt():
    """Late imports so CPU-only collection of this module stays possible."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    pytest.importorskip("nanotron")
    pytest.importorskip("flash_attn")
    _dist_env()
    sys.path.insert(0, str(TOOLS_DIR))
    config_module = importlib.import_module("nanotron.config")
    models = importlib.import_module("nanotron.models")
    model_module = importlib.import_module("nanotron.models.astropt3")
    parallel = importlib.import_module("nanotron.parallel")
    trainer = importlib.import_module("nanotron.trainer")
    return SimpleNamespace(
        config_cls=config_module.AstroPT3Config,
        model_cls=model_module.AstroPT3ForTraining,
        build_model=models.build_model,
        mark_tied_parameters=trainer.mark_tied_parameters,
        convert_weights=importlib.import_module("convert_weights"),
        to_hf=importlib.import_module("convert_nanotron_to_hf"),
        from_hf=importlib.import_module("convert_hf_to_nanotron"),
        parallel_context=parallel.ParallelContext(
            data_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=1
        ),
        serialize=importlib.import_module("nanotron.serialize"),
    )


@pytest.fixture(scope="session")
def nt():
    return make_nt()


def tiny_nt_config(nt, modalities=None, vocab_size=None, **overrides):
    if modalities is None:
        modalities = [DEFAULT_MODALITIES[0], *DEFAULT_MODALITIES[3:]]
    return nt.config_cls(
        hidden_size=64,
        num_hidden_layers=4,  # crosses one NoPE layer (idx 3)
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        max_position_embeddings=4096,
        rope_theta=100000.0,
        no_rope_layer=4,
        rms_norm_eps=1e-6,
        modalities=modalities,
        vocab_size=required_vocab_size(modalities) if vocab_size is None else vocab_size,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        tie_word_embeddings=False,
        attention_bias=False,
        _attn_implementation="flash_attention_2",
        _use_qkv_packed=True,
        _use_doc_masking=True,
        log_attn_probs=False,
        **overrides,
    )


def smoke_config(nt, workdir):
    """Shrink the current recipe without maintaining a second training YAML."""
    config = _load_yaml(ASTRO_DIR / "configs/nanotron/astropt3-85m.yaml")
    config["general"]["run"] = "test-tiny"
    model = config["model"]["model_config"]
    model.update(asdict(tiny_nt_config(
        nt, modalities=model["modalities"], vocab_size=model["vocab_size"], use_cache=False,
        _fused_rms_norm=False, _fused_rotary_emb=False,
    )))
    stage = config["data_stages"][0]
    stage["name"] = "lsdb-experimental"
    stage["data"]["num_loading_workers"] = 0
    stage["data"]["dataset"]["echo_factor"] = 1
    stage["data"]["dataset"]["is_astropt3_streaming"] = False  # Loader dispatch, not this flag, sets the ledger.
    config["parallelism"]["dp"] = 1  # the recipe's cluster DP; the smoke run uses one GPU
    config["optimizer"]["zero_stage"] = 0
    config["optimizer"]["learning_rate_scheduler"].update(
        lr_warmup_steps=10, lr_decay_starting_step=40, lr_decay_steps=10
    )
    config["tokens"].update(train_steps=50, micro_batch_size=4)
    config["checkpoints"].update(
        checkpoints_path=str(workdir / "checkpoints"), checkpoint_interval=50,
        checkpoint_schedule=None,
    )
    return config


def build_nt_model(nt, nt_config):
    parallel_config = nt.convert_weights.make_parallel_config()
    model = nt.build_model(
        model_builder=lambda: nt.model_cls(
            config=nt_config,
            parallel_context=nt.parallel_context,
            parallel_config=parallel_config,
            random_states=None,
        ),
        parallel_context=nt.parallel_context,
        dtype=torch.bfloat16,
        device=torch.device("cuda"),
    )
    nt.mark_tied_parameters(model=model, parallel_context=nt.parallel_context)
    return model


def micro_batch(hf_config, device="cuda", skip=0, catalog_stream=TINY_CATALOG_STREAM, record=make_record):
    from astropt3.data.nanotron_loader import PackedMicroBatches

    # The spec must cover the config's modalities; its streams are never opened.
    dataset = PackedMicroBatches(hf_config, MBS, SEQ_LEN, catalog_stream=catalog_stream)
    # Parity needs deterministic tensors, not a live LSDB connection.
    records = (record(i) for i in count())
    flat = next(islice(dataset._pack_records(records), skip, None))
    return {k: v.to(device) for k, v in flat.items()}


def regroup(flat: dict, names) -> dict:
    """Flat nanotron micro-batch -> HF AstroPT3Model kwargs."""
    from astropt3.data.nanotron_loader import regroup_micro_batch

    return regroup_micro_batch(flat, names)


@pytest.fixture(scope="session")
def matched_models(nt):
    """HF tiny model and a nanotron model carrying identical weights."""
    import astropt3  # noqa: F401 -- registers Auto classes
    from astropt3 import AstroPT3Model

    nt_config = tiny_nt_config(nt, jetformer_flow_hidden=32)
    nt_config.modality("legacy_north_g")["pre_flow_noise_max"] = 0.4
    hf_config = nt.to_hf.get_hf_config(nt_config)
    assert hf_config.jetformer_flow_hidden == 32
    assert hf_config.modality_registry().get_config("legacy_north_g").pre_flow_noise_max == 0.4
    assert nt.from_hf.get_nanotron_config(hf_config).modality("legacy_north_g")["pre_flow_noise_max"] == 0.4
    torch.manual_seed(0)
    hf_model = AstroPT3Model(hf_config)
    nt_model = build_nt_model(nt, nt_config)
    nt.from_hf.convert_hf_to_nt(hf_model, nt_model, nt_config)
    torch.nn.Module.cuda(hf_model)
    torch.nn.Module.to(hf_model, dtype=torch.bfloat16)
    hf_model.eval()
    nt_model.eval()
    return hf_model, nt_model, nt_config, hf_config


def assert_loss_metrics(nt_out, hf_out, config, flat):
    from nanotron.astropt3_metrics import FAMILIES, reduce_loss_metrics

    names = config.modality_names()
    metrics = reduce_loss_metrics([nt_out], names)
    counts = {name: len(flat[f"{name}_values"]) for name in names}
    for name in names:
        assert metrics[f"loss_count/{name}"] == counts[name]
        if counts[name]:
            assert metrics[f"{name}_loss"] == pytest.approx(hf_out.modality_losses[name].item(), rel=REL_TOL)
        else:
            assert f"{name}_loss" not in metrics
    for family in FAMILIES:
        members = [n for n in names if counts[n] and config.modality(n)["family"] == family]
        count = sum(counts[n] for n in members)
        assert metrics[f"loss_count/{family}_family"] == count
        if count:
            loss_sum = sum(hf_out.modality_losses[n].item() * counts[n]
                           / (1 if family == "scalar" else config.modality(n)["input_size"]) for n in members)
            assert metrics[f"{family}_family_loss"] == pytest.approx(loss_sum / count, rel=REL_TOL)
        else:
            assert f"{family}_family_loss" not in metrics


@pytest.mark.parametrize("training, frac", [(False, 1 / 3), (True, 1 / 3), (True, 1.0)])
def test_forward_loss_parity(nt, matched_models, training, frac):
    hf_model, nt_model, nt_config, hf_config = matched_models
    flat = micro_batch(hf_config)
    names = hf_config.modality_registry().names()
    for model in (hf_model, nt_model):
        model.train(training)
        model.set_jet_noise_frac(frac)
    try:
        with torch.no_grad():
            torch.manual_seed(17)
            nt_out = nt_model(**flat)
            torch.manual_seed(17)
            hf_out = hf_model(**regroup(flat, names))
    finally:
        hf_model.eval()
        nt_model.eval()

    nt_loss = nt_out["loss"].item()
    hf_loss = hf_out.loss.item()
    assert nt_loss == pytest.approx(hf_loss, rel=REL_TOL), f"NT={nt_loss}, HF={hf_loss}"
    assert_loss_metrics(nt_out, hf_out, nt_config, flat)


def test_heavily_padded_large_microbatch_forward_and_parity(nt, matched_models):
    """32x4096 (>65,535 pad tokens) stays under FA2's CUDA grid limit and matches unpadded loss."""
    from astropt3.modalities import packed_cu_seqlens

    _, nt_model, nt_config, hf_config = matched_models
    base = micro_batch(hf_config, device="cuda")
    mbs, seq_len = 32, 4096
    old_seq_len = base["input_ids"].shape[1]
    padded = {}
    for key, val in base.items():
        if key in ("input_ids", "position_ids"):
            full = torch.zeros((mbs, seq_len), dtype=val.dtype, device=val.device)
            full[: val.shape[0], : val.shape[1]] = val
            padded[key] = full
        elif key.endswith("_indices"):
            padded[key] = (val // old_seq_len) * seq_len + (val % old_seq_len)
        elif key == "cu_seqlens":
            continue
        else:
            padded[key] = val
    padded["cu_seqlens"] = packed_cu_seqlens(
        padded["input_ids"], padded["position_ids"], nt_config.pad_token_id
    )

    with torch.no_grad():
        base_out = nt_model(**base)
        padded_out = nt_model(**padded)

    assert torch.isfinite(padded_out["loss"])
    assert padded_out["loss"].item() == pytest.approx(base_out["loss"].item(), rel=1e-3)
    # Also verify backward succeeds on >65,535 pad tokens (FA2 varlen backward uses the same cu_seqlens grid).
    nt_model.zero_grad(set_to_none=True)
    nt_model(**padded)["loss"].backward()
    nt_model.zero_grad(set_to_none=True)


def test_validation_disables_noise_and_restores_training(nt, matched_models):
    from nanotron.astropt3_validation import evaluate_validation_shard

    _, model, nt_config, hf_config = matched_models
    model.train()
    model.set_jet_noise_frac(0.0)
    batch = micro_batch(hf_config, device="cpu")
    names = nt_config.modality_names()
    expected = sum(batch[f"{name}_indices"].numel() for name in names if nt_config.modality(name)["family"] == "image")
    metrics = []
    try:
        for _ in range(2):
            result = evaluate_validation_shard(model, [batch], names, "cuda", nt.parallel_context.dp_pg)
            assert model.training and model.model.token_position_embeddings.pp_block.training
            assert result["loss_count/val/image_family"] == expected > 0
            result.pop("val/seconds")
            metrics.append(result)
    finally:
        model.eval()  # shared fixture
    assert metrics[0] == pytest.approx(metrics[1], rel=0, abs=1e-6)


def test_conversion_roundtrip_exact(nt, matched_models):
    from astropt3 import AstroPT3Model

    hf_model, nt_model, nt_config, hf_config = matched_models
    hf_back = AstroPT3Model(hf_config)
    torch.nn.Module.cuda(hf_back)
    torch.nn.Module.to(hf_back, dtype=torch.bfloat16)
    nt.to_hf.convert_nt_to_hf(nt_model, hf_back, nt_config)
    original, back = hf_model.state_dict(), hf_back.state_dict()
    assert set(back) == set(original)
    for key, value in back.items():
        assert torch.equal(value, original[key]), f"roundtrip drift in {key}"
    assert any(key.startswith("flows.") for key in back), "no flow params converted"
    assert any("decoders." in key and ".proj." in key for key in back), "no GMM heads converted"


def test_tp2_replicated_module_gradients_with_noise(nt):
    if torch.cuda.device_count() < 2:
        pytest.skip("TP=2 check needs 2 visible GPUs")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=2",
            "--rdzv-backend=c10d",
            "--rdzv-endpoint=localhost:0",
            str(ASTRO_DIR / "scripts" / "tp2_grad_check.py"),
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "CUDA_DEVICE_MAX_CONNECTIONS": "1"},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "TP2 GRAD CHECK PASS" in result.stdout


@pytest.mark.network
def test_50step_live_run_and_checkpoint_conversion(nt, tmp_path_factory):
    """Train on live catalogs; convert; reload; reproduce a held-out batch loss."""
    workdir = tmp_path_factory.mktemp("nanotron_smoke")
    config = smoke_config(nt, workdir)
    stdout = run_train(config, workdir, "test-tiny")
    losses = losses_from(stdout)
    assert len(losses) >= 40, f"expected ~50 logged losses, got {len(losses)}"
    # Likelihood loss can cross zero, so a ratio is not a learning criterion;
    # patch losses are nats per dimension, so the drop is O(1), not O(10).
    assert losses[-1] < losses[0] - 1.0, f"nanotron smoke did not learn: {losses[0]:.4f} -> {losses[-1]:.4f}"

    checkpoint = workdir / "checkpoints" / "50"
    assert (checkpoint.parent / "latest.txt").read_text().strip() == "50"
    assert (checkpoint / "model_config.json").exists()
    # resume validates TrainingMetadata's token ledger against consumed_tokens_total
    meta = nt.serialize.load_meta(parallel_context=nt.parallel_context, root_folder=checkpoint).metas
    assert meta.data_stages[0].consumed_tokens_per_dataset_folder == {"catalog-stream": meta.consumed_tokens_total}

    # convert in a subprocess: the converter builds its own ParallelContext
    save_path = workdir / "hf"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=1",
            "--rdzv-backend=c10d",
            "--rdzv-endpoint=localhost:0",
            str(TOOLS_DIR / "convert_nanotron_to_hf.py"),
            f"--checkpoint_path={checkpoint}",
            f"--save_path={save_path}",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "CUDA_DEVICE_MAX_CONNECTIONS": "1"},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"

    # the converted checkpoint loads through the Auto classes...
    from transformers import AutoModel

    import astropt3  # noqa: F401

    hf_model = AutoModel.from_pretrained(save_path)
    torch.nn.Module.cuda(hf_model)
    torch.nn.Module.to(hf_model, dtype=torch.bfloat16)
    hf_model.eval()
    assert hf_model.config.model_type == "astropt3"

    # ...and reproduces the nanotron model's val loss on a held-out batch
    nt_config = nt.config_cls(**_load_json(checkpoint / "model_config.json"))
    nt_model = build_nt_model(nt, nt_config)
    nt.serialize.load_weights(
        model=nt_model, parallel_context=nt.parallel_context, root_folder=checkpoint
    )
    nt_model.eval()
    stream = config["data_stages"][0]["data"]["dataset"]["catalog_stream"]
    flat = micro_batch(hf_model.config, skip=7, catalog_stream=stream)  # fixed synthetic evaluation batch
    names = hf_model.config.modality_registry().names()
    with torch.no_grad():
        nt_loss = nt_model(**flat)["loss"].item()
        hf_loss = hf_model(**regroup(flat, names)).loss.item()
    assert hf_loss == pytest.approx(nt_loss, rel=REL_TOL), f"NT={nt_loss}, HF={hf_loss}"


def test_categorical_scalar_parity_and_conversion(nt, categorical_label):
    """A categorical scalar (one-hot in, cross-entropy out) matches across the twins."""
    from copy import deepcopy

    import astropt3  # noqa: F401 -- registers Auto classes
    from astropt3 import AstroPT3Model

    nt_config = tiny_nt_config(nt, jetformer_flow_hidden=32,
                               modalities=[*DEFAULT_MODALITIES, categorical_label])
    hf_config = nt.to_hf.get_hf_config(nt_config)
    torch.manual_seed(0)
    hf_model = AstroPT3Model(hf_config)
    nt_model = build_nt_model(nt, nt_config)
    nt.from_hf.convert_hf_to_nt(hf_model, nt_model, nt_config)
    torch.nn.Module.cuda(hf_model)
    torch.nn.Module.to(hf_model, dtype=torch.bfloat16)
    hf_model.eval()
    nt_model.eval()
    spec = deepcopy(TINY_CATALOG_STREAM)
    spec["anchors"][0]["scalar_columns"]["test_label"] = "test_label"
    flat = micro_batch(hf_config, catalog_stream=spec, record=lambda i: {**make_record(i), "test_label": i % 4})
    assert flat["test_label_indices"].numel() > 0
    names = hf_config.modality_registry().names()
    with torch.no_grad():
        nt_out = nt_model(**flat)
        hf_out = hf_model(**regroup(flat, names))
    assert_loss_metrics(nt_out, hf_out, nt_config, flat)
    assert nt_out["loss"].item() == pytest.approx(hf_out.loss.item(), rel=REL_TOL)
    hf_back = AstroPT3Model(hf_config)
    torch.nn.Module.cuda(hf_back)
    torch.nn.Module.to(hf_back, dtype=torch.bfloat16)
    nt.to_hf.convert_nt_to_hf(nt_model, hf_back, nt_config)
    original = hf_model.state_dict()
    for key, value in hf_back.state_dict().items():
        assert torch.equal(value, original[key]), f"roundtrip drift in {key}"
    assert original["decoders.test_label.proj.weight"].shape == (4, hf_config.hidden_size)
