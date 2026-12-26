"""Regression checks for the astroPT-alpha-2 geometry and WSD schedule (#113)."""

from pathlib import Path

import pytest
import torch
import yaml

from astropt3 import AstroPT3Model

ASTRO_DIR = Path(__file__).resolve().parents[1]
NANOTRON_DIR = ASTRO_DIR / "configs/nanotron"
MODEL_DIR = ASTRO_DIR / "configs/model"


LADDER = [
    ("astropt3-15m", 256, 8, 2, 1, 2048, 6e-4),
    ("astropt3-85m", 512, 12, 4, 2, 4096, 6e-4),
    ("astropt3-190m", 768, 12, 6, 2, 6144, 6e-4),
    ("astropt3-450m", 1024, 16, 8, 4, 8192, 2e-4),
    ("astropt3-1b", 1536, 16, 12, 4, 12288, 2e-4),
    ("astropt3-2p7b", 2048, 24, 16, 8, 16384, 1e-4),
    ("astropt3-7b", 3072, 28, 24, 8, 24576, 5e-5),
    ("astropt3-12b", 4096, 28, 32, 8, 32768, 5e-5),
]


@pytest.mark.parametrize(("name", "hidden", "layers", "heads", "kv_heads", "inter", "peak_lr"), LADDER)
def test_alpha2_geometry_invariants(name, hidden, layers, heads, kv_heads, inter, peak_lr):
    raw = yaml.safe_load((NANOTRON_DIR / f"{name}.yaml").read_text())
    model = raw["model"]["model_config"]
    assert (
        model["hidden_size"],
        model["num_hidden_layers"],
        model["num_attention_heads"],
        model["num_key_value_heads"],
        model["intermediate_size"],
    ) == (hidden, layers, heads, kv_heads, inter)
    assert hidden // heads == 128
    assert inter == 8 * hidden
    assert layers % 4 == 0
    assert heads % raw["parallelism"]["tp"] == 0
    assert kv_heads % raw["parallelism"]["tp"] == 0
    assert raw["parallelism"]["tp"] <= 4

    tok = raw["tokens"]
    gbs = (
        raw["parallelism"]["dp"]
        * tok["micro_batch_size"]
        * tok["batch_accumulation_per_replica"]
        * tok["sequence_length"]
    )
    assert gbs == 2_097_152
    assert tok["train_steps"] == 100_000

    sched = raw["optimizer"]["learning_rate_scheduler"]
    assert sched["learning_rate"] == pytest.approx(peak_lr)
    assert sched["lr_warmup_steps"] == 2_000
    assert sched["lr_decay_starting_step"] == 80_000
    assert sched["lr_decay_steps"] == 20_000
    assert sched["lr_decay_style"] == "linear"
    assert sched["min_decay_lr"] == 0.0

    # Multi-node ladder runs share one checkpoint filesystem; keep <=16 LSDB workers per 4-GPU node.
    assert raw["checkpoints"]["checkpoints_path_is_shared_file_system"] is True
    tp = raw["parallelism"]["tp"]
    assert raw["data_stages"][0]["data"]["num_loading_workers"] <= (4 if tp == 1 else 8)

    model_yaml = MODEL_DIR / f"{name}.yaml"
    assert model_yaml.exists(), f"missing model YAML for {name}"
    hf = yaml.safe_load(model_yaml.read_text())
    for key in (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
        "jetformer_flow_hidden",
    ):
        assert hf[key] == model[key], f"{name}: model YAML disagrees with nanotron YAML on {key}"


def test_alpha2_ladder_monotone_width_and_depth():
    widths = [row[1] for row in LADDER]
    depths = [row[2] for row in LADDER]
    assert widths == sorted(widths) and len(set(widths)) == len(widths)
    assert depths == sorted(depths)
    assert not (MODEL_DIR / "astropt3-1p4b.yaml").exists()
    assert not (NANOTRON_DIR / "astropt3-1p4b.yaml").exists()


ALL_TRAINING_YAMLS = [
    *sorted(NANOTRON_DIR.glob("*.yaml")),
    *sorted((ASTRO_DIR / "configs/controls").glob("*.yaml")),
    ASTRO_DIR / "tests/fixtures/astropt3-test-tiny.yaml",
]


@pytest.mark.parametrize("path", ALL_TRAINING_YAMLS, ids=lambda p: p.stem)
def test_wsd_configs_set_explicit_decay_steps(path):
    raw = yaml.safe_load(path.read_text())
    sched = raw["optimizer"]["learning_rate_scheduler"]
    train_steps = raw["tokens"]["train_steps"]
    start = sched["lr_decay_starting_step"]
    assert start is not None
    # Nanotron's lr_scheduler_builder subtracts both warmup and decay_starting_step when lr_decay_steps is null.
    assert sched["lr_decay_steps"] == train_steps - start
    assert start >= sched["lr_warmup_steps"]
    assert sched["lr_decay_style"] == "linear"
    assert sched["min_decay_lr"] == 0.0


def test_nanotron_wsd_curve_and_resume(monkeypatch):
    nanotron_config = pytest.importorskip("nanotron.config")
    helpers = pytest.importorskip("nanotron.helpers")
    monkeypatch.setattr(helpers, "log_rank", lambda *args, **kwargs: None)

    class _BaseOptimizerWrap:
        def __init__(self, opt):
            self._opt = opt

        def get_base_optimizer(self):
            return self._opt

    for train_steps, warmup, start, decay in [(100_000, 2000, 80_000, 20_000), (19000, 2000, 15200, 3800)]:
        args = nanotron_config.LRSchedulerArgs(
            learning_rate=3e-4,
            lr_warmup_steps=warmup,
            lr_warmup_style="linear",
            lr_decay_style="linear",
            lr_decay_starting_step=start,
            lr_decay_steps=decay,
            min_decay_lr=0.0,
        )
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([p], lr=3e-4)
        sched = helpers.lr_scheduler_builder(_BaseOptimizerWrap(opt), args, train_steps)
        lr_fn = sched.lr_lambdas[0]
        assert lr_fn(0) == pytest.approx(0.0)
        assert lr_fn(warmup // 2) == pytest.approx(0.5)
        assert lr_fn(warmup) == pytest.approx(1.0)
        assert lr_fn(start - 1) == pytest.approx(1.0)
        assert lr_fn(start) == pytest.approx(1.0)
        assert lr_fn(start + decay // 2) == pytest.approx(0.5)
        assert lr_fn(train_steps) == pytest.approx(0.0)

        # Verify state_dict resume across the plateau -> linear-decay boundary.
        sched.last_epoch = start - 1
        state = sched.state_dict()
        opt2 = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=3e-4)
        sched2 = helpers.lr_scheduler_builder(_BaseOptimizerWrap(opt2), args, train_steps)
        sched2.load_state_dict(state)
        for _ in range(decay // 2 + 1):
            sched2.step()
        assert opt2.param_groups[0]["lr"] == pytest.approx(1.5e-4, rel=1e-6)


@pytest.fixture(scope="module")
def nt():
    from test_nanotron_gpu import make_nt

    return make_nt()


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("hidden", "layers", "heads", "kv_heads", "inter"),
    [
        (256, 4, 2, 1, 2048),
        (768, 2, 6, 2, 6144),
    ],
)
def test_alpha2_head_dim_128_hf_nanotron_parity(nt, hidden, layers, heads, kv_heads, inter):
    from dataclasses import asdict

    from test_nanotron_gpu import build_nt_model, micro_batch, regroup, tiny_nt_config

    base = asdict(tiny_nt_config(nt))
    base.update(
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        intermediate_size=inter,
        jetformer_flow_hidden=32,
        jetformer_noise_max=0.0,
        jetformer_noise_min=0.0,
    )
    nt_config = nt.config_cls(**base)
    hf_config = nt.to_hf.get_hf_config(nt_config)
    assert hf_config.hidden_size // hf_config.num_attention_heads == 128

    torch.manual_seed(113)
    hf_model = AstroPT3Model(hf_config)
    assert hf_model.model.layers[0].self_attn.head_dim == 128
    nt_model = build_nt_model(nt, nt_config)
    nt.from_hf.convert_hf_to_nt(hf_model, nt_model, nt_config)

    roundtrip = AstroPT3Model(hf_config).to(device="cuda", dtype=torch.bfloat16)
    nt.to_hf.convert_nt_to_hf(nt_model, roundtrip, nt_config)
    for key, expected in hf_model.state_dict().items():
        torch.testing.assert_close(roundtrip.state_dict()[key].cpu(), expected.to(torch.bfloat16), atol=0, rtol=0)

    hf_cuda = hf_model.to(device="cuda", dtype=torch.bfloat16).eval()
    nt_model.eval()
    batch = micro_batch(hf_config)
    with torch.no_grad():
        hf_loss = hf_cuda(**regroup(batch, hf_config.modality_registry().names())).loss
        nt_loss = nt_model(**batch)["loss"]
    assert torch.isfinite(hf_loss) and torch.isfinite(nt_loss)
    torch.testing.assert_close(nt_loss.float(), hf_loss.float(), atol=5e-2, rtol=2e-2)
