"""Regression checks for the astroPT-alpha-2 geometry and cosine LR schedule (#113, #123)."""

from pathlib import Path

import pytest
import torch
import yaml

from astropt3 import AstroPT3Model

ASTRO_DIR = Path(__file__).resolve().parents[1]
NANOTRON_DIR = ASTRO_DIR / "configs/nanotron"
MODEL_DIR = ASTRO_DIR / "configs/model"


LADDER = [
    ("astropt3-15m", 256, 8, 2, 1, 2048),
    ("astropt3-85m", 512, 12, 4, 2, 4096),
    ("astropt3-190m", 768, 12, 6, 2, 6144),
    ("astropt3-450m", 1024, 16, 8, 4, 8192),
    ("astropt3-1b", 1536, 16, 12, 4, 12288),
    ("astropt3-2p7b", 2048, 24, 16, 8, 16384),
    ("astropt3-7b", 3072, 28, 24, 8, 24576),
    ("astropt3-12b", 4096, 28, 32, 8, 32768),
]


@pytest.mark.parametrize(("name", "hidden", "layers", "heads", "kv_heads", "inter"), LADDER)
def test_alpha2_geometry_invariants(name, hidden, layers, heads, kv_heads, inter):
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

    sched = raw["optimizer"]["learning_rate_scheduler"]
    assert sched["lr_decay_starting_step"] is None
    assert sched["lr_decay_steps"] is None
    assert sched["lr_decay_style"] == "cosine"
    assert sched["min_decay_lr"] == pytest.approx(0.1 * sched["learning_rate"])
    assert sched["lr_decay_tail_steps"] == 2000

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
def test_cosine_configs_use_full_horizon_decay(path):
    raw = yaml.safe_load(path.read_text())
    sched = raw["optimizer"]["learning_rate_scheduler"]
    assert sched["lr_decay_style"] == "cosine"
    assert sched["lr_decay_starting_step"] is None
    assert sched["lr_decay_steps"] is None
    assert sched["min_decay_lr"] == pytest.approx(0.1 * sched["learning_rate"])
    expected_tail = 10 if path.stem == "astropt3-test-tiny" else 2000
    assert sched["lr_decay_tail_steps"] == expected_tail
    assert sched["lr_warmup_steps"] + sched["lr_decay_tail_steps"] < raw["tokens"]["train_steps"]


def test_nanotron_cosine_curve_and_resume(monkeypatch):
    nanotron_config = pytest.importorskip("nanotron.config")
    helpers = pytest.importorskip("nanotron.helpers")
    monkeypatch.setattr(helpers, "log_rank", lambda *args, **kwargs: None)

    class _BaseOptimizerWrap:
        def __init__(self, opt):
            self._opt = opt

        def get_base_optimizer(self):
            return self._opt

    for train_steps, warmup, tail in [(10000, 2000, 2000), (19000, 2000, 2000), (30000, 2000, 2000)]:
        decay = train_steps - warmup - tail
        args = nanotron_config.LRSchedulerArgs(
            learning_rate=3e-4,
            lr_warmup_steps=warmup,
            lr_warmup_style="linear",
            lr_decay_style="cosine",
            lr_decay_starting_step=None,
            lr_decay_steps=None,
            min_decay_lr=3e-5,
            lr_decay_tail_steps=tail,
        )
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([p], lr=3e-4)
        sched = helpers.lr_scheduler_builder(_BaseOptimizerWrap(opt), args, train_steps)
        lr_fn = sched.lr_lambdas[0]
        assert lr_fn(0) == pytest.approx(0.0)
        assert lr_fn(warmup // 2) == pytest.approx(0.5)
        assert lr_fn(warmup) == pytest.approx(1.0)
        assert lr_fn(warmup + decay // 2) == pytest.approx(0.55)
        assert lr_fn(warmup + decay) == pytest.approx(0.1)
        assert lr_fn(warmup + decay + tail // 2) == pytest.approx(0.05)
        assert lr_fn(train_steps) == pytest.approx(0.0)

        # Verify state_dict resume across the warmup -> cosine and cosine -> linear-tail boundaries.
        for resume_step, advance, expected in [
            (warmup - 1, decay // 2 + 1, 3e-4 * 0.55),
            (warmup + decay - 1, tail // 2 + 1, 3e-4 * 0.05),
            (warmup + decay - 1, tail + 1, 0.0),
        ]:
            sched.last_epoch = resume_step
            state = sched.state_dict()
            opt2 = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=3e-4)
            sched2 = helpers.lr_scheduler_builder(_BaseOptimizerWrap(opt2), args, train_steps)
            sched2.load_state_dict(state)
            for _ in range(advance):
                sched2.step()
            assert opt2.param_groups[0]["lr"] == pytest.approx(expected, rel=1e-6, abs=1e-12)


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
