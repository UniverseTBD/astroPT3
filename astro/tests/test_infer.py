"""Offline CPU tests for astropt3.infer (AstroPTPipeline + record I/O)."""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from legacy_fixture import make_record, nested_frame
from PIL import Image

from astropt3 import AstroPT3Config, AstroPT3Model, AstroPTPipeline, inspect_checkpoint
from astropt3.configuration_astropt3 import LEGACY_SOUTH_MODALITIES
from astropt3.data.nanotron_loader import decode_legacy_south_image
from astropt3.data.packing import ObjectSequencer, PackedCollator
from astropt3.data.spectral import DESI_LAMBDA_BINS
from astropt3.eval.linear_probe import embed_objects
from astropt3.infer import _summarize_gmm_scalar, load_records, save_records_parquet
from astropt3.modalities import GMMHead


@pytest.fixture(scope="module")
def pipeline(tiny_model):
    return AstroPTPipeline(tiny_model)


@pytest.fixture(scope="module")
def saved_checkpoint(tmp_path_factory, tiny_model):
    ckpt_dir = tmp_path_factory.mktemp("ckpt")
    tiny_model.save_pretrained(ckpt_dir)
    return ckpt_dir


# ---------------------------------------------------------------------------
# 0. inspect
# ---------------------------------------------------------------------------


def test_inspect_checkpoint_from_config_pipeline_and_dir(
    tiny_config, pipeline, saved_checkpoint
):
    from_cfg = inspect_checkpoint(tiny_config)
    from_pipe = pipeline.inspect()
    from_dir = inspect_checkpoint(saved_checkpoint)

    assert from_cfg == from_pipe == from_dir
    assert from_cfg["model_type"] == "astropt3"
    assert from_cfg["spiral"] is tiny_config.spiral
    assert set(from_cfg["families"]["image"]) == {
        "legacy_north_g",
        "legacy_north_r",
        "legacy_north_z",
    }
    assert from_cfg["families"]["spectrum"] == ["spectra"]
    assert set(from_cfg["families"]["scalar"]) == {"Z", "ebv", "photometry"}
    z_info = next(m for m in from_cfg["modalities"] if m["name"] == "Z")
    assert z_info["kind"] == "continuous"
    assert z_info["quality_gates"] == {"ZWARN": 0.0}


# ---------------------------------------------------------------------------
# Record I/O (Parquet, nested-pandas, RGB bytes, NPZ, column_map)
# ---------------------------------------------------------------------------


def test_parquet_roundtrip_and_column_map(tmp_path, full_record):
    path = tmp_path / "records.parquet"
    save_records_parquet([full_record], path)
    loaded = load_records(path)
    assert len(loaded) == 1
    rec = loaded[0]
    assert rec["object_id"] == full_record["object_id"]
    assert rec["image"]["band"] == full_record["image"]["band"]
    assert np.allclose(rec["image"]["flux"], full_record["image"]["flux"])
    assert np.allclose(rec["spectrum"]["flux"], full_record["spectrum"]["flux"])
    assert np.array_equal(rec["spectrum"]["mask"], full_record["spectrum"]["mask"])

    # LSDB-style suffixed column renaming without rewriting Parquet
    suffixed = {
        "dr8_id": "gal_42",
        "image_legacy": full_record["image"],
        "spectrum_desi": full_record["spectrum"],
    }
    mapped = load_records(
        [suffixed],
        column_map={
            "object_id": "dr8_id",
            "image": "image_legacy",
            "spectrum": "spectrum_desi",
        },
    )[0]
    assert mapped["object_id"] == "gal_42"
    assert np.allclose(mapped["image"]["flux"], full_record["image"]["flux"])
    assert "image" not in suffixed  # caller dict is never mutated


@pytest.mark.parametrize("ids, duplicate", [([42, "42"], "42"), ([None, "obj_0"], "obj_0")])
def test_load_records_rejects_duplicate_normalized_ids(ids, duplicate):
    with pytest.raises(ValueError, match=f"duplicate object_id {duplicate!r}"):
        load_records([{"src_id": oid} for oid in ids], column_map={"object_id": "src_id"})


def test_load_records_handles_nested_pandas_parquet_and_rgb_bytes(tmp_path, full_record):
    # NestedFrame -> Parquet roundtrip (list-of-structs serialization)
    nf = nested_frame(
        [
            {
                "object_id": full_record["object_id"],
                "Z": full_record["Z"],
                "ZWARN": 0.0,
                "spectrum": {
                    "flux": full_record["spectrum"]["flux"],
                    "lambda": full_record["spectrum"]["lambda"],
                    "mask": full_record["spectrum"]["mask"],
                },
            }
        ],
        nested_fields=("spectrum",),
    )
    nf_path = tmp_path / "nested.parquet"
    nf.to_parquet(nf_path)
    loaded = load_records(nf_path)
    assert loaded[0]["object_id"] == full_record["object_id"]
    assert loaded[0]["spectrum"]["flux"].shape == full_record["spectrum"]["flux"].shape

    # HF-style RGB PNG bytes struct
    rgb_arr = np.full((16, 16, 3), 128, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb_arr).save(buf, format="PNG")
    rec_rgb = load_records([{"object_id": "rgb_0", "galaxy_image": {"bytes": buf.getvalue()}}])[0]
    assert rec_rgb["galaxy_image"]["band"] == ["rgb-r", "rgb-g", "rgb-b"]
    assert rec_rgb["galaxy_image"]["flux"].shape == (3, 16, 16)
    offsets = rec_rgb["galaxy_image"]["flux"] * 255.0 - 128.0
    assert offsets.min() >= 0 and offsets.max() <= 1 and offsets.std() > 0.25

    mixed = save_records_parquet([
        {"object_id": "rgb_0", "galaxy_image": {"bytes": buf.getvalue()}},
        {"object_id": "decoded", "galaxy_image": rec_rgb["galaxy_image"]},
    ], tmp_path / "mixed_rgb.parquet")
    for row in load_records(mixed):
        np.testing.assert_array_equal(row["galaxy_image"]["flux"], rec_rgb["galaxy_image"]["flux"])


def test_local_hsc_checks_flux_and_supplied_pixel_scale(tiny_config):
    mod = {"name": "hsc_g", "source": "hsc", "family": "image", "record_keys": ["cutout"],
           "band": "hsc-g", "input_size": 64, "patch_size": 8, "max_positions": 144}
    config = AstroPT3Config(**{**tiny_config.to_dict(), "modalities": [mod], "vocab_size": None})
    pipe = AstroPTPipeline(AstroPT3Model(config))
    flux = torch.ones(1, 8, 8, requires_grad=True)
    image = {"flux": flux, "band": ["hsc-g"]}
    for scale in ([1.0], [0.168, 0.168]):
        with pytest.raises(ValueError, match="pixel scale"):
            pipe.nll({"cutout": {**image, "scale": scale}})
    with pytest.raises(ValueError, match="finite"):
        pipe.nll({"cutout": {**image, "flux": torch.full_like(flux, torch.nan)}})
    calibrated, = pipe.encode({"cutout": {**image, "scale": [0.168]}}, "hsc_g", grad=True)
    decoded, = pipe.encode({"cutout": image}, "hsc_g")  # training records omit scale after validation
    torch.testing.assert_close(decoded["z"], calibrated["z"])
    calibrated["z"].sum().backward()
    assert flux.grad is not None and flux.grad.abs().sum() > 0


def test_partial_south_tensor_encodes_like_training(tiny_config):
    mod = {**LEGACY_SOUTH_MODALITIES[1], "record_keys": ["cutout"]}
    config = AstroPT3Config(**{**tiny_config.to_dict(), "modalities": [mod], "vocab_size": None})
    pipe = AstroPTPipeline(AstroPT3Model(config))
    flux = np.random.default_rng(7).normal(0, 0.01, (4, 160, 160)).astype(np.float32)
    flux[1, 80, 80:83] = [np.nan, np.inf, -np.inf]
    decoded = decode_legacy_south_image({"flux": flux, "band": [f"des-{b}" for b in "griz"]})
    expected, = pipe.encode({"object_id": "S", "cutout": decoded}, modality=mod["name"])
    red = torch.tensor(flux[1:2], requires_grad=True)
    local, = pipe.encode({"object_id": "S", "cutout": {
        "flux": red, "band": ["des-r"], "fill_mask": torch.zeros_like(red, dtype=torch.bool),
    }}, modality=mod["name"], grad=True)
    torch.testing.assert_close(local["z"], expected["z"])
    local["z"].sum().backward()
    assert red.grad is not None and torch.isfinite(red.grad).all() and red.grad.abs().sum() > 0
    assert not red[0, 80, 80:83].isfinite().any()  # caller input not mutated


def test_padded_sdss_tensor_alignment_and_grad(tiny_config):
    mod = {**next(m for m in tiny_config.modalities if m["name"] == "spectra"),
           "source": "sdss", "record_keys": ["observed"]}
    config = AstroPT3Config(**{**tiny_config.to_dict(), "modalities": [mod]})
    pipe = AstroPTPipeline(AstroPT3Model(config))
    lam = (4000 * 10 ** (np.arange(64) * 1e-4)).astype(np.float32)
    flux = torch.linspace(1, 2, 66, requires_grad=True)
    spec = {"lambda": torch.tensor([-1, *lam, 0]), "flux": flux, "mask": [False] * 66,
            "ivar": list(range(66))}
    raw = {"observed": spec}
    encoded, = pipe.encode(raw, modality="spectra", grad=True)
    torch.testing.assert_close(encoded["meta"]["lambda"], torch.from_numpy(lam))
    for pos in (None, encoded["positions"]):
        with pytest.raises(ValueError, match="SDSS.*lambda"):
            pipe.decode(encoded["z"], "spectra", positions=pos)
        decoded = pipe.decode(encoded["z"], "spectra", positions=pos, meta=encoded["meta"])
        torch.testing.assert_close(decoded, flux[1:-1])
    encoded["z"].sum().backward()
    assert flux.grad is not None and flux.grad[1:-1].abs().sum() > 0
    assert flux.grad[0] == flux.grad[-1] == 0
    local, = load_records(raw, config=config)
    np.testing.assert_array_equal(local["observed"]["ivar"], np.arange(1, 65))
    with pytest.raises(ValueError, match="aligned"):
        load_records({"observed": {**spec, "mask": [False]}}, config=config)
    # NaNs are malformed wavelengths, not padding to silently drop.
    spec["lambda"][1] = torch.nan
    with pytest.raises(NotImplementedError, match="SDSS"):
        pipe.encode(raw, modality="spectra")


def test_load_records_npz_flat_and_batched(tmp_path, full_record):
    single_path = tmp_path / "single.npz"
    np.savez(
        single_path,
        object_id=np.asarray("obj_single"),
        **{
            "image.flux": full_record["image"]["flux"],
            "image.band": np.asarray(full_record["image"]["band"]),
            "Z": np.asarray(0.42),
        },
    )
    recs = load_records(single_path)
    assert len(recs) == 1
    assert recs[0]["object_id"] == "obj_single"
    assert recs[0]["image"]["flux"].shape == full_record["image"]["flux"].shape

    batched_path = tmp_path / "batched.npz"
    np.savez(
        batched_path,
        object_id=np.asarray(["a", "b"]),
        image__flux=np.stack([full_record["image"]["flux"], full_record["image"]["flux"]]),
        image__band=np.asarray(full_record["image"]["band"]),
    )
    brecs = load_records(batched_path)
    assert [r["object_id"] for r in brecs] == ["a", "b"]
    assert brecs[1]["image"]["band"] == full_record["image"]["band"]


# ---------------------------------------------------------------------------
# 1. nll
# ---------------------------------------------------------------------------


def test_nll_matches_model_forward_and_supports_per_token(pipeline, tiny_model, tiny_config, full_record):
    targets = ["legacy_north_g", "spectra"]
    res = pipeline.nll([full_record], targets=targets, per_token=True)
    row = res["rows"][0]

    # Exact parity against direct AstroPT3Model.forward(compute_loss=True)
    seq = ObjectSequencer(tiny_config).build(
        full_record, modality_order=targets, include_scalars=False, only_modalities=targets
    )
    batch = PackedCollator(tiny_config, seq_len=len(seq))([seq])
    with torch.no_grad():
        direct = tiny_model(**batch, compute_loss=True)

    for m in targets:
        assert np.isclose(row[f"nll_{m}"], direct.modality_losses[m].item(), atol=1e-4)

    # Per-token maps sum back to exact per-modality totals
    pt = res["per_token"][full_record["object_id"]]
    assert pt["legacy_north_g"]["map_2d"].shape == (12, 12)
    assert np.isclose(pt["legacy_north_g"]["token_nll"].sum(), row["nll_sum_legacy_north_g"], atol=1e-3)
    assert pt["spectra"]["lambda_patch"].min() >= 3600.0
    assert pt["spectra"]["lambda_patch"].max() <= 9825.0
    assert np.isclose(
        row["nll_total"],
        row["nll_sum_legacy_north_g"] + row["nll_sum_spectra"],
        atol=1e-3,
    )


def test_nll_fp16_centered_narrow_gaussian_for_scalar_and_patch(tiny_config):
    pipe = AstroPTPipeline(AstroPT3Model(tiny_config).half())
    band = "legacy_north_g"
    targets = ["Z", band]
    with torch.no_grad():
        for name in targets:
            head = pipe.model.decoders[name]
            assert isinstance(head, GMMHead)
            head.proj.weight.zero_()
            bias = head.proj.weight.new_zeros(head.k, 1 + 2 * head.d)
            bias[:, 1 + head.d:] = -7  # identical components, centered at zero
            head.proj.bias = torch.nn.Parameter(bias.flatten())
        # Nonzero flow logdet, still mapping zero to zero.
        scale_bias, _ = pipe.model.flows[band].get_parameter("blocks.0.out_proj.bias").chunk(2)
        scale_bias.fill_(0.125)

    record = {"Z": 0., "ZWARN": 0, "image": {
        "flux": torch.zeros(1, 8, 8), "band": ["des-g"],
        "fill_mask": torch.zeros(1, 8, 8, dtype=torch.bool),
    }}
    row = pipe.nll(record, targets=targets, seq_len=7)["rows"][0]
    nll_at_mean = 0.5 * np.log(2 * np.pi) - 7
    expected_band = 64 * nll_at_mean - 32 * np.tanh(0.125)
    assert row["nll_Z"] == pytest.approx(nll_at_mean)
    assert row[f"nll_{band}"] == pytest.approx(expected_band)

    seq = ObjectSequencer(tiny_config).build(record, modality_order=targets, only_modalities=targets)
    batch = PackedCollator(tiny_config, seq_len=len(seq))([seq])
    batch["modality_values"] = {k: v.half() for k, v in batch["modality_values"].items()}
    with torch.no_grad():
        direct = pipe.model(**batch, compute_loss=True)
    assert direct.modality_losses["Z"].item() == pytest.approx(nll_at_mean)
    assert direct.modality_losses[band].item() == pytest.approx(expected_band)


def test_bf16_nll_preserves_float32_observations(tiny_config):
    model = AstroPT3Model(tiny_config).bfloat16().eval()
    pipe = AstroPTPipeline(model)
    band = "legacy_north_g"
    with torch.no_grad():
        for name in ("ebv", band):
            head = model.decoders[name]
            assert isinstance(head, GMMHead)
            head.proj.weight.zero_()
            bias = head.proj.weight.new_zeros(head.k, 1 + 2 * head.d)
            bias[:, 1:1 + head.d] = 1
            bias[:, 1 + head.d:] = -7
            head.proj.bias = torch.nn.Parameter(bias.flatten())
    # 1.003 and 1.0 round to the same bf16, but are over three sigmas apart.
    rec = {"ebv": 0.1003, "image": {
        "flux": torch.full((1, 8, 8), tiny_config.image_norm_divisor * np.sinh(1.003)),
        "band": ["des-g"],
    }}
    expected = 0.5 * np.log(2 * np.pi) - 7 + 0.5 * (0.003 * np.exp(7)) ** 2
    row = pipe.nll(rec, targets=["ebv", band])["rows"][0]
    assert row["nll_ebv"] == pytest.approx(expected, abs=1e-3)
    assert row[f"nll_per_dim_{band}"] == pytest.approx(expected, abs=1e-3)
    seq = pipe.sequencer.build(rec, only_modalities=["ebv", band])
    with torch.no_grad():
        direct = model(**PackedCollator(tiny_config, seq_len=len(seq))([seq]))
    assert direct.modality_losses["ebv"].item() == pytest.approx(expected, abs=1e-3)
    assert direct.modality_losses[band].item() / 64 == pytest.approx(expected, abs=1e-3)
    enc, = pipe.encode(rec, band)
    torch.testing.assert_close(pipe.decode(enc["z"], band), rec["image"]["flux"])


def test_nll_scores_all_normalized_spectrum_dimensions(tiny_config, full_record):
    # Initial flow only permutes features; zero GMM parameters give a unit Gaussian.
    model = AstroPT3Model(tiny_config)
    proj = model.decoders["spectra"].proj
    assert isinstance(proj, torch.nn.Linear)
    torch.nn.init.zeros_(proj.weight)
    pipe = AstroPTPipeline(model)
    spec = full_record["spectrum"]
    mask = spec["mask"].copy()
    mask[:64] = True
    rec = {**full_record, "spectrum": {**spec, "mask": mask}}
    tokens = pipe.sequencer.build(rec, only_modalities=["spectra"]).values["spectra"]
    assert tokens.numel() > len(mask)  # last patch includes tail padding
    expected = 0.5 * (tokens.square() + np.log(2 * np.pi)).sum(dim=1)
    result = pipe.nll([rec], targets=["spectra"], given=[], per_token=True)
    actual = result["per_token"][rec["object_id"]]["spectra"]["token_nll"]
    np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-6)


def test_nll_multi_row_packing_and_conditional_pmi_and_overrides(
    pipeline, full_record, image_only_record
):
    rec2 = make_record(5, image_only_fraction=0.0)
    # Force multiple packed rows by using small seq_len (one object per row).
    batched = pipeline.nll(
        [full_record, rec2],
        targets=["spectra"],
        given=["legacy_north_g"],
        seq_len=300,
        batch_size=2,
    )
    single_0 = pipeline.nll([full_record], targets=["spectra"], given=["legacy_north_g"])
    single_1 = pipeline.nll([rec2], targets=["spectra"], given=["legacy_north_g"])
    assert np.isclose(batched["rows"][0]["nll_total"], single_0["rows"][0]["nll_total"], atol=1e-4)
    assert np.isclose(batched["rows"][1]["nll_total"], single_1["rows"][0]["nll_total"], atol=1e-4)

    # Conditional vs unconditional NLL (PMI pattern)
    uncond = pipeline.nll([full_record], targets=["spectra"], given=[])
    assert uncond["rows"][0]["nll_total"] != single_0["rows"][0]["nll_total"]

    # Hypothesis override on image-only record (no ZWARN on record!)
    hyp_a = pipeline.nll([image_only_record], targets=["legacy_north_g"], overrides={"Z": 0.2})
    hyp_b = pipeline.nll([image_only_record], targets=["legacy_north_g"], overrides={"Z": 1.4})
    assert np.isfinite(hyp_a["rows"][0]["nll_total"])
    assert hyp_a["rows"][0]["nll_total"] != hyp_b["rows"][0]["nll_total"]


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("name,keys,physical", [
    ("Z", ["Z"], 0.4),
    ("photometry", ["flux_g", "flux_r", "flux_z"], [0.1, 0.2, 0.3]),
])
def test_nll_physical_scalar_gradients(pipeline, override, name, keys, physical):
    def score(value):
        if override:
            record, overrides = {}, {name: value}
        else:
            record = dict(zip(keys, value.reshape(-1), strict=True), ZWARN=0)
            overrides = None
        return pipeline.nll(record, targets=[name], overrides=overrides, seq_len=4, grad=True)["loss"]

    x = torch.tensor(physical, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(score, x, eps=1e-3, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("name,value,message", [
    ("Z", torch.tensor(-1.), "valid range"),
    ("photometry", torch.tensor([1., float("nan"), 2.]), "valid range"),
    ("photometry", torch.ones(2), "needs 3 values"),
    ("photometry", torch.ones(3, 1), "needs 3 values"),
])
def test_nll_rejects_invalid_tensor_overrides(pipeline, name, value, message):
    with pytest.raises(ValueError, match=message):
        pipeline.nll({}, targets=[name], overrides={name: value})


@pytest.mark.parametrize("outer_grad_enabled", [True, False])
def test_nll_grad_flows_to_image_and_spectrum_inputs(pipeline, full_record, outer_grad_enabled):
    img_flux = torch.tensor(full_record["image"]["flux"], dtype=torch.float32, requires_grad=True)
    spec_flux = torch.tensor(full_record["spectrum"]["flux"], dtype=torch.float32, requires_grad=True)
    rec = {
        **full_record,
        "image": {**full_record["image"], "flux": img_flux},
        "spectrum": {**full_record["spectrum"], "flux": spec_flux},
    }
    with torch.set_grad_enabled(outer_grad_enabled):
        res = pipeline.nll([rec], targets=["spectra"], given=["legacy_north_g"], grad=True)
        assert torch.is_grad_enabled() == outer_grad_enabled
    res["loss"].backward()

    assert img_flux.grad is not None and torch.isfinite(img_flux.grad).all()
    assert img_flux.grad[0].abs().sum().item() > 0  # des-g band used
    assert spec_flux.grad is not None and torch.isfinite(spec_flux.grad).all()
    assert spec_flux.grad.abs().sum().item() > 0


# ---------------------------------------------------------------------------
# 2. predict
# ---------------------------------------------------------------------------


def test_predict_reports_highest_weight_center_not_density_peak():
    # Narrow component at 0 has a higher peak; the broad component carries more mass.
    summary = _summarize_gmm_scalar(
        "Z", torch.tensor([0.2, 0.8]).log(), torch.tensor([[0.0], [0.5]]),
        torch.tensor([[0.01], [1.0]]).log(), n_mc=128, seed=0,
    )
    np.testing.assert_allclose(summary["component_centers_phys"], [0, np.expm1(0.5)])
    assert summary["highest_weight_component_center"] == summary["component_centers_phys"][1]
    assert summary["n_modes"] == 2 and summary["multimodal"]


def test_predict_zero_shot_scalars_marginal_independence_and_unconditional(
    pipeline, image_only_record
):
    # Z is absent on image_only_record; zero-shot predict must still work.
    assert "Z" not in image_only_record
    res_both = pipeline.predict(
        [image_only_record],
        targets=["Z", "photometry"],
        given=["legacy_north_g", "legacy_north_r"],
        n_mc=256,
        seed=7,
    )
    res_z_only = pipeline.predict(
        [image_only_record],
        targets=["Z"],
        given=["legacy_north_g", "legacy_north_r"],
        n_mc=256,
        seed=7,
    )

    oid = image_only_record["object_id"]
    z_both = res_both["predictions"][oid]["Z"]
    z_only = res_z_only["predictions"][oid]["Z"]
    assert np.isclose(z_both["median"], z_only["median"], atol=1e-5)
    assert z_both["q16"] <= z_both["median"] <= z_both["q84"]
    assert z_both["std"] >= 0.0
    assert np.isclose(sum(z_both["weights"]), 1.0, atol=1e-5)
    assert isinstance(z_both["multimodal"], bool) and z_both["n_modes"] >= 1

    phot = res_both["predictions"][oid]["photometry"]
    assert phot["dim"] == 3
    assert len(phot["median"]) == 3 and len(phot["q16"]) == 3

    # Unconditional scalar prior (given=[])
    prior = pipeline.predict([image_only_record], targets=["Z"], given=[], n_mc=128)
    assert np.isfinite(prior["predictions"][oid]["Z"]["median"])

    # Patch target without teacher_forced=True must fail clearly
    with pytest.raises(ValueError, match="teacher_forced=True"):
        pipeline.predict([image_only_record], targets=["legacy_north_g"])


def test_predict_categorical_scalar(tiny_config, categorical_label, image_only_record):
    cfg = AstroPT3Config(
        **{**tiny_config.to_dict(), "modalities": [*tiny_config.modalities, categorical_label]}
    )
    torch.manual_seed(0)
    pipe = AstroPTPipeline(AstroPT3Model(cfg).eval())
    res = pipe.predict(
        [image_only_record],
        targets=["test_label"],
        given=["legacy_north_g"],
    )
    oid = image_only_record["object_id"]
    cat = res["predictions"][oid]["test_label"]
    assert cat["kind"] == "categorical"
    assert 0 <= cat["pred_class"] < 4
    assert np.isclose(sum(cat["probs"]), 1.0, atol=1e-5)
    assert cat["entropy"] >= 0.0


def test_predict_teacher_forced_reconstruction_and_grad_attribution(pipeline, full_record):
    rec_res = pipeline.predict(
        [full_record],
        targets=["legacy_north_g", "spectra"],
        given=[],
        teacher_forced=True,
    )
    oid = full_record["object_id"]
    img_rec = rec_res["reconstructed"][oid]["legacy_north_g"]
    spec_rec = rec_res["reconstructed"][oid]["spectra"]
    assert img_rec["predicted"].shape == (1, 96, 96)
    assert img_rec["observed"].shape == (1, 96, 96)
    assert np.allclose(img_rec["residual"], img_rec["observed"] - img_rec["predicted"])
    assert spec_rec["predicted"].shape == (DESI_LAMBDA_BINS,)
    assert np.allclose(spec_rec["residual"], spec_rec["observed"] - spec_rec["predicted"])

    # Gradient attribution from zero-shot scalar prediction back to image pixels
    flux_t = torch.tensor(full_record["image"]["flux"], dtype=torch.float32, requires_grad=True)
    rec = {**full_record, "image": {**full_record["image"], "flux": flux_t}}
    attr = pipeline.predict([rec], targets=["Z"], given=["legacy_north_g"], grad=True)
    attr["tensors"][oid]["Z"]["mean_norm"].sum().backward()
    assert flux_t.grad is not None and flux_t.grad[0].abs().sum().item() > 0

    # Gradient attribution through teacher-forced physical reconstructions
    tf_img = torch.tensor(full_record["image"]["flux"], dtype=torch.float32, requires_grad=True)
    tf_spec = torch.tensor(full_record["spectrum"]["flux"], dtype=torch.float32, requires_grad=True)
    tf_rec = {
        **full_record,
        "image": {**full_record["image"], "flux": tf_img},
        "spectrum": {**full_record["spectrum"], "flux": tf_spec},
    }
    tf_attr = pipeline.predict(
        [tf_rec], targets=["legacy_north_g", "spectra"], given=[], teacher_forced=True, grad=True
    )
    loss = (
        tf_attr["tensors"][oid]["legacy_north_g"]["residual"].square().mean()
        + tf_attr["tensors"][oid]["spectra"]["residual"].square().mean()
    )
    loss.backward()
    assert tf_img.grad is not None and torch.isfinite(tf_img.grad).all() and tf_img.grad[0].abs().sum() > 0
    assert tf_spec.grad is not None and torch.isfinite(tf_spec.grad).all() and tf_spec.grad.abs().sum() > 0


@pytest.mark.gpu
def test_cuda_desi_teacher_forced_and_decode(saved_checkpoint, spectrum_only_record):
    pipe = AstroPTPipeline.from_pretrained(saved_checkpoint, device="cuda", dtype=torch.float32)
    rec = spectrum_only_record
    result = pipe.predict([rec], targets=["spectra"], given=[], teacher_forced=True, seq_len=128)
    reconstruction = result["reconstructed"][rec["object_id"]]["spectra"]
    np.testing.assert_allclose(reconstruction["observed"], rec["spectrum"]["flux"], atol=1e-3)

    encoded, = pipe.encode([rec], modality="spectra")
    decoded = pipe.decode(encoded["z"], modality="spectra", meta=encoded["meta"])
    assert decoded.is_cuda
    np.testing.assert_allclose(decoded.cpu(), rec["spectrum"]["flux"], atol=1e-3)


@pytest.mark.gpu
def test_cuda_physical_input_gradients_with_filled_pixels_and_spectra(saved_checkpoint, full_record):
    pipe = AstroPTPipeline.from_pretrained(saved_checkpoint, device="cuda", dtype=torch.float32)
    img_flux = torch.tensor(full_record["image"]["flux"], dtype=torch.float32, device="cuda")
    img_flux[0, 50, 50] = 0.0  # trigger image noise_fill
    img_flux.requires_grad_(True)
    spec_flux = torch.tensor(full_record["spectrum"]["flux"], dtype=torch.float32, device="cuda", requires_grad=True)
    rec = {
        **full_record,
        "image": {**full_record["image"], "flux": img_flux},
        "spectrum": {**full_record["spectrum"], "flux": spec_flux},
    }
    res = pipe.nll([rec], targets=["spectra"], given=["legacy_north_g"], grad=True, seq_len=300)
    res["loss"].backward()
    assert img_flux.grad is not None and img_flux.grad.is_cuda and torch.isfinite(img_flux.grad).all()
    assert img_flux.grad[0].abs().sum().item() > 0
    assert spec_flux.grad is not None and spec_flux.grad.is_cuda and torch.isfinite(spec_flux.grad).all()
    assert spec_flux.grad.abs().sum().item() > 0


# ---------------------------------------------------------------------------
# 3. generate
# ---------------------------------------------------------------------------


def test_generate_absent_spectrum_counterfactual_and_joint_scalars(
    pipeline, image_only_record, full_record
):
    # 1. Image-only -> DESI spectrum (no spectrum key in input record!)
    gen_spec = pipeline.generate(
        [image_only_record],
        targets=["spectra"],
        given=["legacy_north_g"],
        n=2,
        temperature=0.8,
        seed=11,
    )
    oid = image_only_record["object_id"]
    sp = gen_spec["samples"][oid]["spectra"]
    assert sp["values"].shape == (2, DESI_LAMBDA_BINS)
    assert sp["lambda"].shape == (DESI_LAMBDA_BINS,)
    assert "truth" not in sp
    assert np.isfinite(sp["values"]).all()

    # Observed target values are returned for comparison, never used as conditioning.
    with_truth = pipeline.generate(
        [{**image_only_record, "spectrum": full_record["spectrum"]}],
        targets=["spectra"],
        given=["legacy_north_g"],
        n=2,
        temperature=0.8,
        seed=11,
    )
    observed = with_truth["samples"][oid]["spectra"]
    assert observed["truth"].shape == (DESI_LAMBDA_BINS,)
    np.testing.assert_array_equal(sp["values"], observed["values"])

    # 2. Pure counterfactual from scalar override (no image/spectrum input at all!)
    cf = pipeline.generate(
        [{"object_id": "cf_0"}],
        targets=["legacy_north_g"],
        overrides={"Z": 0.75},
        n=2,
        seed=3,
    )
    assert cf["samples"]["cf_0"]["legacy_north_g"]["values"].shape == (2, 1, 96, 96)
    assert cf["given"] == ["Z"]

    # 3. Joint scalar sampling
    joint = pipeline.generate(
        [image_only_record],
        targets=["Z", "photometry"],
        given=["legacy_north_g"],
        n=3,
        seed=5,
    )
    assert len(joint["scalar_rows"]) == 3
    assert joint["samples"][oid]["Z"]["values"].shape == (3,)
    assert joint["samples"][oid]["photometry"]["values"].shape == (3, 3)


def test_generate_categorical_scalar(tiny_config, categorical_label, image_only_record):
    cfg = AstroPT3Config(
        **{**tiny_config.to_dict(), "modalities": [*tiny_config.modalities, categorical_label]}
    )
    torch.manual_seed(0)
    pipe = AstroPTPipeline(AstroPT3Model(cfg).eval())
    res = pipe.generate(
        [image_only_record], targets=["test_label"], given=["legacy_north_g"], n=4, seed=2
    )
    vals = res["samples"][image_only_record["object_id"]]["test_label"]["values"]
    assert vals.shape == (4,)
    assert vals.dtype == np.int64
    assert ((vals >= 0) & (vals < 4)).all()


# ---------------------------------------------------------------------------
# 4. embed
# ---------------------------------------------------------------------------


def test_embed_matches_linear_probe_and_supports_query_modality(
    pipeline, tiny_model, tiny_config, full_record, image_only_record
):
    # Parity with eval.linear_probe.embed_objects on scalar-free sequences
    res = pipeline.embed(
        [full_record, image_only_record],
        given=["legacy_north_g"],
        modality="legacy_north_g",
        layer="middle",
        pool="mean",
    )
    seqs = [
        ObjectSequencer(tiny_config).build(
            r, modality_order=["legacy_north_g"], include_scalars=False, only_modalities=["legacy_north_g"]
        )
        for r in (full_record, image_only_record)
    ]
    ref = embed_objects(tiny_model, tiny_config, seqs, pool_modality="legacy_north_g")
    assert res["embeddings"].shape == (2, tiny_config.hidden_size)
    assert np.allclose(res["embeddings"], ref, atol=1e-4)

    # Scalar-free default: removing Z from full_record must NOT change default embedding
    no_scalars = {k: v for k, v in full_record.items() if k not in ("Z", "ebv", "flux_g", "flux_r", "flux_z")}
    e_full = pipeline.embed([full_record], modality="legacy_north_g")["embeddings"]
    e_clean = pipeline.embed([no_scalars], modality="legacy_north_g")["embeddings"]
    assert np.allclose(e_full, e_clean, atol=1e-5)

    # Cross-modal query_modality on image-only record
    q = pipeline.embed(
        [image_only_record],
        given=["legacy_north_g"],
        query_modality="spectra",
        layer="last",
    )
    assert q["embeddings"].shape == (1, tiny_config.hidden_size)
    assert q["layer_index"] == tiny_config.num_hidden_layers

    # Token-level unpooled output
    toks = pipeline.embed([image_only_record], given=["legacy_north_g"], pool=None)
    assert isinstance(toks["embeddings"], list)
    assert toks["embeddings"][0].shape == (144, tiny_config.hidden_size)


# ---------------------------------------------------------------------------
# 5. encode / decode (JetFormerFlow bijection)
# ---------------------------------------------------------------------------


def test_encode_decode_roundtrip_and_latent_interpolation(pipeline, full_record):
    rec_b = make_record(7, image_only_fraction=0.0)
    enc = pipeline.encode([full_record, rec_b], modality="legacy_north_g")
    assert enc[0]["z"].shape == (144, 64)
    assert enc[0]["logdet"].shape == (144,)

    # Exact round-trip against cropped physical flux (tolerance accounts for noise-fill on exact zeros)
    dec = pipeline.decode(
        enc[0]["z"], modality="legacy_north_g", positions=enc[0]["positions"], meta=enc[0]["meta"]
    )
    expected_crop = full_record["image"]["flux"][0:1, 28:124, 28:124]
    assert dec.shape == (1, 96, 96)
    assert np.allclose(dec.cpu().numpy(), expected_crop, atol=1e-4)

    # Latent interpolation between two galaxies decodes cleanly
    z_mid = 0.5 * (enc[0]["z"] + enc[1]["z"])
    mid = pipeline.decode(z_mid, modality="legacy_north_g", positions=enc[0]["positions"], meta=enc[0]["meta"])
    assert mid.shape == (1, 96, 96) and torch.isfinite(mid).all()

    # Spectrum round-trip
    enc_s = pipeline.encode([full_record], modality="spectra")
    dec_s = pipeline.decode(
        enc_s[0]["z"], modality="spectra", positions=enc_s[0]["positions"], meta=enc_s[0]["meta"]
    )
    assert dec_s.shape == (DESI_LAMBDA_BINS,)
    assert np.allclose(dec_s.cpu().numpy(), full_record["spectrum"]["flux"], atol=1e-3)

    # Scalars bypass flow -> raise clear ValueError
    with pytest.raises(ValueError, match="no JetFormerFlow"):
        pipeline.encode([full_record], modality="Z")
