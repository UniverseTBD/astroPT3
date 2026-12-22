"""Tests for unified 4D physical-coordinate tokenization and shared 2D/1D flows (#119)."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from legacy_fixture import make_record

from astropt3 import AstroPT3Config, AstroPT3Model
from astropt3.config_io import load_model_config
from astropt3.data.echo import echo_draw
from astropt3.data.nanotron_loader import flatten_packed_batch
from astropt3.data.packing import (
    ObjectSequencer,
    PackedCollator,
    image_patch_boxes,
    spectrum_patch_boxes,
)
from astropt3.flows import flow_object_ids
from astropt3.generation import generate, reconstruct, sample_gmm
from astropt3.modalities import (
    BOX_DIM,
    build_modality_inputs,
    compute_modality_losses,
    embed_modalities,
    gmm_nll,
    left_shift_mask,
    make_4d_boxes,
    modality_plan,
    unpack_gmm_params,
)
from astropt3.tokenization import (
    antispiralise,
    patchify_spectrum,
    special_token_map,
)

ASTRO_DIR = Path(__file__).resolve().parents[1]
TINY_MODEL = ASTRO_DIR / "configs/model/test-tiny.yaml"
NANOTRON_DIR = ASTRO_DIR / "configs/nanotron"
_DEFAULT_4D_NAMES = {
    "legacy_north_g", "legacy_north_r", "legacy_north_z",
    "legacy_south_g", "legacy_south_r",
    "hsc_g", "hsc_y", "spectra", "sdss_spectra", "galaxies", "Z",
}


def _recipe_modalities(names: set[str], recipe: str = "astropt3-15m.yaml") -> list[dict]:
    mods = yaml.safe_load((NANOTRON_DIR / recipe).read_text())["model"]["model_config"]["modalities"]
    return [dict(m) for m in mods if m["name"] in names]


def _make_multiband_record(seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    sdss_lam = (10.0 ** (3.58 + 1e-4 * np.arange(3800))).astype(np.float32)
    return {
        **make_record(seed, image_only_fraction=0.0),
        "legacy_south_image": {
            "band": ["des-g", "des-r", "des-i", "des-z"],
            "flux": (0.02 + 0.05 * rng.random((4, 160, 160))).astype(np.float32),
        },
        "hsc_image": {
            "band": ["hsc-g", "hsc-r", "hsc-i", "hsc-z", "hsc-y"],
            "flux": (0.02 + 0.05 * rng.random((5, 96, 96))).astype(np.float32),
        },
        "spectrum_sdss": {
            "flux": (2.0 + 0.5 * np.sin(np.linspace(0, 20, 3800))).astype(np.float32),
            "lambda": sdss_lam,
            "mask": np.zeros(len(sdss_lam), dtype=bool),
        },
        "galaxy_image": {
            "band": ["rgb-r", "rgb-g", "rgb-b"],
            "flux": (0.1 + 0.5 * rng.random((3, 96, 96))).astype(np.float32),
        },
    }


def _tiny_4d_config(names: set[str] | None = None, *, modalities=None, **overrides) -> AstroPT3Config:
    base, _ = load_model_config(TINY_MODEL)
    d = base.to_dict()
    d.update(
        modalities=_recipe_modalities(names or _DEFAULT_4D_NAMES) if modalities is None else modalities,
        vocab_size=None,
        jetformer_flow_steps=2,
        jetformer_flow_hidden=16,
        jetformer_flow_depth=1,
        jetformer_flow_heads=2,
        jetformer_noise_max=0.0,
        jetformer_noise_min=0.0,
    )
    d.update(overrides)
    return AstroPT3Config(**d)


def _activate_flows(model: AstroPT3Model) -> AstroPT3Model:
    with torch.no_grad():
        for flow in model.flows.values():
            for block in flow.blocks:
                block.out_proj.weight.normal_(std=0.05)
                block.out_proj.bias.normal_(std=0.02)
    return model


def test_4d_box_coordinates_and_spiral_alignment():
    raster = image_patch_boxes(96, 96, 8, "legacy_north", "des-r", spiral=False)
    spiral = image_patch_boxes(96, 96, 8, "legacy_north", "des-r", spiral=True)
    assert raster.shape == (144, BOX_DIM) and torch.isfinite(raster).all()
    torch.testing.assert_close(antispiralise(spiral), raster, atol=0, rtol=0)
    assert not torch.equal(spiral, raster)
    assert spiral[0, :2].norm() < spiral[-1, :2].norm()

    south_r = image_patch_boxes(96, 96, 8, "legacy_south", "des-r", spiral=True)
    hsc_r = image_patch_boxes(96, 96, 8, "hsc", "hsc-r", spiral=True)
    jwst_150 = image_patch_boxes(96, 96, 8, "jwst", "jwst-f150w", spiral=True)
    assert not torch.allclose(spiral[:, 6:], south_r[:, 6:])
    assert spiral[0, 2] > hsc_r[0, 2] > jwst_150[0, 2]

    desi_lam = 3600.0 + 0.8 * torch.arange(7781, dtype=torch.float32)
    _, desi_mean = patchify_spectrum(torch.zeros_like(desi_lam), desi_lam, 64)
    desi_boxes = spectrum_patch_boxes(desi_lam, desi_mean, 64, "desi")
    assert desi_boxes.shape == (122, BOX_DIM) and (desi_boxes[:, :2] == 0).all()
    torch.testing.assert_close(
        desi_boxes[:, 5].exp() * desi_mean, torch.full_like(desi_mean, 51.2), rtol=1e-4, atol=1e-3
    )

    sdss_lam = 10.0 ** (3.58 + 1e-4 * torch.arange(3800, dtype=torch.float32))
    _, sdss_mean = patchify_spectrum(torch.zeros_like(sdss_lam), sdss_lam, 64)
    sdss_boxes = spectrum_patch_boxes(sdss_lam, sdss_mean, 64, "sdss")
    assert sdss_boxes[0, 2] > desi_boxes[0, 2] and sdss_boxes[:, 5].std() < 1e-3

    aniso = image_patch_boxes(96, 96, 8, "legacy_north", "des-r", scale_factor=(2.0, 1.0), spiral=False)
    torch.testing.assert_close(aniso[:, 2].exp() / aniso[:, 3].exp(), torch.full((144,), 2.0))

    with pytest.raises(ValueError, match="strictly positive"):
        make_4d_boxes(0.0, 0.0, -1.0, 1.0, 5000.0, 1000.0, 1.0, 0.2)


def test_shared_module_structure_and_validation():
    for size in ("15m", "190m"):
        raw = yaml.safe_load((NANOTRON_DIR / f"astropt3-{size}.yaml").read_text())["model"]["model_config"]
        raw["_attn_implementation"] = "sdpa"
        with torch.device("meta"):
            model = AstroPT3Model(AstroPT3Config(**raw))
        assert set(model.flows) == {"photon_2d", "photon_1d", "galaxies"}
        assert {"photon_2d", "photon_1d"} <= set(model.encoders) <= set(model.decoders)
        assert set(model.pos_embeds) == {"galaxies"}
        assert model.box_embedder is not None and list(model.box_embedder.buffers()) == []

    _, _, flows_eager, _ = build_modality_inputs(_tiny_4d_config(), checkpoint_couplings=False)
    assert all(not flow.checkpoint_couplings for flow in flows_eager.values())

    with pytest.raises(ValueError, match="vocab_size"):
        AstroPT3Config(vocab_size=200)
    spectra = _recipe_modalities({"spectra", "sdss_spectra"})
    spectra[0].update(input_size=32, patch_size=32)
    with pytest.raises(ValueError, match="share"):
        AstroPT3Config(modalities=spectra)
    bad_tok = _recipe_modalities({"legacy_north_g"})
    bad_tok[0]["token_ids"] = [160, 161, 162]
    with pytest.raises(ValueError, match="token_ids"):
        AstroPT3Config(modalities=bad_tok)


def test_option_b_token_ids_and_zero_band_id_leak():
    cfg = _tiny_4d_config()
    assert cfg.vocab_size == 226
    tokens = special_token_map(cfg.modalities)
    assert tokens["<|begin_photon_2d|>"] == 220 and tokens["<|begin_photon_1d|>"] == 223

    obj = ObjectSequencer(cfg).build(_make_multiband_record(7))
    for name in ("legacy_north_g", "legacy_north_r", "legacy_north_z", "legacy_south_g", "legacy_south_r", "hsc_g", "hsc_y"):
        (idx,) = obj.masks[name].nonzero(as_tuple=True)
        assert (obj.input_ids[idx[0] - 1].item(), obj.input_ids[idx[-1] + 1].item()) == (220, 222)
        assert (obj.input_ids[idx] == 221).all()
        assert obj.positions[name].shape == (144, BOX_DIM) and obj.positions[name].dtype == torch.float32
    for name in ("spectra", "sdss_spectra"):
        (idx,) = obj.masks[name].nonzero(as_tuple=True)
        assert (obj.input_ids[idx[0] - 1].item(), obj.input_ids[idx[-1] + 1].item()) == (223, 225)
        assert (obj.input_ids[idx] == 224).all()
        assert obj.positions[name].shape[-1] == BOX_DIM and obj.positions[name].dtype == torch.float32
    assert obj.positions["galaxies"].dtype == torch.long
    assert obj.input_ids[obj.masks["galaxies"].nonzero(as_tuple=True)[0][0] - 1].item() == 23
    assert obj.input_ids[obj.masks["Z"].nonzero(as_tuple=True)[0][0] - 1].item() == 8


def test_batched_photon_flow_independence_grads_and_trunk_query():
    torch.manual_seed(11)
    cfg = _tiny_4d_config(jetformer_noise_max=0.1, jetformer_noise_min=0.0)
    model = _activate_flows(AstroPT3Model(cfg)).eval()
    seq = ObjectSequencer(cfg)
    obj = seq.build(_make_multiband_record(1))
    batch = PackedCollator(cfg, seq_len=len(obj))([obj])

    with torch.no_grad():
        out = model(**batch)
        for name in ("legacy_north_g", "hsc_y", "spectra", "sdss_spectra"):
            mask = batch["modality_masks"][name]
            key = model.module_key(name)
            z, ld = model.flow_span(
                key, batch["modality_values"][name], batch["modality_positions"][name],
                flow_object_ids(batch["position_ids"], mask),
            )
            logits_pi, mu, log_sigma = model.decoders[key](out.last_hidden_state[left_shift_mask(mask)])
            expected = (gmm_nll(z, logits_pi, mu, log_sigma) - ld).mean()
            torch.testing.assert_close(out.modality_losses[name], expected, atol=1e-5, rtol=1e-5)

    # Full backward populates gradients on every parameter (including box_embedder and shared flows).
    model.train()
    model.set_jet_noise_frac(0.5)
    loss = model(**batch).loss
    assert torch.isfinite(loss)
    loss.backward()
    assert not [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]

    # Nonlinear trunk target-box interaction: diff across target bands must depend on context spectrum.
    model.eval()
    rec1, rec2 = _make_multiband_record(10), _make_multiband_record(20)
    rec2["spectrum"] = {**rec2["spectrum"], "flux": rec2["spectrum"]["flux"] * 50.0}

    def first_patch_mu(rec, band_name):
        seq_obj = seq.build(
            rec, modality_order=["spectra", band_name], only_modalities=["spectra", band_name], include_scalars=False
        )
        with torch.no_grad():
            return model(**PackedCollator(cfg, seq_len=len(seq_obj))([seq_obj])).predictions[band_name][0]

    diff1 = first_patch_mu(rec1, "hsc_y") - first_patch_mu(rec1, "legacy_north_g")
    diff2 = first_patch_mu(rec2, "hsc_y") - first_patch_mu(rec2, "legacy_north_g")
    assert not torch.allclose(diff1, diff2, atol=1e-5, rtol=0.0)


def test_prefix_next_query_box_matches_full_sequence():
    torch.manual_seed(17)
    cfg = _tiny_4d_config({"legacy_north_g", "spectra"})
    model = _activate_flows(AstroPT3Model(cfg)).eval()
    obj = ObjectSequencer(cfg).build(
        _make_multiband_record(5), modality_order=["legacy_north_g", "spectra"], include_scalars=False
    )
    with torch.no_grad():
        latents = {
            name: model.flow_span(
                model.module_key(name), obj.values[name], obj.positions[name],
                torch.zeros(len(obj.values[name]), dtype=torch.long),
            )[0]
            for name in ("legacy_north_g", "spectra")
        }
        full_h = model(
            input_ids=obj.input_ids.unsqueeze(0),
            position_ids=torch.arange(len(obj)).unsqueeze(0),
            modality_masks={k: v.unsqueeze(0) for k, v in obj.masks.items()},
            modality_values=latents,
            modality_positions=obj.positions,
            compute_loss=False,
            values_are_latents=True,
        ).last_hidden_state

        img_idx = obj.masks["legacy_north_g"].nonzero(as_tuple=True)[0]
        spec_idx = obj.masks["spectra"].nonzero(as_tuple=True)[0]
        for target_name, t, slot_i in [
            ("legacy_north_g", int(img_idx[0]), 0),
            ("legacy_north_g", int(img_idx[1]), 1),
            ("legacy_north_g", int(img_idx[5]), 5),
            ("spectra", int(spec_idx[0]), 0),
            ("spectra", int(spec_idx[3]), 3),
        ]:
            kw = {
                "input_ids": obj.input_ids[:t].unsqueeze(0),
                "position_ids": torch.arange(t).unsqueeze(0),
                "modality_masks": {},
                "modality_values": {},
                "modality_positions": {},
                "next_query_box": obj.positions[target_name][slot_i].unsqueeze(0),
            }
            for m, mask in obj.masks.items():
                if cnt := int(mask[:t].sum().item()):
                    kw["modality_masks"][m] = mask[:t].unsqueeze(0)
                    kw["modality_values"][m] = latents[m][:cnt]
                    kw["modality_positions"][m] = obj.positions[m][:cnt]
            pref_h = model(**kw, compute_loss=False, values_are_latents=True).last_hidden_state[:, -1]
            torch.testing.assert_close(pref_h, full_h[:, t - 1], atol=1e-5, rtol=1e-5)


def test_multiband_and_zeroshot_heldout_band_generate_reconstruct_and_loss():
    torch.manual_seed(23)
    train_names = {"legacy_north_g", "legacy_north_r", "legacy_north_z", "spectra", "galaxies", "Z"}
    cfg = _tiny_4d_config(train_names)
    model = _activate_flows(AstroPT3Model(cfg)).eval()
    record = _make_multiband_record(9)

    multi = ObjectSequencer(cfg).build(
        record,
        modality_order=["spectra", "legacy_north_g", "legacy_north_r"],
        only_modalities=["spectra", "legacy_north_g", "legacy_north_r"],
        include_scalars=False,
    )
    gen_multi = generate(model, multi, {"legacy_north_g", "legacy_north_r"}, n=1, argmax=True)
    assert gen_multi["legacy_north_g"].shape == gen_multi["legacy_north_r"].shape == (1, 144, 64)
    assert not torch.allclose(gen_multi["legacy_north_g"], gen_multi["legacy_north_r"])

    # Zero-shot held-out bands not present in model.config.modalities.
    superset_seq = ObjectSequencer(_tiny_4d_config(train_names | {"hsc_y", "legacy_south_i"}))
    tmpl_y = superset_seq.build(
        record, modality_order=["spectra", "hsc_y"], only_modalities=["spectra", "hsc_y"], include_scalars=False
    )
    tmpl_i = superset_seq.build(
        record, modality_order=["spectra", "legacy_south_i"], only_modalities=["spectra", "legacy_south_i"], include_scalars=False
    )
    gen_y = generate(model, tmpl_y, {"hsc_y"}, n=1, argmax=True)["hsc_y"]
    gen_i = generate(model, tmpl_i, {"legacy_south_i"}, n=1, argmax=True)["legacy_south_i"]
    assert gen_y.shape == gen_i.shape == (1, 144, 64) and torch.isfinite(gen_y).all() and torch.isfinite(gen_i).all()
    assert not torch.allclose(gen_y, gen_i)

    rec_y = reconstruct(model, tmpl_y)
    assert rec_y["hsc_y"].shape == (144, 64) and torch.isfinite(rec_y["hsc_y"]).all()

    batch_y = PackedCollator(model.config, seq_len=len(tmpl_y))([tmpl_y])
    with torch.no_grad():
        out_y = model(**batch_y, compute_loss=True)
        mask_y = batch_y["modality_masks"]["hsc_y"]
        z_y, ld_y = model.flow_span(
            "photon_2d", batch_y["modality_values"]["hsc_y"], batch_y["modality_positions"]["hsc_y"],
            flow_object_ids(batch_y["position_ids"], mask_y),
        )
        logits_pi, mu, log_sigma = model.decoders["photon_2d"](out_y.last_hidden_state[left_shift_mask(mask_y)])
        torch.testing.assert_close(
            out_y.modality_losses["hsc_y"], (gmm_nll(z_y, logits_pi, mu, log_sigma) - ld_y).mean(), atol=1e-5, rtol=1e-5
        )
        z_spec, _ = model.flow_span(
            "photon_1d", batch_y["modality_values"]["spectra"], batch_y["modality_positions"]["spectra"],
            flow_object_ids(batch_y["position_ids"], batch_y["modality_masks"]["spectra"]),
        )
        h_raw = model(**batch_y, compute_loss=False).last_hidden_state
        h_lat = model(
            **{**batch_y, "modality_values": {"spectra": z_spec, "hsc_y": z_y}},
            compute_loss=False, values_are_latents=True,
        ).last_hidden_state
        torch.testing.assert_close(h_raw, h_lat, atol=1e-5, rtol=1e-5)


def test_eval_preserves_float32_4d_boxes_and_flow_values_under_bfloat16():
    from astropt3.eval.val_loss import evaluate

    cfg = _tiny_4d_config({"legacy_north_g", "spectra", "galaxies"})
    model = AstroPT3Model(cfg).to(dtype=torch.bfloat16).eval()
    obj = ObjectSequencer(cfg).build(_make_multiband_record(6))
    batch = PackedCollator(cfg, seq_len=len(obj))([obj])

    # Zero-initialized identity flows must preserve fp32 patch precision (1.003 rounds to 1.0 in bf16).
    sentinel = {
        name: torch.full_like(val, 1.003) if name in ("legacy_north_g", "spectra", "galaxies") else val
        for name, val in batch["modality_values"].items()
    }
    with torch.no_grad():
        embeds, targets, logdets = embed_modalities(
            model,
            model.model.embed_tokens(batch["input_ids"]),
            batch["input_ids"],
            batch["position_ids"],
            sentinel,
            batch["modality_masks"],
            batch["modality_positions"],
        )
    assert embeds.dtype == torch.bfloat16
    for name in ("legacy_north_g", "spectra", "galaxies"):
        assert targets[name].dtype == torch.float32
        assert torch.equal(targets[name], sentinel[name])
        assert logdets[name].dtype == torch.float32

    _activate_flows(model)
    seen_dtypes = {}
    orig_forward = model.forward

    def spy_forward(*args, **kwargs):
        seen_dtypes["pos"] = {k: v.dtype for k, v in kwargs["modality_positions"].items()}
        seen_dtypes["val"] = {k: v.dtype for k, v in kwargs["modality_values"].items()}
        return orig_forward(*args, **kwargs)

    model.forward = spy_forward  # type: ignore[method-assign]
    assert np.isfinite(evaluate(model, batches=[batch])["loss"])
    assert seen_dtypes["pos"] == {
        "legacy_north_g": torch.float32,
        "spectra": torch.float32,
        "galaxies": torch.long,
    }
    assert all(dt == torch.float32 for dt in seen_dtypes["val"].values())


def test_bfloat16_gmm_loss_matches_nanotron_fp32():
    torch.manual_seed(0)
    cfg = _tiny_4d_config({"legacy_north_g"})
    plan = modality_plan(cfg.modalities)
    k, d = cfg.jetformer_gmm_k, plan.input_sizes["legacy_north_g"]
    raw = torch.randn(16, k * (1 + 2 * d), dtype=torch.bfloat16)
    targets = {"legacy_north_g": torch.randn(16, d, dtype=torch.float32)}
    logdets = {"legacy_north_g": torch.full((16,), 180.0, dtype=torch.float32)}
    hf = compute_modality_losses(plan, {"legacy_north_g": unpack_gmm_params(raw, k, d)}, targets, logdets)
    nt = compute_modality_losses(plan, {"legacy_north_g": raw}, targets, logdets, gmm_k=k)
    assert hf["modality_losses"]["legacy_north_g"].dtype == torch.float32
    assert torch.equal(hf["loss"], nt["loss"])
    assert torch.equal(hf["modality_losses"]["legacy_north_g"], nt["modality_losses"]["legacy_north_g"])

    logits_pi, mu, log_sigma = unpack_gmm_params(raw, k, d)
    log_sigma = torch.full_like(log_sigma, -5.0)
    z_from_bf16 = sample_gmm(logits_pi, mu, log_sigma, generator=torch.Generator().manual_seed(7))
    z_from_fp32 = sample_gmm(
        logits_pi.float(), mu.float(), log_sigma.float(), generator=torch.Generator().manual_seed(7)
    )
    assert z_from_bf16.dtype == torch.float32
    assert torch.equal(z_from_bf16, z_from_fp32)


def test_bfloat16_flow_span_roundtrip_preserves_fp32_latents():
    torch.manual_seed(0)
    cfg = _tiny_4d_config({"legacy_north_g", "galaxies"}, jetformer_flow_steps=8)
    model = _activate_flows(AstroPT3Model(cfg)).to(dtype=torch.bfloat16).eval()
    obj = ObjectSequencer(cfg).build(_make_multiband_record(1))
    with torch.no_grad():
        for name in ("legacy_north_g", "galaxies"):
            key = model.module_key(name)
            x, pos = obj.values[name], obj.positions[name]
            oids = torch.zeros(len(x), dtype=torch.long)
            z, ld = model.flow_span(key, x, pos, oids, reverse=False)
            rec, inv_ld = model.flow_span(key, z, pos, oids, reverse=True)
            flow_pos = model.box_embedder.encode_flow(pos) if key == "photon_2d" else pos
            direct_rec, direct_ld = model.flows[key](z, flow_pos, oids, reverse=True)
            trunc_rec, _ = model.flow_span(key, z.bfloat16(), pos, oids, reverse=True)
            assert z.dtype == rec.dtype == torch.float32
            assert torch.equal(rec, direct_rec)
            assert torch.equal(inv_ld, direct_ld)
            target = x.float()
            mean_err = (rec - target).abs().mean().item()
            trunc_mean_err = (trunc_rec - target).abs().mean().item()
            assert mean_err < 1e-5 and mean_err < trunc_mean_err / 100
            torch.testing.assert_close(inv_ld, -ld, atol=2e-3, rtol=2e-3)


def test_echo_rejects_overlapping_masks_and_preserves_empty_4d_positions():
    cfg = _tiny_4d_config()
    seq = ObjectSequencer(cfg)
    collator = PackedCollator(cfg, seq_len=3200)
    base = flatten_packed_batch(collator.collate_rows([[seq.build(_make_multiband_record(1))]]), cfg)
    partial_rec = {k: v for k, v in _make_multiband_record(3).items() if k not in ("hsc_image", "spectrum_sdss")}
    partial = flatten_packed_batch(collator.collate_rows([[seq.build(partial_rec)]]), cfg)
    assert partial["hsc_g_positions"].shape == (0, BOX_DIM)
    assert partial["sdss_spectra_positions"].shape == (0, BOX_DIM)
    assert len(list(echo_draw([base, partial], cfg, echo_factor=2, seed=5))) == 4

    for target_key in ("legacy_north_r_indices", "Z_indices"):
        corrupt = {**base, target_key: base[target_key].clone()}
        corrupt[target_key][0] = base["legacy_north_g_indices"][1]
        with pytest.raises(ValueError, match="one contiguous span"):
            list(echo_draw([corrupt], cfg, echo_factor=2, seed=5))

    col0 = {**base, "Z_indices": torch.zeros_like(base["Z_indices"])}
    with pytest.raises(ValueError, match="sequence position 0"):
        list(echo_draw([col0], cfg, echo_factor=2, seed=5))


def test_keep_empty_in_graph_connects_all_params_on_partial_and_empty_photon_groups():
    from torch.profiler import ProfilerActivity, profile

    torch.manual_seed(29)
    cfg = _tiny_4d_config()
    model = _activate_flows(AstroPT3Model(cfg)).train()
    seq = ObjectSequencer(cfg)
    collator = PackedCollator(cfg, seq_len=3200)
    names = cfg.modality_registry().names()

    rgb_only = {k: v for k, v in _make_multiband_record(3).items() if k in ("object_id", "galaxy_image", "Z", "ZWARN")}
    img_only = {k: v for k, v in _make_multiband_record(4).items() if k not in ("spectrum", "spectrum_sdss")}
    spec_only = {k: v for k, v in _make_multiband_record(5).items() if k in ("object_id", "spectrum")}
    # Include a ragged dual-spectrum batch (DESI + SDSS) to verify zero aten::nonzero in JetFormerFlow unpad too.
    ragged = _make_multiband_record(6)
    for rec in (rgb_only, img_only, spec_only, ragged):
        flat = flatten_packed_batch(collator.collate_rows([[seq.build(rec)]]), cfg)
        model.zero_grad(set_to_none=True)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            out, _, _ = embed_modalities(
                model,
                model.model.embed_tokens(flat["input_ids"]),
                flat["input_ids"],
                flat["position_ids"],
                {n: flat[f"{n}_values"] for n in names},
                None,
                {n: flat[f"{n}_positions"] for n in names},
                modality_indices={n: flat[f"{n}_indices"] for n in names},
                keep_empty_in_graph=True,
            )
            out.sum().backward()
        nonzero_calls = sum(e.count for e in prof.key_averages() if "nonzero" in e.key)
        assert nonzero_calls == 0, f"expected 0 aten::nonzero calls in embed_modalities, got {nonzero_calls}"
        for prefix, mod in (
            ("box_embedder", model.box_embedder),
            ("encoders", model.encoders),
            ("flows", model.flows),
            ("pos_embeds", model.pos_embeds),
        ):
            missing = [n for n, p in mod.named_parameters() if p.requires_grad and p.grad is None]
            assert not missing, f"{prefix} params missing grad: {missing}"


def test_embed_modalities_indices_take_precedence_and_check_col0():
    cfg = _tiny_4d_config({"legacy_north_g", "spectra"})
    model = _activate_flows(AstroPT3Model(cfg)).eval()
    seq = ObjectSequencer(cfg)
    flat = flatten_packed_batch(
        PackedCollator(cfg, seq_len=512).collate_rows([[seq.build(_make_multiband_record(1))]]), cfg
    )
    names = cfg.modality_registry().names()
    indices = {n: flat[f"{n}_indices"] for n in names}
    embeds = model.model.embed_tokens(flat["input_ids"])
    with torch.no_grad():
        ref, _, _ = embed_modalities(
            model, embeds, flat["input_ids"], flat["position_ids"],
            {n: flat[f"{n}_values"] for n in names}, None,
            {n: flat[f"{n}_positions"] for n in names},
            modality_indices=indices, check_col0=True,
        )
        with_empty_masks, _, _ = embed_modalities(
            model, embeds, flat["input_ids"], flat["position_ids"],
            {n: flat[f"{n}_values"] for n in names}, {},
            {n: flat[f"{n}_positions"] for n in names},
            modality_indices=indices, check_col0=True,
        )
    assert torch.equal(with_empty_masks, ref)

    bad_indices = {**indices, "legacy_north_g": indices["legacy_north_g"].clone()}
    bad_indices["legacy_north_g"][0] = 0
    with pytest.raises(ValueError, match="sequence position 0"):
        embed_modalities(
            model, embeds, flat["input_ids"], flat["position_ids"],
            {n: flat[f"{n}_values"] for n in names}, {},
            {n: flat[f"{n}_positions"] for n in names},
            modality_indices=bad_indices, check_col0=True,
        )


def test_nanotron_config_and_weight_map_cpu():
    import importlib.util

    nt_config_mod = pytest.importorskip("nanotron.config.astropt3_config")
    nt_model_mod = pytest.importorskip("nanotron.models.astropt3")
    raw = yaml.safe_load((NANOTRON_DIR / "astropt3-15m.yaml").read_text())["model"]["model_config"]
    nt_cfg = nt_config_mod.AstroPT3Config(**{k: v for k, v in raw.items() if k != "is_astropt3_config"})
    assert nt_cfg.vocab_size == 256
    with pytest.raises(ValueError, match="vocab_size"):
        nt_config_mod.AstroPT3Config(
            **{k: v for k, v in raw.items() if k not in ("is_astropt3_config", "vocab_size")},
            vocab_size=200,
        )

    tools_dir = ASTRO_DIR.parent / "nanotron" / "tools" / "astropt3"
    spec = importlib.util.spec_from_file_location("astropt3_convert_weights", tools_dir / "convert_weights.py")
    assert spec is not None and spec.loader is not None
    convert_weights = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(convert_weights)

    hf_kwargs = {
        hf_key: getattr(nt_cfg, nt_key)
        for hf_key, nt_key in convert_weights.get_config_mapping(nt_to_hf=False).items()
    }
    hf_kwargs["_attn_implementation"] = "sdpa"
    with torch.device("meta"):
        hf_model = AstroPT3Model(AstroPT3Config(**hf_kwargs))
    mapping = convert_weights.get_weight_mapping(nt_cfg, nt_to_hf=False)
    assert set(mapping) == set(dict(hf_model.named_parameters()))
    assert mapping["box_embedder.fc1.weight"] == "model.token_position_embeddings.pp_block.box_embedder.fc1.weight"
    assert any(k.startswith("flows.photon_2d.") for k in mapping)
    assert any(k.startswith("flows.photon_1d.") for k in mapping)

    flops = nt_model_mod.modality_flops_per_token(nt_cfg)
    assert set(flops) == set(nt_cfg.modality_names())
    assert all(v > 0 and np.isfinite(v) for v in flops.values())


@pytest.mark.gpu
def test_unified_4d_nanotron_absent_groups_and_flops():
    from dataclasses import asdict
    from importlib import import_module

    from test_nanotron_gpu import build_nt_model, make_nt, tiny_nt_config

    nt = make_nt()
    base = asdict(tiny_nt_config(nt))
    base.update(
        modalities=_recipe_modalities(_DEFAULT_4D_NAMES - {"hsc_y"}),
        vocab_size=256,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=2048,
        jetformer_flow_steps=2,
        jetformer_flow_hidden=32,
        jetformer_flow_depth=1,
        jetformer_flow_heads=4,
        jetformer_noise_max=0.0,
        jetformer_noise_min=0.0,
    )
    nt_config = nt.config_cls(**base)
    hf_config = nt.to_hf.get_hf_config(nt_config)

    flops = import_module("nanotron.models.astropt3").modality_flops_per_token(nt_config)
    assert set(flops) == set(nt_config.modality_names()) and all(v > 0 and np.isfinite(v) for v in flops.values())

    nt_model = build_nt_model(nt, nt_config).train()
    seq = ObjectSequencer(hf_config)
    collator = PackedCollator(hf_config, seq_len=3072)
    rgb_only = {k: v for k, v in _make_multiband_record(3).items() if k in ("object_id", "galaxy_image", "Z", "ZWARN")}
    img_only = {k: v for k, v in _make_multiband_record(4).items() if k not in ("spectrum", "spectrum_sdss")}
    spec_only = {k: v for k, v in _make_multiband_record(5).items() if k in ("object_id", "spectrum")}
    for rec in (rgb_only, img_only, spec_only):
        flat = {k: v.cuda() for k, v in flatten_packed_batch(collator.collate_rows([[seq.build(rec)]]), hf_config).items()}
        nt_model.zero_grad(set_to_none=True)
        loss = nt_model(**flat)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        missing = [n for n, p in nt_model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"params missing grad when photon group absent: {missing}"
