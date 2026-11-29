"""Regression checks for the public inference and interchange contracts."""

import io

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from astropt3 import AstroPT3Config, AstroPT3Model, AstroPTPipeline, load_records
from astropt3.configuration_astropt3 import LEGACY_SOUTH_MODALITIES
from astropt3.infer import save_records_parquet, save_table_parquet


@pytest.mark.parametrize("writer", [save_records_parquet, save_table_parquet])
@pytest.mark.parametrize("reverse", [False, True])
def test_parquet_keeps_sparse_columns(tmp_path, writer, reverse):
    rows = [{"object_id": "a", "image_score": 1}, {"object_id": "b", "spectrum_score": 2}]
    if reverse:
        rows.reverse()
    table = pq.read_table(writer(rows, tmp_path / "sparse.parquet"))
    assert table.to_pylist() == [
        {"image_score": None, "spectrum_score": None, **row} for row in rows
    ]


def test_generate_rejects_resampling_an_override(tiny_model):
    pipe = AstroPTPipeline(tiny_model)
    with pytest.raises(ValueError, match="overridden targets.*Z"):
        pipe.generate({}, targets=["Z", "ebv"], overrides={"Z": 0.2})
    assert pipe.generate({}, targets=["ebv"], overrides={"Z": 0.2})["given"] == ["Z"]


def test_rectangular_image_keeps_its_shape_in_inference(tiny_config):
    config = AstroPT3Config(**{**tiny_config.to_dict(), "spiral": False})
    pipe = AstroPTPipeline(AstroPT3Model(config))
    band = "legacy_north_g"
    flux = torch.linspace(0.001, 0.01, 256).reshape(1, 8, 32)
    record = {"image": {"band": ["des-g"], "flux": flux}}

    encoded, = pipe.encode(record, band)
    torch.testing.assert_close(pipe.decode(encoded["z"], band, meta=encoded["meta"]), flux)
    scored = pipe.nll(record, targets=[band], per_token=True)
    assert scored["per_token"]["obj_0"][band]["map_2d"].shape == (1, 4)
    reconstructed = pipe.predict(record, targets=[band], teacher_forced=True)
    assert reconstructed["reconstructed"]["obj_0"][band]["predicted"].shape == (1, 8, 32)
    generated = pipe.generate(record, targets=[band], argmax=True)
    assert generated["samples"]["obj_0"][band]["values"].shape == (1, 1, 8, 32)


def test_generate_absent_band_from_partial_cube(tiny_model, full_record):
    pipe = AstroPTPipeline(tiny_model)
    image = full_record["image"]
    record = {"image": {"band": image["band"][:1], "flux": image["flux"][:1]}}
    scores = pipe.nll(record)["rows"][0]
    assert "nll_legacy_north_g" in scores and "nll_legacy_north_r" not in scores
    result = pipe.generate(record, given=["legacy_north_g"], targets=["legacy_north_r"])
    target = result["samples"]["obj_0"]["legacy_north_r"]
    assert target["bands"] == ["des-r"] and "truth" not in target


def test_column_map_is_a_simultaneous_rename():
    raw = {"image": {"band": ["rgb-r", "rgb-g", "rgb-b"]}, "x": 1, "y": 2}
    mapped, = load_records(raw, column_map={"galaxy_image": "image", "x": "y", "y": "x"})
    assert mapped == {"galaxy_image": raw["image"], "x": 2, "y": 1, "object_id": "obj_0"}
    assert "image" in raw and "galaxy_image" not in raw
    with pytest.raises(KeyError, match="missing"):
        load_records(raw, column_map={"missing": "x", "z": "missing"})


def test_npz_batches_on_mapped_object_id(tmp_path):
    path = tmp_path / "mapped.npz"
    np.savez(path, dr8_id=[42, 43], Z=[0.1, 0.2])
    assert load_records(path, column_map={"object_id": "dr8_id"}) == [
        {"object_id": "42", "Z": 0.1},
        {"object_id": "43", "Z": 0.2},
    ]


@pytest.mark.parametrize("shared", [True, False])
def test_npz_three_objects_with_three_bands(tmp_path, shared):
    bands = ["des-g", "des-r", "des-z"]
    labels = [bands, bands[::-1], bands]
    lam = np.array([4000.0, 5500.0, 7000.0], dtype=np.float32)
    path = tmp_path / "three.npz"
    np.savez(
        path,
        object_id=["a", "b", "c"],
        image__band=bands if shared else labels,
        spectrum__lambda=lam if shared else np.stack([lam, lam + 1, lam + 2]),
    )
    recs = load_records(path)
    assert [r["image"]["band"] for r in recs] == ([bands] * 3 if shared else labels)
    expected_lams = [lam] * 3 if shared else [lam, lam + 1, lam + 2]
    for rec, expected in zip(recs, expected_lams, strict=True):
        np.testing.assert_array_equal(rec["spectrum"]["lambda"], expected)


@pytest.mark.parametrize("size", [-1, 0])
def test_reject_invalid_batch_size_before_loading_records(tiny_model, size):
    pipe = AstroPTPipeline(tiny_model)
    for call in (pipe.embed, pipe.nll):
        with pytest.raises(ValueError, match="batch_size"):
            call("nonexistent.parquet", batch_size=size)
    with pytest.raises(ValueError, match="batch_size"):
        pipe.predict("nonexistent.parquet", targets=["Z"], batch_size=size)


def test_score_categories_declared_only_in_checkpoint(tiny_config):
    label = {
        "name": "review_class", "family": "scalar", "source": "legacy",
        "record_keys": ["review_class"], "input_size": 4, "categories": 4,
        "patch_size": 1, "pos_type": "index", "max_positions": 1,
    }
    config = AstroPT3Config(**{**tiny_config.to_dict(), "modalities": [label], "vocab_size": None})
    pipe = AstroPTPipeline(AstroPT3Model(config))
    probs = pipe.predict({}, targets=["review_class"])["predictions"]["obj_0"]["review_class"]["probs"]
    row, = pipe.nll({"review_class": 2}, targets=["review_class"])["rows"]
    assert row["nll_review_class"] == pytest.approx(-np.log(probs[2]))
    for invalid in (-1, 4, 1.5):
        with pytest.raises(ValueError, match="missing required modalities"):
            pipe.nll({"review_class": invalid}, targets=["review_class"])


def test_default_query_embedding_uses_context_in_one_layer_model(tiny_config):
    config = AstroPT3Config(**{
        **tiny_config.to_dict(), "num_hidden_layers": 1, "layer_types": tiny_config.layer_types[:1],
    })
    pipe = AstroPTPipeline(AstroPT3Model(config))
    embeddings = []
    for signal in (0.001, 0.01):
        result = pipe.embed(
            {"image": {"band": ["des-g"], "flux": np.full((1, 8, 8), signal, dtype=np.float32)}},
            given=["legacy_north_g"], query_modality="spectra",
        )
        assert result["layer_index"] == 1
        embeddings.append(result["embeddings"])
    assert not np.array_equal(*embeddings)


def test_embed_excludes_labels_and_query_target(tiny_model, full_record):
    pipe = AstroPTPipeline(tiny_model)
    with pytest.raises(ValueError, match="include_scalars"):
        pipe.embed([full_record], given=["Z"])
    with pytest.raises(ValueError, match="include_scalars"):
        pipe.embed([full_record], overrides={"Z": 0.3})
    assert len(pipe.embed([full_record], given=["Z"], include_scalars=True)["rows"]) == 1
    with pytest.raises(ValueError, match="query_modality"):
        pipe.embed([full_record], given=["spectra"], query_modality="spectra")
    without_spec = {k: v for k, v in full_record.items() if k != "spectrum"}
    np.testing.assert_array_equal(
        pipe.embed([full_record], query_modality="spectra")["embeddings"],
        pipe.embed([without_spec], query_modality="spectra")["embeddings"],
    )


def test_override_does_not_unlock_bad_sibling_scalar_sharing_quality_flag(tiny_config, image_only_record):
    modalities = [
        *tiny_config.modalities,
        {"name": "sdss_Z", "family": "scalar", "source": "sdss", "record_keys": ["sdss_Z"],
         "input_size": 1, "patch_size": 1, "pos_type": "index", "max_positions": 1},
        {"name": "sdss_vdisp", "family": "scalar", "source": "sdss", "record_keys": ["sdss_VDISP"],
         "input_size": 1, "patch_size": 1, "pos_type": "index", "max_positions": 1},
    ]
    cfg = AstroPT3Config(**{**tiny_config.to_dict(), "modalities": modalities, "vocab_size": None})
    pipe = AstroPTPipeline(AstroPT3Model(cfg).eval())

    bad_rec = {**image_only_record, "sdss_Z": 0.5, "sdss_VDISP": 200.0, "sdss_ZWARNING": 4.0}
    row = pipe.nll([bad_rec], overrides={"sdss_Z": 0.3})["rows"][0]
    assert "nll_sdss_vdisp" not in row

    missing_flag_rec = {**image_only_record, "sdss_Z": 0.5, "sdss_VDISP": 200.0}
    row_missing = pipe.nll([missing_flag_rec], overrides={"sdss_Z": 0.3})["rows"][0]
    assert "nll_sdss_vdisp" not in row_missing

    good_rec = {**image_only_record, "sdss_Z": 0.5, "sdss_VDISP": 200.0, "sdss_ZWARNING": 0.0}
    row_good = pipe.nll([good_rec], overrides={"sdss_Z": 0.3})["rows"][0]
    assert "nll_sdss_vdisp" in row_good


def test_sparse_dataframe_and_empty_or_null_structs_treat_modalities_as_absent(
    tiny_model, full_record, image_only_record
):
    pipe = AstroPTPipeline(tiny_model)
    df = pd.DataFrame([
        {"object_id": "both", "image": full_record["image"], "spectrum": full_record["spectrum"]},
        {"object_id": "img_only", "image": image_only_record["image"]},
    ])
    nll_rows = pipe.nll(df)["rows"]
    assert "nll_spectra" in nll_rows[0] and "nll_spectra" not in nll_rows[1]
    assert len(pipe.predict(df, targets=["Z"], n_mc=16)["rows"]) == 2
    assert pipe.embed(df)["embeddings"].shape[0] == 2

    for absent in (
        [],
        pd.NA,
        float("nan"),
        pd.DataFrame(columns=["flux", "lambda", "mask"]),
        {"flux": None, "lambda": None, "mask": None},
        {"bytes": None, "path": None},
    ):
        rec = {"object_id": "sparse", "image": image_only_record["image"], "spectrum": absent}
        loaded, = load_records([rec])
        assert loaded["spectrum"] is None
        row = pipe.nll([rec])["rows"][0]
        assert "nll_legacy_north_g" in row and "nll_spectra" not in row


def test_parquet_null_fill_mask_matches_omitted_mask(tmp_path, tiny_model):
    image = {"band": ["des-g"], "flux": np.zeros((1, 8, 8), np.float32)}
    rows = [
        {"object_id": "masked", "image": {**image, "fill_mask": image["flux"] != 0}},
        {"object_id": "unmasked", "image": image},
    ]
    path = save_records_parquet(rows, tmp_path / "images.parquet")
    assert pq.read_table(path).to_pylist()[1]["image"]["fill_mask"] is None
    pipe = AstroPTPipeline(tiny_model)
    assert pipe.nll(path)["rows"] == pipe.nll(rows)["rows"]


def test_predict_rejects_overridden_targets_and_invalid_sample_counts(tiny_model, image_only_record):
    pipe = AstroPTPipeline(tiny_model)
    for teacher_forced in (False, True):
        with pytest.raises(ValueError, match="overridden targets.*Z"):
            pipe.predict(
                [image_only_record],
                targets=["Z"],
                given=["legacy_north_g"],
                overrides={"Z": 0.4},
                teacher_forced=teacher_forced,
            )
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="n_mc"):
            pipe.predict("nonexistent.parquet", targets=["Z"], n_mc=bad)
        with pytest.raises(ValueError, match="n must be"):
            pipe.generate("nonexistent.parquet", targets=["Z"], n=bad)


def test_explicit_nll_ignores_bad_unrelated_columns(tiny_model, image_only_record):
    pipe = AstroPTPipeline(tiny_model)
    messy = {**image_only_record, "ebv": "N/A"}
    row = pipe.nll([messy], targets=["legacy_north_g"], given=[])["rows"][0]
    assert np.isfinite(row["nll_legacy_north_g"])


def test_generate_honors_wavelength_grids_and_default_sdss_grid(tiny_config, image_only_record):
    sdss_mod = {
        **next(m for m in tiny_config.modalities if m["name"] == "spectra"),
        "source": "sdss",
        "record_keys": ["spectrum_sdss"],
    }
    cfg = AstroPT3Config(
        **{**tiny_config.to_dict(), "modalities": [*tiny_config.modalities[:3], sdss_mod]}
    )
    pipe = AstroPTPipeline(AstroPT3Model(cfg).eval())

    # Default SDSS grid when target spectrum is absent
    default_out = pipe.generate(
        [image_only_record], targets=["spectra"], given=["legacy_north_g"], n=1, argmax=True
    )
    default_spec = default_out["samples"][image_only_record["object_id"]]["spectra"]
    assert default_spec["values"].shape == (1, 3840) and default_spec["lambda"].shape == (3840,)

    # Explicit wavelength_grids overrides an existing spectrum's grid on the record
    lam_existing = (4000.0 * 10 ** (np.arange(128) * 1e-4)).astype(np.float32)
    lam_custom = (5000.0 * 10 ** (np.arange(64) * 1e-4)).astype(np.float32)
    rec = {
        **image_only_record,
        "spectrum_sdss": {
            "flux": np.ones(128, dtype=np.float32),
            "lambda": torch.tensor(lam_existing, requires_grad=True),
            "mask": np.zeros(128, dtype=bool),
        },
    }
    observed = pipe.generate([rec], targets=["spectra"], argmax=True)["samples"][rec["object_id"]]["spectra"]
    np.testing.assert_array_equal(observed["lambda"], lam_existing)
    assert observed["values"].shape == (1, 128)

    custom_out = pipe.generate(
        [rec],
        targets=["spectra"],
        given=["legacy_north_g"],
        wavelength_grids={"spectra": lam_custom},
        n=1,
        argmax=True,
    )
    custom_spec = custom_out["samples"][rec["object_id"]]["spectra"]
    assert custom_spec["values"].shape == (1, 64)
    np.testing.assert_allclose(custom_spec["lambda"], lam_custom)
    assert "truth" not in custom_spec

    with pytest.raises(ValueError, match="not a spectrum"):
        pipe.generate(
            [rec], targets=["spectra"], given=["legacy_north_g"], wavelength_grids={"legacy_north_g": lam_custom}
        )
    with pytest.raises(ValueError, match="not in targets"):
        pipe.generate(
            [rec], targets=["legacy_north_g"], wavelength_grids={"spectra": lam_custom}
        )


def test_inference_batches_trim_trailing_padding(monkeypatch, tiny_model, image_only_record):
    pipe = AstroPTPipeline(tiny_model)
    seen_widths: list[int] = []
    orig_forward = tiny_model.forward

    def spy_forward(*args, **kwargs):
        seen_widths.append(kwargs["input_ids"].shape[1])
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(tiny_model, "forward", spy_forward)
    pipe.nll([image_only_record], targets=["legacy_north_g"], seq_len=4096)
    pipe.predict([image_only_record], targets=["Z"], given=["legacy_north_g"], seq_len=4096, n_mc=16)
    pipe.embed([image_only_record], given=["legacy_north_g"], seq_len=4096)
    # Single legacy_north_g span is 1 + 146 = 147 tokens (+1 for <|begin_Z|> in predict).
    assert seen_widths == [147, 148, 147]


def test_grad_attribution_works_inside_no_grad_for_predict_encode_and_decode(
    tiny_config, full_record
):
    mods = [*tiny_config.modalities, LEGACY_SOUTH_MODALITIES[0]]
    cfg = AstroPT3Config(**{**tiny_config.to_dict(), "modalities": mods, "vocab_size": None})
    pipe = AstroPTPipeline(AstroPT3Model(cfg).eval())
    oid = full_record["object_id"]

    # Zero-shot predict with Legacy South NaN replacement during load_records
    south_flux = torch.full((1, 8, 8), 0.1, dtype=torch.float32)
    south_flux[0, 0, 0] = float("nan")
    south_flux.requires_grad_(True)
    south_rec = {"object_id": oid, "legacy_south_image": {"flux": south_flux, "band": ["des-g"]}}
    with torch.no_grad():
        pred = pipe.predict([south_rec], targets=["Z"], given=["legacy_south_g"], n_mc=8, grad=True)
        assert not torch.is_grad_enabled()
    pred["tensors"][oid]["Z"]["mean_norm"].sum().backward()
    assert south_flux.grad is not None and torch.isfinite(south_flux.grad).all()
    assert south_flux.grad.abs().sum() > 0

    # Teacher-forced predict
    tf_flux = torch.tensor(full_record["image"]["flux"], dtype=torch.float32, requires_grad=True)
    tf_rec = {**full_record, "image": {**full_record["image"], "flux": tf_flux}}
    with torch.no_grad():
        tf = pipe.predict([tf_rec], targets=["legacy_north_g"], given=[], teacher_forced=True, grad=True)
        assert not torch.is_grad_enabled()
    tf["tensors"][oid]["legacy_north_g"]["residual"].square().mean().backward()
    assert tf_flux.grad is not None and tf_flux.grad[0].abs().sum() > 0

    # Flow encode and decode
    enc_flux = torch.tensor(full_record["image"]["flux"], dtype=torch.float32, requires_grad=True)
    enc_rec = {**full_record, "image": {**full_record["image"], "flux": enc_flux}}
    with torch.no_grad():
        enc, = pipe.encode([enc_rec], modality="legacy_north_g", grad=True)
        assert not torch.is_grad_enabled()
    enc["z"].sum().backward()
    assert enc_flux.grad is not None and enc_flux.grad[0].abs().sum() > 0

    z_in = enc["z"].detach().requires_grad_(True)
    with torch.no_grad():
        dec = pipe.decode(z_in, modality="legacy_north_g", meta=enc["meta"], grad=True)
        assert not torch.is_grad_enabled()
    dec.sum().backward()
    assert z_in.grad is not None and z_in.grad.abs().sum() > 0


def test_unused_survey_columns_skipped_and_corrupt_sdss_raises_value_error(
    monkeypatch, tmp_path, tiny_config
):
    mods = [
        *tiny_config.modalities,
        {
            "name": "hsc_g", "family": "image", "source": "hsc", "record_keys": ["hsc_image"],
            "band": "hsc-g", "input_size": 64, "patch_size": 8, "max_positions": 144,
        },
        {
            "name": "sdss_spectra", "family": "spectrum", "source": "sdss",
            "record_keys": ["spectrum_sdss"], "input_size": 64, "patch_size": 64,
            "pos_type": "continuous", "pos_input_size": 1, "max_positions": 256,
        },
    ]
    cfg = AstroPT3Config(**{**tiny_config.to_dict(), "modalities": mods, "vocab_size": None})
    pipe = AstroPTPipeline(AstroPT3Model(cfg).eval())

    row = {
        "object_id": "g0",
        "image": {"flux": np.full((1, 8, 8), 0.1, dtype=np.float32), "band": ["des-g"]},
        "hsc_image": {"flux": np.full((1, 8, 8), np.nan, dtype=np.float32), "band": ["hsc-g"]},
        "spectrum_sdss": {"flux": None, "lambda": [4000.0], "mask": [False]},
    }
    pq_path = save_records_parquet([row], tmp_path / "mixed.parquet")

    read_columns: list[list[str]] = []
    orig_iter = pq.ParquetFile.iter_batches

    def spy_iter(self, *args, columns=None, **kwargs):
        read_columns.append(list(columns) if columns is not None else [])
        return orig_iter(self, *args, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", spy_iter)

    for source in ([row], pq_path):
        assert np.isfinite(pipe.nll(source, targets=["legacy_north_g"], given=[])["rows"][0]["nll_total"])
        assert len(pipe.predict(source, targets=["Z"], given=["legacy_north_g"], n_mc=8)["rows"]) == 1
        assert pipe.embed(source, given=["legacy_north_g"])["embeddings"].shape[0] == 1
        assert len(pipe.encode(source, modality="legacy_north_g")) == 1
        assert "g0" in pipe.generate(source, targets=["Z"], given=["legacy_north_g"], argmax=True)["samples"]

    assert read_columns and all("hsc_image" not in cols and "spectrum_sdss" not in cols for cols in read_columns)

    with pytest.raises(ValueError, match="aligned"):
        pipe.nll([row], targets=["sdss_spectra"], given=[])
    with pytest.raises(ValueError, match="aligned"):
        load_records([{"spectrum_sdss": row["spectrum_sdss"]}], config=cfg)


def test_parquet_streams_in_batches_without_read_table(monkeypatch, tmp_path, tiny_model):
    pipe = AstroPTPipeline(tiny_model)
    rows = [
        {
            "object_id": f"obj_{i}",
            "image": {"flux": np.full((1, 8, 8), 0.05 * (i + 1), dtype=np.float32), "band": ["des-g"]},
            "Z": 0.1 + 0.05 * i,
            "ZWARN": 0.0,
        }
        for i in range(5)
    ]
    pq_path = save_records_parquet(rows, tmp_path / "stream.parquet")

    def _forbid_read_table(*args, **kwargs):
        raise AssertionError("Parquet inputs must stream via ParquetFile.iter_batches")

    chunk_sizes: list[int] = []
    orig_iter = pq.ParquetFile.iter_batches

    def spy_iter(self, *args, **kwargs):
        for batch in orig_iter(self, *args, **kwargs):
            chunk_sizes.append(batch.num_rows)
            yield batch

    monkeypatch.setattr(pq, "read_table", _forbid_read_table)
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", spy_iter)

    streamed = pipe.nll(pq_path, targets=["legacy_north_g"], given=[], batch_size=2)["rows"]
    in_mem = pipe.nll(rows, targets=["legacy_north_g"], given=[], batch_size=2)["rows"]
    assert chunk_sizes == [2, 2, 1]
    assert [r["object_id"] for r in streamed] == [r["object_id"] for r in in_mem]
    np.testing.assert_allclose(
        [r["nll_total"] for r in streamed], [r["nll_total"] for r in in_mem], rtol=1e-6
    )

    # Parquet with zero needed columns (unconditional prior, no object_id column)
    other_pq = save_records_parquet([{"unrelated": 1}, {"unrelated": 2}], tmp_path / "other.parquet")
    prior = pipe.predict(other_pq, targets=["Z"], given=[], n_mc=8, batch_size=1)
    assert [r["object_id"] for r in prior["rows"]] == ["obj_0", "obj_1"]

    # Duplicate object_ids across separate Parquet chunks still raise
    dup_pq = save_records_parquet([rows[0], rows[1], rows[0]], tmp_path / "dup.parquet")
    with pytest.raises(ValueError, match="duplicate object_id 'obj_0'"):
        pipe.nll(dup_pq, targets=["legacy_north_g"], given=[], batch_size=2)


def test_decode_supports_batched_positions_and_null_desi_lambda(tiny_model, full_record):
    pipe = AstroPTPipeline(tiny_model)

    for modality in ("legacy_north_g", "spectra"):
        enc = pipe.encode([full_record, {**full_record, "object_id": "copy"}], modality=modality)
        z_batch = torch.stack([e["z"] for e in enc], dim=0)
        pos_batch = torch.stack([e["positions"] for e in enc], dim=0)
        decoded_batch = pipe.decode(z_batch, modality=modality, positions=pos_batch, meta=enc[0]["meta"])
        decoded_single = pipe.decode(enc[0]["z"], modality=modality, positions=enc[0]["positions"], meta=enc[0]["meta"])
        torch.testing.assert_close(decoded_batch[0], decoded_single)
        torch.testing.assert_close(decoded_batch[1], decoded_single)
        with pytest.raises(ValueError, match="expected positions shaped"):
            pipe.decode(z_batch, modality=modality, positions=pos_batch[:1], meta=enc[0]["meta"])

    enc_spec, = pipe.encode([full_record], modality="spectra")
    torch.testing.assert_close(
        pipe.decode(enc_spec["z"], modality="spectra", meta={"lambda": None}),
        pipe.decode(enc_spec["z"], modality="spectra"),
    )


def test_load_records_decodes_rgb_png_bytes_from_single_and_batched_npz(tmp_path):
    buf0, buf1 = io.BytesIO(), io.BytesIO()
    Image.fromarray(np.full((16, 16, 3), 64, dtype=np.uint8)).save(buf0, format="PNG")
    Image.fromarray(np.full((16, 16, 3), 192, dtype=np.uint8)).save(buf1, format="PNG")
    png0, png1 = buf0.getvalue(), buf1.getvalue()

    ref0, ref1 = load_records([
        {"object_id": "rgb_0", "galaxy_image": {"bytes": png0}},
        {"object_id": "rgb_1", "galaxy_image": {"bytes": png1}},
    ])

    single_npz = tmp_path / "rgb_single.npz"
    np.savez(single_npz, object_id=np.asarray("rgb_0"), galaxy_image__bytes=np.asarray(png0))
    loaded_single, = load_records(single_npz)
    assert loaded_single["galaxy_image"]["band"] == ["rgb-r", "rgb-g", "rgb-b"]
    np.testing.assert_array_equal(loaded_single["galaxy_image"]["flux"], ref0["galaxy_image"]["flux"])

    batch_npz = tmp_path / "rgb_batch.npz"
    np.savez(batch_npz, object_id=np.asarray(["rgb_0", "rgb_1"]), galaxy_image__bytes=np.asarray([png0, png1]))
    loaded_batch = load_records(batch_npz)
    assert [r["object_id"] for r in loaded_batch] == ["rgb_0", "rgb_1"]
    np.testing.assert_array_equal(loaded_batch[0]["galaxy_image"]["flux"], ref0["galaxy_image"]["flux"])
    np.testing.assert_array_equal(loaded_batch[1]["galaxy_image"]["flux"], ref1["galaxy_image"]["flux"])
