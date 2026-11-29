"""Regression checks for the public inference and interchange contracts."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from astropt3 import AstroPT3Config, AstroPT3Model, AstroPTPipeline, load_records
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
