"""Offline CPU (and marked GPU) tests for astropt3.infer (AstroPTPipeline + record I/O)."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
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
from astropt3.infer import (
    _summarize_gmm_scalar,
    load_records,
    save_records_parquet,
    save_table_parquet,
)
from astropt3.modalities import GMMHead


@pytest.fixture(scope="module")
def pipeline(tiny_model):
    return AstroPTPipeline(tiny_model)


@pytest.fixture(scope="module")
def saved_checkpoint(tmp_path_factory, tiny_model):
    ckpt_dir = tmp_path_factory.mktemp("ckpt")
    tiny_model.save_pretrained(ckpt_dir)
    return ckpt_dir


def _pipe_with(tiny_config, *, modalities=None, **overrides) -> AstroPTPipeline:
    cfg = AstroPT3Config(
        **{**tiny_config.to_dict(), **overrides, **({"modalities": modalities, "vocab_size": None} if modalities is not None else {})}
    )
    return AstroPTPipeline(AstroPT3Model(cfg).eval())


def _pin_gmm_head(model: AstroPT3Model, name: str, *, mean: float = 0.0, log_sigma: float = -7.0) -> None:
    head = model.decoders[name]
    assert isinstance(head, GMMHead)
    with torch.no_grad():
        head.proj.weight.zero_()
        bias = head.proj.weight.new_zeros(head.k, 1 + 2 * head.d)
        bias[:, 1 : 1 + head.d] = mean
        bias[:, 1 + head.d :] = log_sigma
        head.proj.bias = torch.nn.Parameter(bias.flatten())


def _png_bytes(fill: int = 128, size: int = 16) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((size, size, 3), fill, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 0. inspect
# ---------------------------------------------------------------------------


def test_inspect_checkpoint_from_config_pipeline_and_dir(tiny_config, pipeline, saved_checkpoint):
    from_cfg, from_pipe, from_dir = inspect_checkpoint(tiny_config), pipeline.inspect(), inspect_checkpoint(saved_checkpoint)
    assert from_cfg == from_pipe == from_dir
    assert from_cfg["model_type"] == "astropt3" and from_cfg["spiral"] is tiny_config.spiral
    assert set(from_cfg["families"]["image"]) == {"legacy_north_g", "legacy_north_r", "legacy_north_z"}
    assert from_cfg["families"]["spectrum"] == ["spectra"]
    assert set(from_cfg["families"]["scalar"]) == {"Z", "ebv", "photometry"}
    z_info = next(m for m in from_cfg["modalities"] if m["name"] == "Z")
    assert z_info["kind"] == "continuous" and z_info["quality_gates"] == {"ZWARN": 0.0}
    desi_info = next(m for m in from_cfg["modalities"] if m["name"] == "spectra")
    assert desi_info["wavelength_grid"] == {
        "spacing": "linear", "min_angstrom": 3600.0, "max_angstrom": 9824.0, "step_angstrom": 0.8, "n_bins": DESI_LAMBDA_BINS
    }
    sdss_mod = {**next(m for m in tiny_config.modalities if m["name"] == "spectra"), "source": "sdss", "record_keys": ["spectrum_sdss"]}
    sdss_info = next(m for m in inspect_checkpoint(_pipe_with(tiny_config, modalities=[sdss_mod]).config)["modalities"] if m["name"] == "spectra")
    assert sdss_info["wavelength_grid"] == {
        "spacing": "log10", "min_angstrom": 3500.0, "max_angstrom": 11000.0, "step_dex": 1e-4, "variable_length": True
    }


# ---------------------------------------------------------------------------
# Record I/O (Parquet, nested-pandas, RGB bytes, NPZ, column_map, streaming)
# ---------------------------------------------------------------------------


def test_parquet_roundtrip_column_map_and_null_fill_mask(tmp_path, tiny_model, full_record):
    path = save_records_parquet([full_record], tmp_path / "records.parquet")
    rec, = load_records(path)
    assert rec["object_id"] == full_record["object_id"]
    assert rec["image"]["band"] == full_record["image"]["band"]
    assert np.allclose(rec["image"]["flux"], full_record["image"]["flux"])
    assert np.allclose(rec["spectrum"]["flux"], full_record["spectrum"]["flux"])
    assert np.array_equal(rec["spectrum"]["mask"], full_record["spectrum"]["mask"])

    # Simultaneous non-mutating column_map rename + missing column error
    raw = {"image": {"band": ["rgb-r", "rgb-g", "rgb-b"]}, "x": 1, "y": 2}
    mapped, = load_records(raw, column_map={"galaxy_image": "image", "x": "y", "y": "x"})
    assert mapped == {"galaxy_image": raw["image"], "x": 2, "y": 1, "object_id": "obj_0"}
    assert "image" in raw and "galaxy_image" not in raw
    with pytest.raises(KeyError, match="missing"):
        load_records(raw, column_map={"missing": "x", "z": "missing"})

    # Null Arrow fill_mask matches omitted mask
    image = {"band": ["des-g"], "flux": np.zeros((1, 8, 8), np.float32)}
    rows = [{"object_id": "masked", "image": {**image, "fill_mask": image["flux"] != 0}}, {"object_id": "unmasked", "image": image}]
    img_pq = save_records_parquet(rows, tmp_path / "images.parquet")
    assert pq.read_table(img_pq).to_pylist()[1]["image"]["fill_mask"] is None
    pipe = AstroPTPipeline(tiny_model)
    assert pipe.nll(img_pq)["rows"] == pipe.nll(rows)["rows"]

    # Indexed Parquet keeps object_id / mapped ID columns instead of dropping DataFrame index
    idx_pq = tmp_path / "indexed.parquet"
    pd.DataFrame({"object_id": ["gal_A", "gal_B"], "Z": [0.1, 0.2]}).set_index("object_id").to_parquet(idx_pq)
    assert [r["object_id"] for r in load_records(idx_pq)] == ["gal_A", "gal_B"]
    mapped_idx_pq = tmp_path / "indexed_mapped.parquet"
    pd.DataFrame({"dr8_id": ["gal_A", "gal_B"], "Z": [0.1, 0.2]}).set_index("dr8_id").to_parquet(mapped_idx_pq)
    assert [r["object_id"] for r in load_records(mapped_idx_pq, column_map={"object_id": "dr8_id"})] == ["gal_A", "gal_B"]

    # Sparse JSONL allows optional mapped columns to be omitted per row, while rejecting typos
    jsonl = tmp_path / "sparse.jsonl"
    jsonl.write_text('{"object_id": "a", "Z": 0.1, "ebv_src": 0.05}\n{"object_id": "b", "Z": 0.2}\n')
    sparse_recs = load_records(jsonl, column_map={"ebv": "ebv_src"})
    assert sparse_recs == [{"object_id": "a", "Z": 0.1, "ebv": 0.05}, {"object_id": "b", "Z": 0.2}]
    with pytest.raises(KeyError, match="ebv_typo"):
        load_records(jsonl, column_map={"ebv": "ebv_typo"})


@pytest.mark.parametrize("writer", [save_records_parquet, save_table_parquet])
@pytest.mark.parametrize("reverse", [False, True])
def test_parquet_keeps_sparse_columns(tmp_path, writer, reverse):
    rows = [{"object_id": "a", "image_score": 1}, {"object_id": "b", "spectrum_score": 2}]
    if reverse:
        rows.reverse()
    table = pq.read_table(writer(rows, tmp_path / "sparse.parquet"))
    assert table.to_pylist() == [{"image_score": None, "spectrum_score": None, **row} for row in rows]


@pytest.mark.parametrize("ids, duplicate", [([42, "42"], "42"), ([None, "obj_0"], "obj_0")])
def test_load_records_rejects_duplicate_normalized_ids(ids, duplicate):
    with pytest.raises(ValueError, match=f"duplicate object_id {duplicate!r}"):
        load_records([{"src_id": oid} for oid in ids], column_map={"object_id": "src_id"})


def test_load_records_nested_pandas_sparse_dataframe_and_rgb_bytes(tmp_path, tiny_model, full_record, image_only_record):
    nf = nested_frame(
        [{"object_id": full_record["object_id"], "Z": full_record["Z"], "ZWARN": 0.0, "spectrum": full_record["spectrum"]}],
        nested_fields=("spectrum",),
    )
    nf_path = tmp_path / "nested.parquet"
    nf.to_parquet(nf_path)
    loaded, = load_records(nf_path)
    assert loaded["object_id"] == full_record["object_id"]
    assert loaded["spectrum"]["flux"].shape == full_record["spectrum"]["flux"].shape

    # Sparse DataFrames and empty/null structs treat absent modalities cleanly
    pipe = AstroPTPipeline(tiny_model)
    df = pd.DataFrame([
        {"object_id": "both", "image": full_record["image"], "spectrum": full_record["spectrum"]},
        {"object_id": "img_only", "image": image_only_record["image"]},
    ])
    nll_rows = pipe.nll(df)["rows"]
    assert "nll_spectra" in nll_rows[0] and "nll_spectra" not in nll_rows[1]
    assert len(pipe.predict(df, targets=["Z"], n_mc=16)["rows"]) == 2
    assert pipe.embed(df)["embeddings"].shape[0] == 2
    for absent in ([], pd.NA, float("nan"), pd.DataFrame(columns=["flux", "lambda", "mask"]), {"flux": None, "lambda": None, "mask": None}, {"bytes": None, "path": None}):
        rec = {"object_id": "sparse", "image": image_only_record["image"], "spectrum": absent}
        assert load_records([rec])[0]["spectrum"] is None
        row = pipe.nll([rec])["rows"][0]
        assert "nll_legacy_north_g" in row and "nll_spectra" not in row

    # HF-style RGB PNG bytes struct (dict + mixed Parquet)
    png = _png_bytes(128)
    rec_rgb, = load_records([{"object_id": "rgb_0", "galaxy_image": {"bytes": png}}])
    assert rec_rgb["galaxy_image"]["band"] == ["rgb-r", "rgb-g", "rgb-b"]
    assert rec_rgb["galaxy_image"]["flux"].shape == (3, 16, 16)
    offsets = rec_rgb["galaxy_image"]["flux"] * 255.0 - 128.0
    assert offsets.min() >= 0 and offsets.max() <= 1 and offsets.std() > 0.25
    mixed = save_records_parquet(
        [{"object_id": "rgb_0", "galaxy_image": {"bytes": png}}, {"object_id": "decoded", "galaxy_image": rec_rgb["galaxy_image"]}],
        tmp_path / "mixed_rgb.parquet",
    )
    for row in load_records(mixed):
        np.testing.assert_array_equal(row["galaxy_image"]["flux"], rec_rgb["galaxy_image"]["flux"])


def test_load_records_npz_variants_and_rgb_bytes(tmp_path, full_record):
    single_path = tmp_path / "single.npz"
    np.savez(
        single_path,
        object_id=np.asarray("obj_single"),
        **{"image.flux": full_record["image"]["flux"], "image.band": np.asarray(full_record["image"]["band"]), "Z": np.asarray(0.42)},
    )
    rec, = load_records(single_path)
    assert rec["object_id"] == "obj_single" and rec["image"]["flux"].shape == full_record["image"]["flux"].shape

    # Batched NPZ on mapped object_id; batched payloads without an ID array fail clearly
    mapped_npz = tmp_path / "mapped.npz"
    np.savez(mapped_npz, dr8_id=[42, 43], Z=[0.1, 0.2])
    assert load_records(mapped_npz, column_map={"object_id": "dr8_id"}) == [
        {"object_id": "42", "Z": 0.1},
        {"object_id": "43", "Z": 0.2},
    ]
    unindexed_npz = tmp_path / "unindexed_batch.npz"
    np.savez(unindexed_npz, image__flux=np.zeros((2, 1, 8, 8), dtype=np.float32), image__band=["des-g"])
    with pytest.raises(ValueError, match="batched NPZ archive requires a 1-D"):
        load_records(unindexed_npz)

    # Shared vs per-object 1-D subfields when N == len(bands)
    bands = ["des-g", "des-r", "des-z"]
    labels = [bands, bands[::-1], bands]
    lam = np.array([4000.0, 5500.0, 7000.0], dtype=np.float32)
    for shared in (True, False):
        three_npz = tmp_path / f"three_{shared}.npz"
        np.savez(
            three_npz,
            object_id=["a", "b", "c"],
            image__band=bands if shared else labels,
            spectrum__lambda=lam if shared else np.stack([lam, lam + 1, lam + 2]),
        )
        recs = load_records(three_npz)
        assert [r["image"]["band"] for r in recs] == ([bands] * 3 if shared else labels)
        for r, expected in zip(recs, ([lam] * 3 if shared else [lam, lam + 1, lam + 2]), strict=True):
            np.testing.assert_array_equal(r["spectrum"]["lambda"], expected)

    # Single and batched RGB PNG bytes in NPZ
    png0, png1 = _png_bytes(64), _png_bytes(192)
    ref0, ref1 = load_records([{"object_id": "rgb_0", "galaxy_image": {"bytes": png0}}, {"object_id": "rgb_1", "galaxy_image": {"bytes": png1}}])
    s_npz, b_npz = tmp_path / "rgb_single.npz", tmp_path / "rgb_batch.npz"
    np.savez(s_npz, object_id=np.asarray("rgb_0"), galaxy_image__bytes=np.asarray(png0))
    np.savez(b_npz, object_id=np.asarray(["rgb_0", "rgb_1"]), galaxy_image__bytes=np.asarray([png0, png1]))
    loaded_s, = load_records(s_npz)
    loaded_b = load_records(b_npz)
    assert loaded_s["galaxy_image"]["band"] == ["rgb-r", "rgb-g", "rgb-b"]
    np.testing.assert_array_equal(loaded_s["galaxy_image"]["flux"], ref0["galaxy_image"]["flux"])
    assert [r["object_id"] for r in loaded_b] == ["rgb_0", "rgb_1"]
    np.testing.assert_array_equal(loaded_b[0]["galaxy_image"]["flux"], ref0["galaxy_image"]["flux"])
    np.testing.assert_array_equal(loaded_b[1]["galaxy_image"]["flux"], ref1["galaxy_image"]["flux"])


def test_parquet_streams_in_batches_without_read_table(monkeypatch, tmp_path, tiny_model):
    pipe = AstroPTPipeline(tiny_model)
    rows = [
        {"object_id": f"obj_{i}", "image": {"flux": np.full((1, 8, 8), 0.05 * (i + 1), dtype=np.float32), "band": ["des-g"]}, "Z": 0.1 + 0.05 * i, "ZWARN": 0.0}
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
    np.testing.assert_allclose([r["nll_total"] for r in streamed], [r["nll_total"] for r in in_mem], rtol=1e-6)

    # Zero-needed-column Parquet (unconditional prior without object_id column)
    other_pq = save_records_parquet([{"unrelated": 1}, {"unrelated": 2}], tmp_path / "other.parquet")
    assert [r["object_id"] for r in pipe.predict(other_pq, targets=["Z"], given=[], n_mc=8, batch_size=1)["rows"]] == ["obj_0", "obj_1"]

    # Duplicate object_id across separate Parquet chunks
    dup_pq = save_records_parquet([rows[0], rows[1], rows[0]], tmp_path / "dup.parquet")
    with pytest.raises(ValueError, match="duplicate object_id 'obj_0'"):
        pipe.nll(dup_pq, targets=["legacy_north_g"], given=[], batch_size=2)


def test_local_survey_decoding_hsc_south_sdss_and_unused_column_pruning(monkeypatch, tmp_path, tiny_config):
    hsc_mod = {"name": "hsc_g", "source": "hsc", "family": "image", "record_keys": ["cutout"], "band": "hsc-g", "input_size": 64, "patch_size": 8, "max_positions": 144}
    south_mod = {**LEGACY_SOUTH_MODALITIES[1], "record_keys": ["south_cutout"]}
    sdss_mod = {**next(m for m in tiny_config.modalities if m["name"] == "spectra"), "name": "sdss_spectra", "source": "sdss", "record_keys": ["observed"], "token_ids": None}
    pipe = _pipe_with(tiny_config, modalities=[*tiny_config.modalities, hsc_mod, south_mod, sdss_mod])

    # HSC finite flux & pixel scale check + grad
    flux_hsc = torch.ones(1, 8, 8, requires_grad=True)
    img_hsc = {"flux": flux_hsc, "band": ["hsc-g"]}
    for scale in ([1.0], [0.168, 0.168]):
        with pytest.raises(ValueError, match="pixel scale"):
            pipe.nll({"cutout": {**img_hsc, "scale": scale}}, targets=["hsc_g"])
    with pytest.raises(ValueError, match="finite"):
        pipe.nll({"cutout": {**img_hsc, "flux": torch.full_like(flux_hsc, torch.nan)}}, targets=["hsc_g"])
    calibrated, = pipe.encode({"cutout": {**img_hsc, "scale": [0.168]}}, "hsc_g", grad=True)
    decoded, = pipe.encode({"cutout": img_hsc}, "hsc_g")
    torch.testing.assert_close(decoded["z"], calibrated["z"])
    calibrated["z"].sum().backward()
    assert flux_hsc.grad is not None and flux_hsc.grad.abs().sum() > 0

    # Legacy South partial tensor + NaN/inf fill + explicit mask + grad
    flux_s = np.random.default_rng(7).normal(0, 0.01, (4, 160, 160)).astype(np.float32)
    flux_s[1, 80, 80:83] = [np.nan, np.inf, -np.inf]
    expected_s, = pipe.encode({"object_id": "S", "south_cutout": decode_legacy_south_image({"flux": flux_s, "band": [f"des-{b}" for b in "griz"]})}, "legacy_south_r")
    red = torch.tensor(flux_s[1:2], requires_grad=True)
    local_s, = pipe.encode({"object_id": "S", "south_cutout": {"flux": red, "band": ["des-r"], "fill_mask": torch.zeros_like(red, dtype=torch.bool)}}, "legacy_south_r", grad=True)
    torch.testing.assert_close(local_s["z"], expected_s["z"])
    local_s["z"].sum().backward()
    assert red.grad is not None and torch.isfinite(red.grad).all() and red.grad.abs().sum() > 0
    assert not red[0, 80, 80:83].isfinite().any()

    # Padded SDSS tensor alignment, decode grid requirement, grad, and malformed NaN/null checks
    lam = (4000 * 10 ** (np.arange(64) * 1e-4)).astype(np.float32)
    flux_sdss = torch.linspace(1, 2, 66, requires_grad=True)
    spec = {"lambda": torch.tensor([-1, *lam, 0]), "flux": flux_sdss, "mask": [False] * 66, "ivar": list(range(66))}
    encoded, = pipe.encode({"observed": spec}, modality="sdss_spectra", grad=True)
    torch.testing.assert_close(encoded["meta"]["lambda"], torch.from_numpy(lam))
    for pos in (None, encoded["positions"]):
        with pytest.raises(ValueError, match="SDSS.*lambda"):
            pipe.decode(encoded["z"], "sdss_spectra", positions=pos)
        torch.testing.assert_close(pipe.decode(encoded["z"], "sdss_spectra", positions=pos, meta=encoded["meta"]), flux_sdss[1:-1])
    encoded["z"].sum().backward()
    assert flux_sdss.grad is not None and flux_sdss.grad[1:-1].abs().sum() > 0 and flux_sdss.grad[0] == flux_sdss.grad[-1] == 0
    np.testing.assert_array_equal(load_records({"observed": spec}, config=pipe.config)[0]["observed"]["ivar"], np.arange(1, 65))
    with pytest.raises(ValueError, match="aligned"):
        load_records({"observed": {**spec, "mask": [False]}}, config=pipe.config)
    with pytest.raises(ValueError, match="aligned"):
        load_records({"observed": {"flux": None, "lambda": [4000.0], "mask": [False]}}, config=pipe.config)
    spec["lambda"][1] = torch.nan
    with pytest.raises(NotImplementedError, match="SDSS"):
        pipe.encode({"observed": spec}, modality="sdss_spectra")

    # Unused bad HSC, SDSS, and scalar columns are skipped both in-memory and in Parquet
    mixed = {
        "object_id": "g0",
        "image": {"flux": np.full((1, 8, 8), 0.1, dtype=np.float32), "band": ["des-g"]},
        "cutout": {"flux": np.full((1, 8, 8), np.nan, dtype=np.float32), "band": ["hsc-g"]},
        "observed": {"flux": None, "lambda": [4000.0], "mask": [False]},
        "ebv": "N/A",
    }
    pq_path = save_records_parquet([mixed], tmp_path / "mixed.parquet")
    read_cols: list[list[str]] = []
    orig_iter = pq.ParquetFile.iter_batches
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", lambda self, *a, columns=None, **kw: (read_cols.append(list(columns or ())), orig_iter(self, *a, columns=columns, **kw))[1])
    for source in ([mixed], pq_path):
        assert np.isfinite(pipe.nll(source, targets=["legacy_north_g"], given=[])["rows"][0]["nll_total"])
        assert len(pipe.predict(source, targets=["Z"], given=["legacy_north_g"], n_mc=8)["rows"]) == 1
        assert pipe.embed(source, given=["legacy_north_g"])["embeddings"].shape[0] == 1
        assert len(pipe.encode(source, modality="legacy_north_g")) == 1
        assert "g0" in pipe.generate(source, targets=["Z"], given=["legacy_north_g"], argmax=True)["samples"]
    assert read_cols and all("cutout" not in c and "observed" not in c for c in read_cols)
    with pytest.raises(ValueError, match="aligned"):
        pipe.nll([mixed], targets=["sdss_spectra"], given=[])


# ---------------------------------------------------------------------------
# 1. nll
# ---------------------------------------------------------------------------


def test_nll_matches_model_forward_and_supports_per_token(pipeline, tiny_model, tiny_config, full_record):
    targets = ["legacy_north_g", "spectra"]
    res = pipeline.nll([full_record], targets=targets, per_token=True)
    row = res["rows"][0]
    seq = ObjectSequencer(tiny_config).build(full_record, modality_order=targets, include_scalars=False, only_modalities=targets)
    with torch.no_grad():
        direct = tiny_model(**PackedCollator(tiny_config, seq_len=len(seq))([seq]), compute_loss=True)
    for m in targets:
        assert np.isclose(row[f"nll_{m}"], direct.modality_losses[m].item(), atol=1e-4)

    pt = res["per_token"][full_record["object_id"]]
    assert pt["legacy_north_g"]["map_2d"].shape == (12, 12)
    assert np.isclose(pt["legacy_north_g"]["token_nll"].sum(), row["nll_sum_legacy_north_g"], atol=1e-3)
    assert pt["spectra"]["lambda_patch"].min() >= 3600.0 and pt["spectra"]["lambda_patch"].max() <= 9825.0
    assert np.isclose(row["nll_total"], row["nll_sum_legacy_north_g"] + row["nll_sum_spectra"], atol=1e-3)


def test_nll_mixed_precision_fp16_bf16_and_full_spectrum_dimensions(tiny_config, full_record, saved_checkpoint):
    # from_pretrained(dtype=bfloat16) keeps RoPE inv_freq in float32
    loaded_bf = AstroPTPipeline.from_pretrained(saved_checkpoint, device="cpu", dtype=torch.bfloat16)
    assert loaded_bf.dtype == torch.bfloat16
    assert loaded_bf.model.model.rotary_emb.inv_freq.dtype == torch.float32

    # fp16 narrow Gaussian (no overflow) for scalar and patch
    pipe16 = AstroPTPipeline(AstroPT3Model(tiny_config).half())
    band = "legacy_north_g"
    for name in ("Z", band):
        _pin_gmm_head(pipe16.model, name, mean=0.0, log_sigma=-7.0)
    with torch.no_grad():
        pipe16.model.flows[band].get_parameter("blocks.0.out_proj.bias").chunk(2)[0].fill_(0.125)
    rec16 = {"Z": 0.0, "ZWARN": 0, "image": {"flux": torch.zeros(1, 8, 8), "band": ["des-g"], "fill_mask": torch.zeros(1, 8, 8, dtype=torch.bool)}}
    row16 = pipe16.nll(rec16, targets=["Z", band], seq_len=7)["rows"][0]
    nll_at_mean = 0.5 * np.log(2 * np.pi) - 7
    expected_band = 64 * nll_at_mean - 32 * np.tanh(0.125)
    assert row16["nll_Z"] == pytest.approx(nll_at_mean) and row16[f"nll_{band}"] == pytest.approx(expected_band)
    seq16 = ObjectSequencer(tiny_config).build(rec16, modality_order=["Z", band], only_modalities=["Z", band])
    batch16 = PackedCollator(tiny_config, seq_len=len(seq16))([seq16])
    batch16["modality_values"] = {k: v.half() for k, v in batch16["modality_values"].items()}
    with torch.no_grad():
        direct16 = pipe16.model(**batch16, compute_loss=True)
    assert direct16.modality_losses["Z"].item() == pytest.approx(nll_at_mean)
    assert direct16.modality_losses[band].item() == pytest.approx(expected_band)

    # bf16 preserves float32 observations
    model_bf = AstroPT3Model(tiny_config).bfloat16().eval()
    pipe_bf = AstroPTPipeline(model_bf)
    for name in ("ebv", band):
        _pin_gmm_head(model_bf, name, mean=1.0, log_sigma=-7.0)
    rec_bf = {"ebv": 0.1003, "image": {"flux": torch.full((1, 8, 8), tiny_config.image_norm_divisor * np.sinh(1.003)), "band": ["des-g"]}}
    expected_bf = 0.5 * np.log(2 * np.pi) - 7 + 0.5 * (0.003 * np.exp(7)) ** 2
    row_bf = pipe_bf.nll(rec_bf, targets=["ebv", band])["rows"][0]
    assert row_bf["nll_ebv"] == pytest.approx(expected_bf, abs=1e-3)
    assert row_bf[f"nll_per_dim_{band}"] == pytest.approx(expected_bf, abs=1e-3)
    seq_bf = pipe_bf.sequencer.build(rec_bf, only_modalities=["ebv", band])
    batch_bf = PackedCollator(tiny_config, seq_len=len(seq_bf))([seq_bf])
    with torch.no_grad():
        direct_bf = model_bf(**batch_bf)
    assert direct_bf.modality_losses["ebv"].item() == pytest.approx(expected_bf, abs=1e-3)
    assert direct_bf.modality_losses[band].item() / 64 == pytest.approx(expected_bf, abs=1e-3)
    from astropt3.eval import val_loss

    eval_bf = val_loss.evaluate(model_bf, batches=[batch_bf])["modality_losses"]
    assert eval_bf["ebv"] == pytest.approx(expected_bf, abs=1e-3)
    assert eval_bf[band] / 64 == pytest.approx(expected_bf, abs=1e-3)
    enc_bf, = pipe_bf.encode(rec_bf, band)
    torch.testing.assert_close(pipe_bf.decode(enc_bf["z"], band), rec_bf["image"]["flux"])

    # Scores all normalized spectrum dimensions including masked bins and tail padding
    model_sp = AstroPT3Model(tiny_config)
    _pin_gmm_head(model_sp, "spectra", mean=0.0, log_sigma=0.0)
    pipe_sp = AstroPTPipeline(model_sp)
    mask = full_record["spectrum"]["mask"].copy()
    mask[:64] = True
    rec_sp = {**full_record, "spectrum": {**full_record["spectrum"], "mask": mask}}
    tokens = pipe_sp.sequencer.build(rec_sp, only_modalities=["spectra"]).values["spectra"]
    assert tokens.numel() > len(mask)
    expected_sp = 0.5 * (tokens.square() + np.log(2 * np.pi)).sum(dim=1)
    actual_sp = pipe_sp.nll([rec_sp], targets=["spectra"], given=[], per_token=True)["per_token"][rec_sp["object_id"]]["spectra"]["token_nll"]
    np.testing.assert_allclose(actual_sp, expected_sp.numpy(), rtol=1e-6)


def test_nll_multi_row_packing_pmi_overrides_and_sibling_gates(pipeline, tiny_config, full_record, image_only_record):
    rec2 = make_record(5, image_only_fraction=0.0)
    batched = pipeline.nll([full_record, rec2], targets=["spectra"], given=["legacy_north_g"], seq_len=300, batch_size=2)
    single_0 = pipeline.nll([full_record], targets=["spectra"], given=["legacy_north_g"])
    single_1 = pipeline.nll([rec2], targets=["spectra"], given=["legacy_north_g"])
    assert np.isclose(batched["rows"][0]["nll_total"], single_0["rows"][0]["nll_total"], atol=1e-4)
    assert np.isclose(batched["rows"][1]["nll_total"], single_1["rows"][0]["nll_total"], atol=1e-4)
    assert pipeline.nll([full_record], targets=["spectra"], given=[])["rows"][0]["nll_total"] != single_0["rows"][0]["nll_total"]

    hyp_a = pipeline.nll([image_only_record], targets=["legacy_north_g"], overrides={"Z": 0.2})
    hyp_b = pipeline.nll([image_only_record], targets=["legacy_north_g"], overrides={"Z": 1.4})
    assert np.isfinite(hyp_a["rows"][0]["nll_total"]) and hyp_a["rows"][0]["nll_total"] != hyp_b["rows"][0]["nll_total"]

    # Shared quality flag reset by override must not unlock a bad sibling scalar
    sdss_scalars = [
        {"name": "sdss_Z", "family": "scalar", "source": "sdss", "record_keys": ["sdss_Z"], "input_size": 1, "patch_size": 1, "pos_type": "index", "max_positions": 1},
        {"name": "sdss_vdisp", "family": "scalar", "source": "sdss", "record_keys": ["sdss_VDISP"], "input_size": 1, "patch_size": 1, "pos_type": "index", "max_positions": 1},
    ]
    pipe_sdss = _pipe_with(tiny_config, modalities=[*tiny_config.modalities, *sdss_scalars])
    assert "nll_sdss_vdisp" not in pipe_sdss.nll([{**image_only_record, "sdss_Z": 0.5, "sdss_VDISP": 200.0, "sdss_ZWARNING": 4.0}], overrides={"sdss_Z": 0.3})["rows"][0]
    assert "nll_sdss_vdisp" not in pipe_sdss.nll([{**image_only_record, "sdss_Z": 0.5, "sdss_VDISP": 200.0}], overrides={"sdss_Z": 0.3})["rows"][0]
    assert "nll_sdss_vdisp" in pipe_sdss.nll([{**image_only_record, "sdss_Z": 0.5, "sdss_VDISP": 200.0, "sdss_ZWARNING": 0.0}], overrides={"sdss_Z": 0.3})["rows"][0]


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("name,keys,physical", [("Z", ["Z"], 0.4), ("photometry", ["flux_g", "flux_r", "flux_z"], [0.1, 0.2, 0.3])])
def test_nll_physical_scalar_gradients(pipeline, override, name, keys, physical):
    def score(value):
        rec = {} if override else dict(zip(keys, value.reshape(-1), strict=True), ZWARN=0)
        return pipeline.nll(rec, targets=[name], overrides={name: value} if override else None, seq_len=4, grad=True)["loss"]

    assert torch.autograd.gradcheck(score, torch.tensor(physical, dtype=torch.float64, requires_grad=True), eps=1e-3, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("name,value,message", [
    ("Z", torch.tensor(-1.0), "valid range"),
    ("photometry", torch.tensor([1.0, float("nan"), 2.0]), "valid range"),
    ("photometry", torch.ones(2), "needs 3 values"),
    ("photometry", torch.ones(3, 1), "needs 3 values"),
])
def test_nll_rejects_invalid_tensor_overrides(pipeline, name, value, message):
    with pytest.raises(ValueError, match=message):
        pipeline.nll({}, targets=[name], overrides={name: value})


@pytest.mark.parametrize("outer_grad_enabled", [True, False])
def test_grad_attribution_honors_outer_grad_mode_across_primitives(tiny_config, full_record, outer_grad_enabled):
    pipe = _pipe_with(tiny_config, modalities=[*tiny_config.modalities, LEGACY_SOUTH_MODALITIES[0]])
    oid = full_record["object_id"]

    # nll (image + spectrum)
    img_flux = torch.tensor(full_record["image"]["flux"], dtype=torch.float32, requires_grad=True)
    spec_flux = torch.tensor(full_record["spectrum"]["flux"], dtype=torch.float32, requires_grad=True)
    rec = {**full_record, "image": {**full_record["image"], "flux": img_flux}, "spectrum": {**full_record["spectrum"], "flux": spec_flux}}
    with torch.set_grad_enabled(outer_grad_enabled):
        res = pipe.nll([rec], targets=["spectra"], given=["legacy_north_g"], grad=True)
        assert torch.is_grad_enabled() == outer_grad_enabled
    res["loss"].backward()
    assert img_flux.grad is not None and torch.isfinite(img_flux.grad).all() and img_flux.grad[0].abs().sum() > 0
    assert spec_flux.grad is not None and torch.isfinite(spec_flux.grad).all() and spec_flux.grad.abs().sum() > 0

    # Zero-shot predict (including Legacy South NaN replacement inside load_records)
    south_flux = torch.full((1, 8, 8), 0.1, dtype=torch.float32)
    south_flux[0, 0, 0] = float("nan")
    south_flux.requires_grad_(True)
    with torch.set_grad_enabled(outer_grad_enabled):
        pred = pipe.predict([{"object_id": oid, "legacy_south_image": {"flux": south_flux, "band": ["des-g"]}}], targets=["Z"], given=["legacy_south_g"], n_mc=8, grad=True)
        assert torch.is_grad_enabled() == outer_grad_enabled
    pred["tensors"][oid]["Z"]["mean_norm"].sum().backward()
    assert south_flux.grad is not None and torch.isfinite(south_flux.grad).all() and south_flux.grad.abs().sum() > 0

    # Teacher-forced predict (image + spectrum)
    tf_img = torch.tensor(full_record["image"]["flux"], dtype=torch.float32, requires_grad=True)
    tf_spec = torch.tensor(full_record["spectrum"]["flux"], dtype=torch.float32, requires_grad=True)
    tf_rec = {**full_record, "image": {**full_record["image"], "flux": tf_img}, "spectrum": {**full_record["spectrum"], "flux": tf_spec}}
    with torch.set_grad_enabled(outer_grad_enabled):
        tf = pipe.predict([tf_rec], targets=["legacy_north_g", "spectra"], given=[], teacher_forced=True, grad=True)
        assert torch.is_grad_enabled() == outer_grad_enabled
    (tf["tensors"][oid]["legacy_north_g"]["residual"].square().mean() + tf["tensors"][oid]["spectra"]["residual"].square().mean()).backward()
    assert tf_img.grad is not None and torch.isfinite(tf_img.grad).all() and tf_img.grad[0].abs().sum() > 0
    assert tf_spec.grad is not None and torch.isfinite(tf_spec.grad).all() and tf_spec.grad.abs().sum() > 0

    # Flow encode and decode
    enc_flux = torch.tensor(full_record["image"]["flux"], dtype=torch.float32, requires_grad=True)
    with torch.set_grad_enabled(outer_grad_enabled):
        enc, = pipe.encode([{**full_record, "image": {**full_record["image"], "flux": enc_flux}}], modality="legacy_north_g", grad=True)
        assert torch.is_grad_enabled() == outer_grad_enabled
    enc["z"].sum().backward()
    assert enc_flux.grad is not None and enc_flux.grad[0].abs().sum() > 0

    z_in = enc["z"].detach().requires_grad_(True)
    with torch.set_grad_enabled(outer_grad_enabled):
        dec = pipe.decode(z_in, modality="legacy_north_g", meta=enc["meta"], grad=True)
        assert torch.is_grad_enabled() == outer_grad_enabled
    dec.sum().backward()
    assert z_in.grad is not None and z_in.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# 2. predict & categorical scalars
# ---------------------------------------------------------------------------


def test_predict_zero_shot_teacher_forced_and_highest_weight_center(pipeline, image_only_record, full_record):
    summary = _summarize_gmm_scalar("Z", torch.tensor([0.2, 0.8]).log(), torch.tensor([[0.0], [0.5]]), torch.tensor([[0.01], [1.0]]).log(), n_mc=128, seed=0)
    np.testing.assert_allclose(summary["component_centers_phys"], [0, np.expm1(0.5)])
    assert summary["highest_weight_component_center"] == summary["component_centers_phys"][1]
    assert summary["n_modes"] == 2 and summary["multimodal"]

    assert "Z" not in image_only_record
    oid = image_only_record["object_id"]
    res_both = pipeline.predict([image_only_record], targets=["Z", "photometry"], given=["legacy_north_g", "legacy_north_r"], n_mc=256, seed=7)
    res_z = pipeline.predict([image_only_record], targets=["Z"], given=["legacy_north_g", "legacy_north_r"], n_mc=256, seed=7)
    z_both = res_both["predictions"][oid]["Z"]
    assert np.isclose(z_both["median"], res_z["predictions"][oid]["Z"]["median"], atol=1e-5)
    assert z_both["q16"] <= z_both["median"] <= z_both["q84"] and z_both["std"] >= 0.0
    assert np.isclose(sum(z_both["weights"]), 1.0, atol=1e-5) and isinstance(z_both["multimodal"], bool) and z_both["n_modes"] >= 1
    assert res_both["predictions"][oid]["photometry"]["dim"] == 3 and len(res_both["predictions"][oid]["photometry"]["median"]) == 3
    assert np.isfinite(pipeline.predict([image_only_record], targets=["Z"], given=[], n_mc=128)["predictions"][oid]["Z"]["median"])
    with pytest.raises(ValueError, match="teacher_forced=True"):
        pipeline.predict([image_only_record], targets=["legacy_north_g"])

    recon = pipeline.predict([full_record], targets=["legacy_north_g", "spectra"], given=[], teacher_forced=True)["reconstructed"][full_record["object_id"]]
    assert recon["legacy_north_g"]["predicted"].shape == (1, 96, 96)
    assert np.allclose(recon["legacy_north_g"]["residual"], recon["legacy_north_g"]["observed"] - recon["legacy_north_g"]["predicted"])
    assert recon["spectra"]["predicted"].shape == (DESI_LAMBDA_BINS,)
    assert np.allclose(recon["spectra"]["residual"], recon["spectra"]["observed"] - recon["spectra"]["predicted"])

    # Mixed teacher_forced patch + scalar targets keep scalar predictions absent-safe and order-invariant
    mixed_absent = pipeline.predict([image_only_record], targets=["legacy_north_g", "Z"], given=[], teacher_forced=True, n_mc=64, seed=3)
    assert "Z" in mixed_absent["predictions"][oid] and "legacy_north_g" in mixed_absent["reconstructed"][oid]
    z_only = pipeline.predict([full_record], targets=["Z"], given=[], n_mc=64, seed=3)["predictions"][full_record["object_id"]]["Z"]
    mixed_a = pipeline.predict([full_record], targets=["legacy_north_g", "Z"], given=[], teacher_forced=True, n_mc=64, seed=3)["predictions"][full_record["object_id"]]["Z"]
    mixed_b = pipeline.predict([full_record], targets=["Z", "legacy_north_g"], given=[], teacher_forced=True, n_mc=64, seed=3)["predictions"][full_record["object_id"]]["Z"]
    assert mixed_a == mixed_b == z_only


def test_categorical_scalar_predict_nll_and_generate(tiny_config, image_only_record):
    label = {"name": "review_class", "family": "scalar", "source": "legacy", "record_keys": ["review_class"], "input_size": 4, "categories": 4, "patch_size": 1, "pos_type": "index", "max_positions": 1}
    pipe = _pipe_with(tiny_config, modalities=[*tiny_config.modalities, label])
    oid = image_only_record["object_id"]

    cat = pipe.predict([image_only_record], targets=["review_class"], given=["legacy_north_g"])["predictions"][oid]["review_class"]
    assert cat["kind"] == "categorical" and 0 <= cat["pred_class"] < 4 and np.isclose(sum(cat["probs"]), 1.0, atol=1e-5) and cat["entropy"] >= 0.0

    probs = pipe.predict({}, targets=["review_class"])["predictions"]["obj_0"]["review_class"]["probs"]
    assert pipe.nll({"review_class": 2}, targets=["review_class"])["rows"][0]["nll_review_class"] == pytest.approx(-np.log(probs[2]))
    for invalid in (-1, 4, 1.5):
        with pytest.raises(ValueError, match="missing required modalities"):
            pipe.nll({"review_class": invalid}, targets=["review_class"])

    vals = pipe.generate([image_only_record], targets=["review_class"], given=["legacy_north_g"], n=4, seed=2)["samples"][oid]["review_class"]["values"]
    assert vals.shape == (4,) and vals.dtype == np.int64 and ((vals >= 0) & (vals < 4)).all()


# ---------------------------------------------------------------------------
# 3. generate, 4. embed, 5. encode/decode & general pipeline contracts
# ---------------------------------------------------------------------------


def test_generate_absent_targets_counterfactuals_partial_cube_and_sdss_grids(pipeline, tiny_config, image_only_record, full_record):
    oid = image_only_record["object_id"]
    sp = pipeline.generate([image_only_record], targets=["spectra"], given=["legacy_north_g"], n=2, temperature=0.8, seed=11)["samples"][oid]["spectra"]
    assert sp["values"].shape == (2, DESI_LAMBDA_BINS) and sp["lambda"].shape == (DESI_LAMBDA_BINS,) and "truth" not in sp and np.isfinite(sp["values"]).all()

    # Observed truth returned without leaking into conditioning
    with_truth = pipeline.generate([{**image_only_record, "spectrum": full_record["spectrum"]}], targets=["spectra"], given=["legacy_north_g"], n=2, temperature=0.8, seed=11)["samples"][oid]["spectra"]
    assert with_truth["truth"].shape == (DESI_LAMBDA_BINS,)
    np.testing.assert_array_equal(sp["values"], with_truth["values"])

    # Pure counterfactual & joint scalars
    cf = pipeline.generate([{"object_id": "cf_0"}], targets=["legacy_north_g"], overrides={"Z": 0.75}, n=2, seed=3)
    assert cf["samples"]["cf_0"]["legacy_north_g"]["values"].shape == (2, 1, 96, 96) and cf["given"] == ["Z"]
    joint = pipeline.generate([image_only_record], targets=["Z", "photometry"], given=["legacy_north_g"], n=3, seed=5)
    assert len(joint["scalar_rows"]) == 3 and joint["samples"][oid]["Z"]["values"].shape == (3,) and joint["samples"][oid]["photometry"]["values"].shape == (3, 3)

    # Absent band from partial cube
    partial = {"image": {"band": full_record["image"]["band"][:1], "flux": full_record["image"]["flux"][:1]}}
    scores = pipeline.nll(partial)["rows"][0]
    assert "nll_legacy_north_g" in scores and "nll_legacy_north_r" not in scores
    target = pipeline.generate(partial, given=["legacy_north_g"], targets=["legacy_north_r"])["samples"]["obj_0"]["legacy_north_r"]
    assert target["bands"] == ["des-r"] and "truth" not in target

    # Default SDSS grid & explicit wavelength_grids override
    sdss_mod = {**next(m for m in tiny_config.modalities if m["name"] == "spectra"), "source": "sdss", "record_keys": ["spectrum_sdss"]}
    pipe_sdss = _pipe_with(tiny_config, modalities=[*tiny_config.modalities[:3], sdss_mod])
    default_sp = pipe_sdss.generate([image_only_record], targets=["spectra"], given=["legacy_north_g"], n=1, argmax=True)["samples"][oid]["spectra"]
    assert default_sp["values"].shape == (1, 3840) and default_sp["lambda"].shape == (3840,)

    lam_existing = (4000.0 * 10 ** (np.arange(128) * 1e-4)).astype(np.float32)
    lam_custom = (5000.0 * 10 ** (np.arange(64) * 1e-4)).astype(np.float32)
    rec = {**image_only_record, "spectrum_sdss": {"flux": np.ones(128, dtype=np.float32), "lambda": torch.tensor(lam_existing, requires_grad=True), "mask": np.zeros(128, dtype=bool)}}
    obs_sp = pipe_sdss.generate([rec], targets=["spectra"], argmax=True)["samples"][oid]["spectra"]
    np.testing.assert_array_equal(obs_sp["lambda"], lam_existing)
    custom_sp = pipe_sdss.generate([rec], targets=["spectra"], given=["legacy_north_g"], wavelength_grids={"spectra": lam_custom}, n=1, argmax=True)["samples"][oid]["spectra"]
    assert custom_sp["values"].shape == (1, 64) and "truth" not in custom_sp
    np.testing.assert_allclose(custom_sp["lambda"], lam_custom)
    with pytest.raises(ValueError, match="not a spectrum"):
        pipe_sdss.generate([rec], targets=["spectra"], given=["legacy_north_g"], wavelength_grids={"legacy_north_g": lam_custom})
    with pytest.raises(ValueError, match="not in targets"):
        pipe_sdss.generate([rec], targets=["legacy_north_g"], wavelength_grids={"spectra": lam_custom})


def test_embed_parity_scalar_exclusion_and_one_layer_query(pipeline, tiny_model, tiny_config, full_record, image_only_record):
    res = pipeline.embed([full_record, image_only_record], given=["legacy_north_g"], modality="legacy_north_g", layer="middle", pool="mean")
    seqs = [ObjectSequencer(tiny_config).build(r, modality_order=["legacy_north_g"], include_scalars=False, only_modalities=["legacy_north_g"]) for r in (full_record, image_only_record)]
    assert np.allclose(res["embeddings"], embed_objects(tiny_model, tiny_config, seqs, pool_modality="legacy_north_g"), atol=1e-4)

    no_scalars = {k: v for k, v in full_record.items() if k not in ("Z", "ebv", "flux_g", "flux_r", "flux_z")}
    assert np.allclose(pipeline.embed([full_record], modality="legacy_north_g")["embeddings"], pipeline.embed([no_scalars], modality="legacy_north_g")["embeddings"], atol=1e-5)

    with pytest.raises(ValueError, match="include_scalars"):
        pipeline.embed([full_record], given=["Z"])
    with pytest.raises(ValueError, match="include_scalars"):
        pipeline.embed([full_record], overrides={"Z": 0.3})
    assert len(pipeline.embed([full_record], given=["Z"], include_scalars=True)["rows"]) == 1
    with pytest.raises(ValueError, match="query_modality"):
        pipeline.embed([full_record], given=["spectra"], query_modality="spectra")
    without_spec = {k: v for k, v in full_record.items() if k != "spectrum"}
    np.testing.assert_array_equal(pipeline.embed([full_record], query_modality="spectra")["embeddings"], pipeline.embed([without_spec], query_modality="spectra")["embeddings"])

    q = pipeline.embed([image_only_record], given=["legacy_north_g"], query_modality="spectra", layer="last")
    assert q["embeddings"].shape == (1, tiny_config.hidden_size) and q["layer_index"] == tiny_config.num_hidden_layers
    toks = pipeline.embed([image_only_record], given=["legacy_north_g"], pool=None)
    assert isinstance(toks["embeddings"], list) and toks["embeddings"][0].shape == (144, tiny_config.hidden_size)

    # One-layer checkpoint uses contextual layer 1 (not raw embeddings at 0)
    pipe_1l = _pipe_with(tiny_config, num_hidden_layers=1, layer_types=tiny_config.layer_types[:1])
    embs = [
        pipe_1l.embed({"image": {"band": ["des-g"], "flux": np.full((1, 8, 8), sig, dtype=np.float32)}}, given=["legacy_north_g"], query_modality="spectra")
        for sig in (0.001, 0.01)
    ]
    assert embs[0]["layer_index"] == 1 and not np.array_equal(embs[0]["embeddings"], embs[1]["embeddings"])

    # CPU embed copies slices so earlier batch hidden states are freed and no views are retained
    import gc, weakref

    for kwargs in ({"query_modality": "spectra"}, {"modality": "legacy_north_g", "pool": "last"}, {"modality": "legacy_north_g", "pool": None}):
        refs: list[weakref.ref] = []
        first_freed = False
        orig_fwd = pipe_1l.model.forward

        def spy_forward(*a, _orig=orig_fwd, _refs=refs, **kw):
            nonlocal first_freed
            if len(_refs) >= 2:
                gc.collect()
                first_freed = _refs[0]() is None
            out = _orig(*a, **kw)
            _refs.append(weakref.ref(out.hidden_states[-1]))
            return out

        seen_bases: list[object] = []
        orig_asarray = np.asarray
        is_unpooled = "pool" in kwargs and kwargs["pool"] is None
        pipe_1l.model.forward = spy_forward
        if not is_unpooled:
            import astropt3.infer as infer_mod

            def spy_asarray(obj, *a, _orig=orig_asarray, _bases=seen_bases, **kw):
                if isinstance(obj, list) and obj and isinstance(obj[0], np.ndarray):
                    _bases.extend(arr.base for arr in obj)
                return _orig(obj, *a, **kw)

            infer_mod.np.asarray = spy_asarray  # type: ignore[assignment]
        try:
            recs = [image_only_record, {**image_only_record, "object_id": "d1"}, {**image_only_record, "object_id": "d2"}]
            out = pipe_1l.embed(recs, given=["legacy_north_g"], batch_size=1, **kwargs)
        finally:
            pipe_1l.model.forward = orig_fwd
            if not is_unpooled:
                infer_mod.np.asarray = orig_asarray  # type: ignore[assignment]
        gc.collect()
        assert len(refs) == 3 and first_freed and all(r() is None for r in refs)
        if is_unpooled:
            assert all(arr.base is None for arr in out["embeddings"])
        else:
            assert len(seen_bases) == 3 and all(base is None for base in seen_bases)


def test_encode_decode_roundtrip_batched_positions_and_rectangular_images(pipeline, tiny_config, full_record):
    rec_b = make_record(7, image_only_fraction=0.0)
    enc = pipeline.encode([full_record, rec_b], modality="legacy_north_g")
    assert enc[0]["z"].shape == (144, 64) and enc[0]["logdet"].shape == (144,)
    dec = pipeline.decode(enc[0]["z"], modality="legacy_north_g", positions=enc[0]["positions"], meta=enc[0]["meta"])
    assert np.allclose(dec.cpu().numpy(), full_record["image"]["flux"][0:1, 28:124, 28:124], atol=1e-4)
    assert torch.isfinite(pipeline.decode(0.5 * (enc[0]["z"] + enc[1]["z"]), modality="legacy_north_g", positions=enc[0]["positions"], meta=enc[0]["meta"])).all()

    enc_s, = pipeline.encode([full_record], modality="spectra")
    dec_s = pipeline.decode(enc_s["z"], modality="spectra", positions=enc_s["positions"], meta=enc_s["meta"])
    assert dec_s.shape == (DESI_LAMBDA_BINS,) and np.allclose(dec_s.cpu().numpy(), full_record["spectrum"]["flux"], atol=1e-3)
    torch.testing.assert_close(pipeline.decode(enc_s["z"], modality="spectra", meta={"lambda": None}), pipeline.decode(enc_s["z"], modality="spectra"))

    # Batched positions for both image and spectrum + bad shape rejection
    for mod in ("legacy_north_g", "spectra"):
        pair = pipeline.encode([full_record, {**full_record, "object_id": "copy"}], modality=mod)
        z_b, pos_b = torch.stack([e["z"] for e in pair]), torch.stack([e["positions"] for e in pair])
        dec_b = pipeline.decode(z_b, modality=mod, positions=pos_b, meta=pair[0]["meta"])
        dec_1 = pipeline.decode(pair[0]["z"], modality=mod, positions=pair[0]["positions"], meta=pair[0]["meta"])
        torch.testing.assert_close(dec_b[0], dec_1)
        torch.testing.assert_close(dec_b[1], dec_1)
        with pytest.raises(ValueError, match="expected positions shaped"):
            pipeline.decode(z_b, modality=mod, positions=pos_b[:1], meta=pair[0]["meta"])

    with pytest.raises(ValueError, match="no JetFormerFlow"):
        pipeline.encode([full_record], modality="Z")

    # Conflicting spectrum positions vs meta['lambda'] are rejected; batched [B, L] SDSS grids decode per object
    sdss_mod = {**next(m for m in tiny_config.modalities if m["name"] == "spectra"), "source": "sdss", "record_keys": ["spectrum_sdss"]}
    pipe_sdss = _pipe_with(tiny_config, modalities=[sdss_mod])
    lam_4k = (4000.0 * 10 ** (np.arange(128) * 1e-4)).astype(np.float32)
    lam_5k = (5000.0 * 10 ** (np.arange(128) * 1e-4)).astype(np.float32)
    lam_8k = (8000.0 * 10 ** (np.arange(128) * 1e-4)).astype(np.float32)
    enc_4k, enc_5k = pipe_sdss.encode(
        [
            {"object_id": "s4", "spectrum_sdss": {"flux": np.ones(128, dtype=np.float32), "lambda": lam_4k, "mask": np.zeros(128, dtype=bool)}},
            {"object_id": "s5", "spectrum_sdss": {"flux": np.ones(128, dtype=np.float32), "lambda": lam_5k, "mask": np.zeros(128, dtype=bool)}},
        ],
        "spectra",
    )
    with pytest.raises(ValueError, match="positions do not match"):
        pipe_sdss.decode(enc_4k["z"], "spectra", positions=enc_4k["positions"], meta={"lambda": lam_8k})
    z_sdss = torch.stack([enc_4k["z"], enc_5k["z"]])
    pos_sdss = torch.stack([enc_4k["positions"], enc_5k["positions"]])
    with pytest.raises(ValueError, match="positions do not match"):
        pipe_sdss.decode(z_sdss, "spectra", positions=pos_sdss, meta={"lambda": lam_4k})
    with pytest.raises(ValueError, match="1-D or batched"):
        pipe_sdss.decode(z_sdss, "spectra", meta={"lambda": lam_4k[None, :]})
    for pos_arg in (pos_sdss, None):
        dec_pair = pipe_sdss.decode(z_sdss, "spectra", positions=pos_arg, meta={"lambda": np.stack([lam_4k, lam_5k])})
        torch.testing.assert_close(dec_pair, torch.ones(2, 128), atol=1e-3, rtol=0)

    # Rectangular non-spiral image preserves shape across all primitives
    pipe_rect = _pipe_with(tiny_config, spiral=False)
    flux_r = torch.linspace(0.001, 0.01, 256).reshape(1, 8, 32)
    rec_r = {"image": {"band": ["des-g"], "flux": flux_r}}
    enc_r, = pipe_rect.encode(rec_r, "legacy_north_g")
    torch.testing.assert_close(pipe_rect.decode(enc_r["z"], "legacy_north_g", meta=enc_r["meta"]), flux_r)
    assert pipe_rect.nll(rec_r, targets=["legacy_north_g"], per_token=True)["per_token"]["obj_0"]["legacy_north_g"]["map_2d"].shape == (1, 4)
    assert pipe_rect.predict(rec_r, targets=["legacy_north_g"], teacher_forced=True)["reconstructed"]["obj_0"]["legacy_north_g"]["predicted"].shape == (1, 8, 32)
    assert pipe_rect.generate(rec_r, targets=["legacy_north_g"], argmax=True)["samples"]["obj_0"]["legacy_north_g"]["values"].shape == (1, 1, 8, 32)


def test_input_validation_and_trailing_padding_trim(monkeypatch, tiny_model, image_only_record):
    pipe = AstroPTPipeline(tiny_model)
    for bad in (-1, 0, True):
        with pytest.raises(ValueError, match="batch_size"):
            pipe.nll("nonexistent.parquet", batch_size=bad)
        with pytest.raises(ValueError, match="batch_size"):
            pipe.embed("nonexistent.parquet", batch_size=bad)
        with pytest.raises(ValueError, match="batch_size"):
            pipe.predict("nonexistent.parquet", targets=["Z"], batch_size=bad)
        with pytest.raises(ValueError, match="n_mc"):
            pipe.predict("nonexistent.parquet", targets=["Z"], n_mc=bad)
        with pytest.raises(ValueError, match="n must be"):
            pipe.generate("nonexistent.parquet", targets=["Z"], n=bad)
    for tf in (False, True):
        with pytest.raises(ValueError, match="overridden targets.*Z"):
            pipe.predict([image_only_record], targets=["Z"], given=["legacy_north_g"], overrides={"Z": 0.4}, teacher_forced=tf)
    with pytest.raises(ValueError, match="overridden targets.*Z"):
        pipe.generate({}, targets=["Z", "ebv"], overrides={"Z": 0.2})
    assert pipe.generate({}, targets=["ebv"], overrides={"Z": 0.2})["given"] == ["Z"]

    seen_widths: list[int] = []
    orig_forward = tiny_model.forward
    monkeypatch.setattr(tiny_model, "forward", lambda *a, **kw: (seen_widths.append(kw["input_ids"].shape[1]), orig_forward(*a, **kw))[1])
    pipe.nll([image_only_record], targets=["legacy_north_g"], seq_len=4096)
    pipe.predict([image_only_record], targets=["Z"], given=["legacy_north_g"], seq_len=4096, n_mc=16)
    pipe.embed([image_only_record], given=["legacy_north_g"], seq_len=4096)
    assert seen_widths == [147, 148, 147]


# ---------------------------------------------------------------------------
# GPU regression tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_cuda_desi_teacher_forced_and_decode(saved_checkpoint, spectrum_only_record):
    pipe = AstroPTPipeline.from_pretrained(saved_checkpoint, device="cuda", dtype=torch.float32)
    rec = spectrum_only_record
    recon = pipe.predict([rec], targets=["spectra"], given=[], teacher_forced=True, seq_len=128)["reconstructed"][rec["object_id"]]["spectra"]
    np.testing.assert_allclose(recon["observed"], rec["spectrum"]["flux"], atol=1e-3)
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
    rec = {**full_record, "image": {**full_record["image"], "flux": img_flux}, "spectrum": {**full_record["spectrum"], "flux": spec_flux}}
    pipe.nll([rec], targets=["spectra"], given=["legacy_north_g"], grad=True, seq_len=300)["loss"].backward()
    assert img_flux.grad is not None and img_flux.grad.is_cuda and torch.isfinite(img_flux.grad).all() and img_flux.grad[0].abs().sum() > 0
    assert spec_flux.grad is not None and spec_flux.grad.is_cuda and torch.isfinite(spec_flux.grad).all() and spec_flux.grad.abs().sum() > 0
