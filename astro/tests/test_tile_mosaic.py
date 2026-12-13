"""Tests for fsspec non-HF catalogs and Euclid MER / Roman FITS tile-mosaic streaming (#137)."""

from __future__ import annotations

import os
import threading
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from astropy.io import fits
from astropy.wcs import WCS
from legacy_fixture import make_record, nested_frame
from lsdb.loaders.dataframe.from_dataframe import from_dataframe

from astropt3 import AstroPT3Config, AstroPT3Model
from astropt3.configuration_astropt3 import DEFAULT_MODALITIES
from astropt3.data import catalog_stream as streaming
from astropt3.data import mosaic_io as mio
from astropt3.data import mosaic_stream as mstream
from astropt3.data import nanotron_loader as loader
from astropt3.data import tile_mosaic as tm
from astropt3.data.packing import ObjectSequencer
from astropt3.data.validation_panel import load_validation_panel

EUCLID_MODALITIES = [
    {"name": f"euclid_{band}", "family": "image", "source": "euclid", "record_keys": ["euclid_image"],
     "band": f"euclid-{band}", "input_size": 64, "patch_size": 8, "max_positions": 144}
    for band in ("vis", "y", "j", "h")
]
ROMAN = {"name": "roman_f158", "family": "image", "source": "roman", "record_keys": ["roman_image"],
         "band": "roman-f158", "input_size": 64, "patch_size": 8, "max_positions": 144}
EBV = {"name": "ebv", "family": "scalar", "source": "euclid", "record_keys": ["ebv"],
       "input_size": 1, "patch_size": 1, "max_positions": 1}


def _write_hats(root, name, frame):
    path = root / name
    from_dataframe(frame, catalog_name=name, lowest_order=5, margin_threshold=None).write_catalog(
        path, as_collection=False, progress_bar=False, should_write_skymap=False
    )
    return str(path)


def _euclid_spec(root, *, draw_size, **options):
    return {
        "anchors": [{
            "name": "euclid", "draw_weight": 1, "repo": str(root / "euclid"),
            "decoder": "euclid_mer_mosaic", "record_key": "euclid_image",
            "mosaic": {"root": str(root / "mer"), "ring_tiles": 1, "draw_size": draw_size, **options},
        }],
        "catalogs": [],
    }


def _local_stream(root, df, *, draw_size, validation=None, **options):
    spec = _euclid_spec(root, draw_size=draw_size, **options)
    path = _write_hats(root, "euclid", df)
    if validation is not None:
        spec["split"] = "validation"
        _use_local_sky(validation, path)
    modalities = list(EUCLID_MODALITIES)
    if "ebv_val" in df:
        spec["anchors"][0]["scalar_columns"] = {"ebv": "ebv_val"}
        modalities.append(EBV)
    return streaming.CatalogStream(spec, AstroPT3Config(modalities=modalities))


def _use_local_sky(monkeypatch, path):
    sky = streaming._data_coverage(streaming.open_catalog(str(path)))
    monkeypatch.setattr(streaming, "_split_sky", lambda split: sky)


def _draw(stream, *, seed=0, rows_per_draw=None):
    with closing(stream.draws(seed=seed, rank=0, worker_id=0, rows_per_draw=rows_per_draw)) as draws:
        epoch, records = next(draws)
        assert epoch == 0
        return list(records)


def _euclid_batch(config, spec, seed):
    dataset = loader.PackedMicroBatches(config, micro_batch_size=1, seq_len=1024, catalog_stream=spec, seed=seed)
    with closing(iter(dataset)) as batches:
        flat = next(batches)
    for mod in EUCLID_MODALITIES:
        values = flat[f"{mod['name']}_values"]
        assert values.shape == (144, 64) and torch.isfinite(values).all()
    return flat


def _make_tan_header(ra0, dec0, size, scale_arcsec, magzero, flt):
    scale = scale_arcsec / 3600
    return fits.Header({
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg",
        "CRVAL1": ra0, "CRVAL2": dec0, "CRPIX1": size / 2, "CRPIX2": size / 2,
        "CD1_1": -scale, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": scale,
        "RADESYS": "ICRS", "MAGZERO": magzero, "FILTER": flt,
    })


def _write_synthetic_euclid_tiles(root: Path, tile_specs: list[tuple[int, float, float, float]]) -> pd.DataFrame:
    """Create synthetic Euclid DR1 MER tiles (VIS/Y/J/H at 0.10"/pix) and matching catalog rows."""
    size = 420  # fits 288x288 NIR raw cutouts around interior galaxies
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rows = []
    rng = np.random.default_rng(137)
    for tile_id, ra0, dec0, vis_zp in tile_specs:
        wcs = WCS(_make_tan_header(ra0, dec0, size, 0.10, vis_zp, "VIS"))
        # Three interior galaxies + one flagged bad row + one out-of-bounds edge row.
        centers = [(180.0, 180.0), (220.0, 210.0), (240.0, 200.0)]
        band_defs = [
            ("VIS", "BGSUB-MOSAIC-VIS", vis_zp, "VIS", 1.0),
            ("NISP", "BGSUB-MOSAIC-NIR-Y", 29.8, "NIR_Y", 50.0),
            ("NISP", "BGSUB-MOSAIC-NIR-J", 30.1, "NIR_J", 60.0),
            ("NISP", "BGSUB-MOSAIC-NIR-H", 30.0, "NIR_H", 55.0),
        ]
        # Rescale raw VIS amplitude when tile MAGZERO differs from nominal 24.5 so calibrated flux matches.
        vis_raw_factor = 10.0 ** ((vis_zp - 24.5) / 2.5)
        for sub, pat, zp, flt, amp in band_defs:
            plane = (0.01 * amp + 0.001 * amp * rng.standard_normal((size, size))).astype(np.float32)
            for idx, (cx, cy) in enumerate(centers):
                scale = vis_raw_factor if flt == "VIS" else 1.0
                r2 = (xx - cx) ** 2 + (yy - cy) ** 2
                plane += np.float32((idx + 1) * amp * scale) * np.exp(-0.5 * r2 / (4.0**2))
            out_dir = root / str(tile_id) / sub
            out_dir.mkdir(parents=True, exist_ok=True)
            hdr = _make_tan_header(ra0, dec0, size, 0.10, zp, flt)
            fits.PrimaryHDU(data=plane, header=hdr).writeto(
                out_dir / f"EUC_MER_{pat}_TILE{tile_id}-000000_20260101T000000Z_00.00.fits",
                overwrite=True,
            )
        # IDs ending in 8 are flagged, and those ending in 9 fall off the tile.
        positions = {**dict(enumerate(centers)), 8: (200, 200), 9: (size + 50, size + 50)}
        for idx, (cx, cy) in positions.items():
            ra, dec = wcs.pixel_to_world_values(cx, cy)
            rows.append({
                "object_id": tile_id * 10 + idx, "ra": float(ra), "dec": float(dec),
                "tileid": tile_id, "vis_det": 1, "det_quality_flag": 4 if idx == 8 else 0,
            })
    return pd.DataFrame(rows)


def test_local_hats_euclid_mer_mosaic_end_to_end_and_zero_hf_hooks(tmp_path, monkeypatch):
    tiles = [
        (102000001, 20.0, 10.0, 24.5),
        (102000002, 20.4, 10.0, 24.4),  # per-tile VIS MAGZERO offset -> rescaled to 24.5
        (102000003, 20.8, 10.0, 24.5),
        (102000004, 21.2, 10.0, 24.5),
    ]
    mosaic_root = tmp_path / "mer"
    df = _write_synthetic_euclid_tiles(mosaic_root, tiles)
    _write_hats(tmp_path, "euclid", df)

    # Non-HF streams must never invoke HF listing caches or HF parquet/range monkeypatches.
    for fn_name in ("seed_hf_listing", "enable_hf_concurrent_ranges", "enable_hf_coalesced_parquet_reads"):
        monkeypatch.setattr(streaming, fn_name, Mock(side_effect=AssertionError(fn_name)))

    cache_dir = tmp_path / "nvme_cache"
    spec = _euclid_spec(
        tmp_path, ring_tiles=4, prefetch_tiles=2, draw_size=12,
        cache_dir=str(cache_dir), cache_max_bytes=64 * 1024 * 1024,
    )
    tiny = dict(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, jetformer_flow_steps=2, jetformer_flow_hidden=16,
        jetformer_flow_depth=1, jetformer_flow_heads=2,
    )
    config = AstroPT3Config(modalities=EUCLID_MODALITIES, **tiny)
    records = _draw(streaming.CatalogStream(spec, config), seed=7)
    assert len(records) == 12  # 4 tiles x 3 clean objects (flagged & out-of-bounds dropped)

    # Spatial decorrelation: first 8 records span multiple distinct tiles (not single-tile order).
    tile_ids_first8 = {int(r["source_ids"]["euclid"]) // 10 for r in records[:8]}
    assert len(tile_ids_first8) >= 3
    # Disk read-through cache was populated.
    assert any((cache_dir / "astropt3-mosaic").glob("*.bin"))

    # Per-record arrays must own their memory, and VIS peaks must agree across zeropoints.
    flux = {int(r["source_ids"]["euclid"]): r["euclid_image"]["flux"] for r in records}
    first = flux[1020000010]
    assert first.base is None
    assert flux[1020000020][0].max() == pytest.approx(first[0].max(), rel=0.03)
    # NIR sums nine subpixels and captures the brighter neighbor 60 subpixels away.
    assert 350 < first[1, 48, 48] < 500
    assert first[1].max() > 1000

    flat = _euclid_batch(config, spec, seed=7)
    model = AstroPT3Model(config)
    out = model(**loader.regroup_micro_batch(flat, config.modality_registry().names()))
    assert torch.isfinite(out.loss)

    # All calibrated bands share the photon_2d weights.
    legacy = [m for m in DEFAULT_MODALITIES if m["name"] == "legacy_north_g"]
    base = AstroPT3Config(modalities=legacy, **tiny)
    extended = AstroPT3Config(modalities=[*legacy, *EUCLID_MODALITIES, ROMAN], **tiny)
    assert sum(p.numel() for p in AstroPT3Model(base).parameters()) == sum(
        p.numel() for p in AstroPT3Model(extended).parameters()
    )


@pytest.mark.parametrize("anchor", ["euclid", "desi"])
def test_mosaic_crossmatch_keeps_unpaired_anchors(tmp_path, anchor):
    df = _write_synthetic_euclid_tiles(tmp_path / "mer", [(102000010, 30.0, -5.0, 24.5)])
    _write_hats(tmp_path, "euclid", df)
    spectrum = make_record(1, image_only_fraction=0.0)["spectrum"]
    sources = {"clean": 0, "flagged": 3, "edge": 4} if anchor == "desi" else {"clean": 0}
    rows = [
        {"object_id": f"desi-{label}", "ra": float(df.ra[i]), "dec": float(df.dec[i]),
         "spectrum": {k: np.asarray(spectrum[k]).tolist() for k in ("flux", "lambda", "mask")}}
        for label, i in sources.items()
    ]
    desi = {
        "name": "desi", "decoder": "desi_spectrum", "record_key": "spectrum",
        "repo": _write_hats(tmp_path, "desi", nested_frame(rows, ("spectrum",))),
    }
    euclid = _euclid_spec(tmp_path, draw_size=3)["anchors"][0]
    euclid.pop("draw_weight")
    left, right = (euclid, desi) if anchor == "euclid" else (desi, euclid)
    spec = {"anchors": [dict(left, draw_weight=1)], "catalogs": [dict(right, how="left")],
            "partitions_per_chunk": 1}
    spectra = next(m for m in DEFAULT_MODALITIES if m["name"] == "spectra")
    config = AstroPT3Config(modalities=[*EUCLID_MODALITIES, spectra])
    items = _draw(streaming.CatalogStream(spec, config))
    assert len(items) == 3
    by_desi = {r["source_ids"]["desi"]: r for r in items if "spectrum" in r}
    assert set(by_desi) == {f"desi-{label}" for label in sources}
    assert set(ObjectSequencer(config).build(by_desi["desi-clean"]).values) == {
        "euclid_vis", "euclid_y", "euclid_j", "euclid_h", "spectra"
    }
    if anchor == "desi":
        assert "euclid_image" not in by_desi["desi-flagged"]
        assert "euclid_image" not in by_desi["desi-edge"]


def test_multiplane_fits_reads_only_science_plane_zero(tmp_path):
    # Mimics OpenUniverse2024 IMCOM 4D FITS (1, 15, H, W) + trailing extension table.
    path = tmp_path / "imcom_4d.fits"
    cube = np.zeros((1, 15, 160, 160), dtype=np.float32)
    cube[0, 0] = np.arange(160 * 160, dtype=np.float32).reshape(160, 160) + 1.0
    cube[0, 1:] = -999.0  # non-science planes that must never be fetched
    hdr = _make_tan_header(9.75, -44.25, 160, 0.11, 25.2652, "Y106")
    hdu0 = fits.PrimaryHDU(data=cube, header=hdr)
    hdu1 = fits.ImageHDU(data=np.ones((160, 160), dtype=np.float32), name="WEIGHT")
    fits.HDUList([hdu0, hdu1]).writeto(path, overwrite=True)

    fs, fpath = mio.open_fs_and_path(str(path))
    with patch.object(fs, "cat_file", wraps=fs.cat_file) as reads:
        info = mio.read_fits_plane_info(fs, fpath)
        block = mio.read_decoded_row_block(fs, fpath, info, 20, 116)
    np.testing.assert_array_equal(block, cube[0, 0, 20:116])
    total = sum(c.kwargs["end"] - c.kwargs["start"] for c in reads.call_args_list)
    assert total < path.stat().st_size * 0.08


def test_rolling_row_window_slicer_handles_boundary_straddle_with_zero_re_reads(tmp_path):
    # Force window_rows < image height so a galaxy at row 180 straddles two rolling windows.
    mosaic_root = tmp_path / "mer_roll"
    df = _write_synthetic_euclid_tiles(mosaic_root, [(102000099, 15.0, 5.0, 24.5)])
    clean = df[df["det_quality_flag"] == 0].iloc[:3]
    resolver = tm.TileMosaicResolver(str(mosaic_root), layout="euclid_mer")
    band_uris = resolver.resolve(102000099, tm.EUCLID_MER_BANDS)
    args = band_uris, clean["ra"].to_numpy(), clean["dec"].to_numpy()
    reference = tm.slice_mosaic_cutouts(*args)
    with patch.object(tm, "read_decoded_row_block", wraps=mio.read_decoded_row_block) as reads:
        rolling = tm.slice_mosaic_cutouts(*args, chunk_bytes=40960, max_concurrency=2)
    # Each band must use multiple windows with no overlapping row reads.
    for path in band_uris.values():
        spans = [call.args[3:5] for call in reads.call_args_list if call.args[1] == path]
        assert len(spans) > 1 and all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    for actual, expected in zip(rolling, reference, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("concurrent_delete", [False, True])
def test_bounded_file_cache_lru_eviction(tmp_path, monkeypatch, concurrent_delete):
    cache = mio.BoundedFileCache(tmp_path / "ring", max_bytes=200)
    unrelated = [tmp_path / "ring" / "checkpoint.bin", cache.directory / "other.bin"]
    for path in unrelated:
        path.write_bytes(b"x" * 300)
    k1, k2, k3 = [cache.key_for("u", str(i)) for i in range(3)]
    cache.put(k1, b"a" * 90)
    cache.put(k2, b"b" * 90)
    for i, key in enumerate((k1, k2)):
        os.utime(cache._entry_path(key), (1000 + i, 1000 + i))
    assert cache.get(k1) == b"a" * 90  # Refreshing k1 makes k2 the eviction target.

    if concurrent_delete:
        unlink = Path.unlink

        def racing_unlink(path, **kwargs):
            assert path == cache._entry_path(k2)
            unlink(path)  # A sibling worker deleted this entry first.
            unlink(path, **kwargs)

        monkeypatch.setattr(Path, "unlink", racing_unlink)

    cache.put(k3, b"c" * 90)
    assert cache.get(k1) == b"a" * 90
    assert cache.get(k2) is None
    assert cache.get(k3) == b"c" * 90
    for path in unrelated:
        assert path.read_bytes() == b"x" * 300


def test_fixed_sample_mosaic_stream_is_deterministic_across_tile_latencies(tmp_path, monkeypatch):
    tiles = [
        (102000021, 20.0, 10.0, 24.5),
        (102000022, 20.4, 10.0, 24.5),
        (102000023, 20.8, 10.0, 24.5),
    ]
    mosaic_root = tmp_path / "mer"
    df = _write_synthetic_euclid_tiles(mosaic_root, tiles)
    stream = _local_stream(tmp_path, df, draw_size=9, ring_tiles=4, prefetch_tiles=2, validation=monkeypatch)
    orig_slice = tm.slice_mosaic_cutouts

    def run_with_delay(delay_tile: int, delay_s: float) -> list[str]:
        def delayed_slice(band_uris, *args, **kwargs):
            if any(str(delay_tile) in uri for uri in band_uris.values()):
                time.sleep(delay_s)
            return orig_slice(band_uris, *args, **kwargs)

        monkeypatch.setattr(tm, "slice_mosaic_cutouts", delayed_slice)
        with closing(stream.draws(seed=76, rank=0, worker_id=0, rows_per_draw=6)) as draws:
            out: list[str] = []
            for _ in range(2):
                _, recs = next(draws)
                out.extend(r["object_id"] for r in recs)
            return out

    ids_fast = run_with_delay(102000022, 0.0)
    ids_slow = run_with_delay(102000022, 0.05)
    assert len(ids_fast) == 9
    assert ids_fast == ids_slow


def test_file_uri_mosaic_resolver_and_missing_wcs_rejected(tmp_path):
    mosaic_root = tmp_path / "mer"
    _write_synthetic_euclid_tiles(mosaic_root, [(102000031, 15.0, -10.0, 24.5)])
    resolver = tm.TileMosaicResolver(f"file://{mosaic_root}", layout="euclid_mer")
    resolved = resolver.resolve(102000031, ["euclid-vis"])
    assert resolved["euclid-vis"].startswith("file:///")
    fs, fpath = mio.open_fs_and_path(resolved["euclid-vis"])
    assert fs.exists(fpath)

    # A FITS image lacking celestial WCS headers must raise instead of projecting (ra, dec) as pixels.
    no_wcs = tmp_path / "no_wcs.fits"
    fits.PrimaryHDU(data=np.ones((64, 64), dtype=np.float32)).writeto(no_wcs, overwrite=True)
    fs_bad, p_bad = mio.open_fs_and_path(str(no_wcs))
    with pytest.raises(ValueError, match="no celestial sky WCS"):
        mio.read_fits_plane_info(fs_bad, p_bad)


def test_single_mosaic_catalog_with_scalars_keeps_filtered_rows(tmp_path):
    mosaic_root = tmp_path / "mer"
    df = _write_synthetic_euclid_tiles(mosaic_root, [(102000041, 25.0, 5.0, 24.5)])
    df["ebv_val"] = 0.05
    items = _draw(_local_stream(tmp_path, df, draw_size=5))
    by_id = {int(r["source_ids"]["euclid"]): r for r in items}
    # All 5 rows survive (3 clean with cutouts + flagged row + edge row carrying scalar ebv).
    assert set(by_id) == {1020000410, 1020000411, 1020000412, 1020000418, 1020000419}
    assert "euclid_image" in by_id[1020000410] and by_id[1020000410]["ebv"] == pytest.approx(0.05)
    assert "euclid_image" not in by_id[1020000418] and by_id[1020000418]["ebv"] == pytest.approx(0.05)
    assert "euclid_image" not in by_id[1020000419] and by_id[1020000419]["ebv"] == pytest.approx(0.05)


def test_fixed_sample_mosaic_draws_advance_across_partitions(tmp_path, monkeypatch):
    # Two sky regions in distinct HATS partitions: consecutive validation draws must not stay on tile 1.
    tiles = [
        (102000051, 20.0, 10.0, 24.5),
        (102000052, 140.0, -20.0, 24.5),
    ]
    mosaic_root = tmp_path / "mer"
    df = _write_synthetic_euclid_tiles(mosaic_root, tiles)
    stream = _local_stream(tmp_path, df, draw_size=4, ring_tiles=2, validation=monkeypatch)
    with closing(stream.draws(seed=76, rank=0, worker_id=0, rows_per_draw=2)) as draws:
        _, draw0 = next(draws)
        _, draw1 = next(draws)
        tiles0 = {int(r["source_ids"]["euclid"]) // 10 for r in draw0}
        tiles1 = {int(r["source_ids"]["euclid"]) // 10 for r in draw1}
    assert len(tiles0) == 1 and len(tiles1) == 1 and tiles0 != tiles1


def test_bounded_file_cache_grid_alignment_and_tmp_cleanup(tmp_path, monkeypatch):
    # Aligned cache chunks hit even when a second read starts on a shifted row.
    path = tmp_path / "grid.fits"
    plane = np.arange(320 * 160, dtype=np.float32).reshape(320, 160) + 1.0
    fits.PrimaryHDU(data=plane, header=_make_tan_header(10.0, 0.0, 160, 0.10, 24.5, "VIS")).writeto(path, overwrite=True)
    fs, fpath = mio.open_fs_and_path(str(path))
    info = mio.read_fits_plane_info(fs, fpath)
    cache = mio.BoundedFileCache(tmp_path / "cache", max_bytes=10 * 1024 * 1024)
    # A 64,000-byte cache block holds 100 rows. Both reads fall in block zero.
    with patch.object(fs, "cat_file", wraps=fs.cat_file) as reads:
        for start in (10, 15):
            block = mio.read_decoded_row_block(fs, fpath, info, start, start + 80, cache=cache, chunk_bytes=64000)
            np.testing.assert_array_equal(block, plane[start : start + 80])
            reads.assert_called_once()

    monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        cache.put(cache.key_for("u", "fail"), b"hello")
    assert not list(cache.directory.glob(".*.tmp"))


def test_short_or_empty_range_reads_raise_retryable_oserror_without_poisoning_cache(tmp_path):
    path = tmp_path / "short.fits"
    plane = np.full((64, 64), 7.5, dtype=np.float32)
    fits.PrimaryHDU(data=plane, header=_make_tan_header(10.0, 0.0, 64, 0.10, 24.5, "VIS")).writeto(path, overwrite=True)
    fs, fpath = mio.open_fs_and_path(str(path))
    info = mio.read_fits_plane_info(fs, fpath)
    cache = mio.BoundedFileCache(tmp_path / "short_cache", max_bytes=1024 * 1024)
    for bad_payload in (b"", b"x" * 100):
        with patch.object(fs, "cat_file", return_value=bad_payload):
            with pytest.raises(OSError, match="short range read") as exc:
                mio.read_fits_plane_info(fs, fpath)
            assert loader._retryable(exc.value)
            with pytest.raises(OSError, match="short range read") as exc:
                mio.read_decoded_row_block(fs, fpath, info, 0, 16, cache=cache)
            assert loader._retryable(exc.value)
            assert not list(cache.directory.glob("*.bin"))

    # Permanent file truncation must fail immediately.
    for size, part in [(160, "header"), (info.data_offset + 128, "science plane")]:
        truncated = tmp_path / "truncated.fits"
        truncated.write_bytes(path.read_bytes()[:size])
        with pytest.raises(ValueError, match=f"truncated FITS {part}") as exc:
            mio.read_fits_plane_info(fs, str(truncated))
        assert not loader._retryable(exc.value)

    # A stale wrong-length cache entry is ignored and replaced by a valid remote read.
    row_bytes = info.width * info.dtype.itemsize
    key = cache.key_for(f"{fpath}|{info.cache_version}", f"{info.data_offset}:{info.data_offset + 64 * row_bytes}")
    cache.put(key, b"bad")
    decoded = mio.read_decoded_row_block(fs, fpath, info, 0, 16, cache=cache, max_concurrency=1)
    np.testing.assert_array_equal(decoded, plane[:16])
    assert len(cache.get(key)) == 64 * row_bytes


def test_cached_pixels_follow_replaced_file_and_skip_unversioned_reads(tmp_path):
    path = tmp_path / "replaced.fits"
    cache = mio.BoundedFileCache(tmp_path, 1024 * 1024)
    hdr = _make_tan_header(10., 20., 160, 0.11, 25.2652, "F158")
    ra, dec = WCS(hdr).pixel_to_world_values([80.], [80.])
    for value in (1, 2):
        replacement = tmp_path / "next.fits"
        fits.PrimaryHDU(np.full((160, 160), value, dtype=np.float32), hdr).writeto(replacement)
        replacement.replace(path)
        _, flux, *_ = tm.slice_mosaic_cutouts({"roman-f158": str(path)}, ra, dec, cache=cache)
        np.testing.assert_array_equal(flux, value)
    fs, fpath = mio.open_fs_and_path(str(path))
    with patch.object(fs, "info", return_value={"size": path.stat().st_size}):
        info = mio.read_fits_plane_info(fs, fpath)
    with patch.object(fs, "cat_file", wraps=fs.cat_file) as reads:
        for _ in range(2):
            mio.read_decoded_row_block(fs, fpath, info, 0, 1, cache=cache)
        assert reads.call_count == 2


def test_s3_cache_refreshes_etag_for_same_size_replacement(tmp_path):
    path = tmp_path / "tile.fits"
    cache = mio.BoundedFileCache(tmp_path, 1024 * 1024)
    hdr = _make_tan_header(10., 20., 160, 0.11, 25.2652, "F158")
    fs, fpath = mio.open_fs_and_path(str(path))
    s3 = Mock(wraps=fs, protocol=("s3", "s3a"))
    for value in (1, 2):
        fits.PrimaryHDU(np.full((160, 160), value, dtype=np.int16), hdr).writeto(path, overwrite=True)
        s3.info.return_value = {"size": path.stat().st_size, "ETag": f'"v{value}"'}
        info = mio.read_fits_plane_info(s3, fpath, refresh=True)
        s3.info.assert_called_with(fpath, refresh=True)
        assert info.cache_version
        np.testing.assert_array_equal(mio.read_decoded_row_block(s3, fpath, info, 0, 1, cache=cache), value)


def test_fixed_sample_draws_do_not_starve_mosaic_cutouts_behind_non_mosaic_rows(tmp_path, monkeypatch):
    mosaic_root = tmp_path / "mer"
    # 2 tiles -> 6 clean Euclid rows + 2 flagged rows; add 2 more flagged -> 4 flagged rows (>= rows_per_draw=4).
    # Starving mosaic rows behind non-mosaic rows would fill all 4 slots with flagged rows and emit 0 images.
    df = _write_synthetic_euclid_tiles(mosaic_root, [(102000071, 25.0, 5.0, 24.5), (102000072, 25.4, 5.0, 24.5)])
    df = df[df["object_id"] % 10 != 9].reset_index(drop=True)  # drop out-of-bounds edge rows
    flagged = df[df["det_quality_flag"] == 4].iloc[[0]]
    df = pd.concat([df, flagged.assign(object_id=1020000710 + 101), flagged.assign(object_id=1020000710 + 102)], ignore_index=True)
    df["ebv_val"] = 0.05
    stream = _local_stream(tmp_path, df, draw_size=4, validation=monkeypatch)
    items = _draw(stream, seed=76, rows_per_draw=4)
    assert len(items) == 4
    assert sum("euclid_image" in r for r in items) >= 2

    # Direct order check: clean rows before flagged rows yield 100% mosaic cutouts without over-fetching.
    ordered = pd.concat([df[df["det_quality_flag"] == 0].iloc[:3], df[df["det_quality_flag"] == 4].iloc[:3]], ignore_index=True)
    calls: list[tuple[object, int]] = []
    mcfg = mstream.normalize_mosaic_config({"root": str(mosaic_root)}, "euclid_mer_mosaic")

    def fake_fetch(tid, sub):
        calls.append((tid, len(sub)))
        return [{"tile": tid, "id": oid} for oid in sub["object_id"].tolist()]

    def sample(frame):
        with closing(mstream._fixed_sample_draws(
            iter([frame]), mcfg=mcfg, fetch_tile=fake_fetch, keep_non_mosaic=True,
            rows_per_draw=3, stop_event=threading.Event(),
        )) as fixed:
            return next(fixed)

    batch = sample(ordered)
    assert len(batch) == 3 and all(r["tile"] is not None for r in batch)
    assert sum(n for _, n in calls) == 3

    # Nullable PyArrow quality flags (<NA>) must be treated as False (not dropped or crashing validation).
    na_df = pd.DataFrame({
        "object_id": [1, 2, 3], "tileid": [102000071] * 3,
        "ra": [25.0, 25.01, 25.02], "dec": [5.0, 5.01, 5.02],
        "vis_det": [1, pd.NA, 1], "det_quality_flag": [0, 0, pd.NA],
    }).convert_dtypes(dtype_backend="pyarrow")
    elig = mstream._eligible_mask(na_df, mcfg)
    assert elig.dtype == bool and elig.tolist() == [True, False, False]
    tasks = list(mstream._iter_tile_tasks(na_df, mcfg, keep_non_mosaic=True, rng=np.random.default_rng(0)))
    assert [(tid, sub["object_id"].tolist()) for tid, sub in tasks] == [(None, [2, 3]), (102000071, [1])]
    na_batch = sample(na_df)
    assert sorted((r["tile"] is not None, r["id"]) for r in na_batch) == [
        (False, 2), (False, 3), (True, 1),
    ]


def test_unsigned_fits_preserves_small_values_and_reversed_sky_axes(tmp_path):
    path = tmp_path / "unsigned.fits"
    hdr = _make_tan_header(10., 20., 160, 0.11, 25.2652, "F158")
    for key in ("CTYPE", "CRVAL"):
        hdr[key + "1"], hdr[key + "2"] = hdr[key + "2"], hdr[key + "1"]
    plane = np.full((160, 160), 42, dtype=np.uint32)
    plane[70, 85] = 65
    fits.PrimaryHDU(plane, hdr).writeto(path)
    sky = WCS(hdr).pixel_to_world(85., 70.)
    kept, flux, mask, _ = tm.slice_mosaic_cutouts(
        {"roman-f158": str(path)}, [sky.ra.deg, sky.ra.deg], [sky.dec.deg, 91.],
    )
    assert kept.tolist() == [0] and not mask.any()
    np.testing.assert_array_equal(flux[0, 0], plane[22:118, 37:133])


def test_measured_zero_survives_downsampling_and_packing(tmp_path):
    path = tmp_path / "mer" / "1.fits"
    path.parent.mkdir()
    hdr = _make_tan_header(10., 20., 300, 0.10, 29.8, "Y")
    plane = np.ones((300, 300), dtype=np.int16)
    plane[:, ::3] = 0
    plane[150:153, 150:153] = 0
    hdu = fits.PrimaryHDU(plane, hdr)
    hdu.header["BLANK"] = -32768
    hdu.writeto(path)
    ra, dec = WCS(hdr).pixel_to_world_values([150.], [150.])
    spec = _euclid_spec(tmp_path, draw_size=1, bands=["euclid-y"], layout="template",
                        path_template="{root}/{tileid}.fits")
    config = AstroPT3Config(modalities=[EUCLID_MODALITIES[1]])
    star = streaming.CatalogStream(spec, config).stars[0]
    df = pd.DataFrame(dict(object_id=[1], tileid=[1], ra=ra, dec=dec, vis_det=[1], det_quality_flag=[0]))
    with closing(mstream.open_mosaic_draws(star, iter([df]), seed=0)) as draws:
        record, = next(draws)
    image = record["euclid_image"]
    assert not image["fill_mask"].any()
    assert image["flux"][0, 0, 0] == 6 and image["flux"][0, 48, 48] == 0
    tokens = ObjectSequencer(config).build(record).values["euclid_y"]
    assert (tokens == 0).sum() == 1
    # Padding still counts as missing even when zero is valid.
    edge = WCS(hdr).pixel_to_world_values([30.], [30.])
    _, _, mask, _ = tm.slice_mosaic_cutouts({"euclid-y": str(path)}, *edge, min_valid_fraction=0)
    assert mask[0, 0, 0, 0] and not mask[0, 0, 48, 48]


@pytest.mark.parametrize("blank", [-32768, 0])
def test_integer_blank_is_masked_before_scaling_and_quality_filter(tmp_path, blank):
    path = tmp_path / "blank.fits"
    hdr = _make_tan_header(12.0, -30.0, 160, 0.11, 25.2652, "F158")
    raw = np.full((160, 160), blank, dtype=np.int16)
    raw[80, 80] = 100
    hdu = fits.PrimaryHDU(data=raw, header=hdr)
    hdu.header["BLANK"] = blank
    hdu.header["BSCALE"] = 0.25
    hdu.header["BZERO"] = 10
    hdu.writeto(path)
    ra, dec = WCS(hdr).pixel_to_world_values([80.0], [80.0])
    uris = {"roman-f158": str(path)}
    kept, *_ = tm.slice_mosaic_cutouts(uris, ra, dec)
    assert not len(kept)
    _, flux, mask, _ = tm.slice_mosaic_cutouts(uris, ra, dec, min_valid_fraction=0)
    assert (~mask).sum() == 1
    assert flux[0, 0, 48, 48] == 35
    assert (flux[mask] == 0).all()


def test_roman_template_layout_reads_multiextension_scaled_int16_sci_hdu(tmp_path, monkeypatch):
    # Empty PrimaryHDU + WEIGHT ImageHDU + scaled int16 SCI ImageHDU streamed via layout='template'.
    sci_hdr = _make_tan_header(12.0, -30.0, 160, 0.11, 25.2652, "F158")
    wcs = WCS(sci_hdr)
    raw = np.full((160, 160), 100, dtype=np.int16)
    raw[80, 80] = 250
    weight = fits.ImageHDU(data=np.ones_like(raw, dtype=np.float32), name="WEIGHT")
    science = fits.ImageHDU(data=raw, header=sci_hdr, name="SCI")
    science.header.update(BSCALE=0.25, BZERO=10.0)
    tiles_root = tmp_path / "roman_tiles"
    (tiles_root / "tile42").mkdir(parents=True)
    fits.HDUList([fits.PrimaryHDU(), weight, science]).writeto(tiles_root / "tile42" / "roman-f158.fits")

    ra, dec = wcs.pixel_to_world_values(80.0, 80.0)
    df = pd.DataFrame([{"object_id": "rom-1", "ra": float(ra), "dec": float(dec), "skycell": "tile42"}])
    path = _write_hats(tmp_path, "roman", df)
    spec = {
        "anchors": [{
            "name": "roman", "draw_weight": 1, "repo": path,
            "decoder": "roman_wfi_mosaic", "record_key": "roman_image",
            "mosaic": {
                "root": str(tiles_root), "layout": "template", "path_template": "{root}/{tileid}/{band}.fits",
                "bands": ["roman-f158"], "tile_column": "skycell", "ring_tiles": 1, "draw_size": 1,
            },
        }],
        "catalogs": [],
    }
    config = AstroPT3Config(modalities=[ROMAN])
    items = _draw(streaming.CatalogStream(spec, config))
    assert len(items) == 1
    flux = items[0]["roman_image"]["flux"]
    assert flux.shape == (1, 96, 96)
    assert float(flux[0, 48, 48]) == pytest.approx(72.5)
    assert float(flux[0, 10, 10]) == pytest.approx(35.0)

    # The trainer can use the same FITS layout with a separately selected held-out sky.
    panel_path = tmp_path / "roman_validation.yaml"
    panel_path.write_text(yaml.safe_dump({**spec, "split": "validation"}))
    monkeypatch.setenv("ASTROPT3_VALIDATION_CATALOGS", str(panel_path))
    _use_local_sky(monkeypatch, path)
    ids, shards = load_validation_panel(config, 1, 1024, 1, 1)
    assert ids == ["roman:rom-1"]
    assert shards[0][0]["roman_f158_values"].shape == (144, 64)


@pytest.mark.parametrize("reason", ["empty", "flagged", "no_cutouts"])
def test_mosaic_training_bounds_draws_without_records(monkeypatch, reason):
    monkeypatch.setattr(mstream, "_MAX_EMPTY_FRAMES", 3)
    spec = _euclid_spec(Path("/tmp"), draw_size=1)
    star = streaming.CatalogStream(spec, AstroPT3Config(modalities=EUCLID_MODALITIES)).stars[0]
    frame = pd.DataFrame({
        "object_id": [1], "tileid": [1], "ra": [10.], "dec": [20.],
        "vis_det": [1], "det_quality_flag": [int(reason == "flagged")],
    })
    if reason == "empty":
        frame = frame.iloc[:0]

    def reader():
        for _ in range(10):
            yield frame
        pytest.fail("a filtered shard kept reading past the empty draw budget")

    monkeypatch.setattr(mstream, "_fetch_mosaic_tile", lambda *args, **kwargs: [])
    with closing(mstream.open_mosaic_draws(star, reader(), seed=0)) as draws:
        with pytest.raises(RuntimeError, match="euclid.*no records") as exc:
            next(draws)
        assert not loader._retryable(exc.value)

    # Progress resets the limit even if the next draw includes filtered frames.
    if reason == "no_cutouts":
        monkeypatch.setattr(mstream, "_fetch_mosaic_tile", lambda *args, **kwargs: [{"object_id": 1}])
        intermittent = iter([frame, frame.iloc[:0]] * 10)
        with closing(mstream.open_mosaic_draws(star, intermittent, seed=0)) as draws:
            assert len(list(draws)) == 10


def test_sparse_frames_drain_prefetch_before_enforcing_empty_budget(monkeypatch):
    monkeypatch.setattr(mstream, "_MAX_EMPTY_FRAMES", 4)
    spec = _euclid_spec(Path("/tmp"), draw_size=1, ring_tiles=4, min_initial_tiles=1)
    star = streaming.CatalogStream(spec, AstroPT3Config(modalities=EUCLID_MODALITIES)).stars[0]
    frame = pd.DataFrame(dict(object_id=[1], tileid=[1], ra=[10.], dec=[20.], vis_det=[1], det_quality_flag=[0]))
    frames = iter([frame, *[frame.iloc[:0]] * 3] * 5)
    monkeypatch.setattr(mstream, "_fetch_mosaic_tile", lambda *args, **kwargs: [{"object_id": 1}])
    with closing(mstream.open_mosaic_draws(star, frames, seed=0)) as draws:
        assert len(list(draws)) == 5


@pytest.mark.parametrize("status,retry", [(403, False), (404, False), (429, True), (503, True)])
def test_http_metadata_error_retry(status, retry):
    import aiohttp
    from fsspec.implementations.http import HTTPFileSystem

    err = aiohttp.ClientResponseError(request_info=None, history=(), status=status)
    fs = HTTPFileSystem(skip_instance_cache=True)
    with patch.object(fs, "set_session"), patch("fsspec.implementations.http._file_info", side_effect=err):
        with pytest.raises(FileNotFoundError) as exc:
            mio.read_fits_plane_info(fs, "https://example.invalid/tile.fits")
    assert loader._retryable(exc.value) is retry


def test_s3_and_http_retry_classification():
    import aiohttp
    import botocore.exceptions

    assert loader._retryable(aiohttp.ClientError("reset"))
    assert not loader._retryable(aiohttp.InvalidURL("http://[bad"))
    for status in (400, 401, 403, 404):
        assert not loader._retryable(
            aiohttp.ClientResponseError(request_info=None, history=(), status=status, message="err")  # type: ignore[arg-type]
        )
    for status in (408, 429, 503):
        assert loader._retryable(
            aiohttp.ClientResponseError(request_info=None, history=(), status=status, message="retry")  # type: ignore[arg-type]
        )
    assert loader._retryable(botocore.exceptions.EndpointConnectionError(endpoint_url="https://s3.amazonaws.com"))
    assert loader._retryable(botocore.exceptions.ReadTimeoutError(endpoint_url="https://s3.amazonaws.com"))
    assert loader._retryable(botocore.exceptions.IncompleteReadError(actual_bytes=1, expected_bytes=10))
    assert not loader._retryable(botocore.exceptions.NoCredentialsError())
    assert not loader._retryable(botocore.exceptions.ProfileNotFound(profile="missing"))
    assert not loader._retryable(botocore.exceptions.ParamValidationError(report="bad param"))
    assert not loader._retryable(FileNotFoundError("missing tile"))
    assert not loader._retryable(PermissionError("AccessDenied"))


def test_shuffle_ring_bounds_active_tiles_and_signals_stop():
    tasks = ((i, None) for i in range(6))
    with closing(mstream.TileShuffleRing(
        tasks, lambda tid, _: [{"id": tid * 10 + j} for j in range(3)], ring_tiles=2, prefetch_tiles=2,
    )) as ring:
        ids = []
        for record in ring:
            ids.append(record["id"])
            assert len(ring._ring) <= 2
        assert sorted(ids) == [i * 10 + j for i in range(6) for j in range(3)]

    stop_event = threading.Event()
    started = threading.Event()
    saw_stop = threading.Event()

    def slow_fetch(tile_id, payload):
        started.set()
        if stop_event.wait(timeout=2.0):
            saw_stop.set()
        return []

    ring = mstream.TileShuffleRing(
        iter([(1, None), (2, None)]), slow_fetch, ring_tiles=1, prefetch_tiles=1, stop_event=stop_event
    )
    ring._submit_up_to_capacity()
    assert started.wait(timeout=2.0)
    ring.close()
    assert saw_stop.wait(timeout=2.0)


@pytest.mark.parametrize("band,factor", [("euclid-y", 1), ("euclid-vis", 3), ("roman-f158", 2)])
def test_mosaic_downsample_must_preserve_registered_scale(band, factor):
    cfg = {"root": "/tmp", "bands": [band], "downsample": {band: factor}}
    decoder = "euclid_mer_mosaic" if band.startswith("euclid-") else "roman_wfi_mosaic"
    if decoder == "roman_wfi_mosaic":
        cfg["path_template"] = "{root}/{tileid}/{band}.fits"
    with pytest.raises(ValueError, match="calibrated pixel scale"):
        mstream.normalize_mosaic_config(cfg, decoder)
    with pytest.raises(ValueError, match="calibrated pixel scale"):
        tm.slice_mosaic_cutouts({band: "/not-read.fits"}, np.array([1.]), np.array([2.]), downsample_map={band: factor})


@pytest.mark.parametrize("options,match", [
    ({"bands": ["unknown-x"]}, "mosaic.bands"),
    ({"bands": ["des-g"]}, "Euclid MER"),
    ({"cache_dir": "/tmp/c"}, "cache_max_bytes"),
    ({"tile_column": ""}, "tile_column"),
    ({"quality_filter": "yes"}, "quality_filter"),
    ({"chunk_bytes": 1024}, "unknown fields"),
])
def test_mosaic_config_rejects_invalid_options(options, match):
    with pytest.raises(ValueError, match=match):
        mstream.normalize_mosaic_config({"root": "/tmp", **options}, "euclid_mer_mosaic")


def test_mosaic_defaults_and_required_fields():
    default_cfg = mstream.normalize_mosaic_config({"root": "/tmp"}, "euclid_mer_mosaic")
    assert default_cfg.max_objects_per_tile == mstream.DEFAULT_MAX_OBJECTS_PER_TILE
    assert mstream.normalize_mosaic_config(
        {"root": "/tmp", "max_objects_per_tile": None}, "euclid_mer_mosaic"
    ).max_objects_per_tile is None

    with pytest.raises(ValueError, match="path_template"):
        mstream.normalize_mosaic_config({"root": "/tmp", "bands": ["roman-f158"]}, "roman_wfi_mosaic")
    # Modality requesting a band omitted from mosaic.bands must fail at CatalogStream init.
    bad_spec = _euclid_spec(Path("/tmp"), draw_size=1, bands=["euclid-vis"])
    with pytest.raises(ValueError, match="not configured in mosaic.bands"):
        streaming.CatalogStream(bad_spec, AstroPT3Config(modalities=EUCLID_MODALITIES))


@pytest.mark.network
def test_live_euclid_dr1_s3_tile_slice_smoke():
    """Live anonymous S3 smoke test against NASA IRSA Euclid DR1 HATS + MER FITS."""
    spec = yaml.safe_load(Path(mstream.__file__).with_name("validation_euclid.yaml").read_text())
    spec.pop("split")
    spec["anchors"][0]["mosaic"].update(ring_tiles=1, min_initial_tiles=1, max_objects_per_tile=8, draw_size=4)
    config = AstroPT3Config(modalities=EUCLID_MODALITIES)
    _euclid_batch(config, spec, seed=0)


@pytest.mark.network
def test_live_openuniverse2024_roman_coadd_slice_smoke():
    """Engineering read/slice smoke test on OpenUniverse2024 RomanWAS S3 (never mixed into training)."""
    import pyarrow.parquet as pq

    cat_uri = "s3://nasa-irsa-simulations/openuniverse2024/roman/preview/roman_rubin_cats_v1.1.2_faint/galaxy_10307.parquet"
    img_uri = "s3://nasa-irsa-simulations/openuniverse2024/roman/preview/RomanWAS/images/coadds/Y106/Row12/prod_Y_12_12_map.fits"

    fs_img, img_path = mio.open_fs_and_path(img_uri)
    info = mio.read_fits_plane_info(fs_img, img_path)
    # Pick 4 truth galaxies that fall inside this coadd tile's WCS footprint.
    corners_ra, corners_dec = info.wcs.pixel_to_world_values([100, info.width - 100], [100, info.height - 100])
    ra_lo, ra_hi = float(min(corners_ra)), float(max(corners_ra))
    dec_lo, dec_hi = float(min(corners_dec)), float(max(corners_dec))

    fs_cat, cat_path = mio.open_fs_and_path(cat_uri)
    with fs_cat.open(cat_path, "rb") as handle:
        df = pq.ParquetFile(handle).read_row_group(0, columns=["galaxy_id", "ra", "dec"]).to_pandas()
    inside = df[(df["ra"] > ra_lo) & (df["ra"] < ra_hi) & (df["dec"] > dec_lo) & (df["dec"] < dec_hi)].head(4)
    assert len(inside) >= 2

    kept, flux, _, bands = tm.slice_mosaic_cutouts(
        {"roman-f106": img_uri}, inside["ra"].to_numpy(), inside["dec"].to_numpy(),
    )
    assert len(kept) >= 2
    assert bands == ["roman-f106"]
    assert flux.shape[1:] == (1, 96, 96)
    assert np.isfinite(flux).all()
