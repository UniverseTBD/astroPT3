"""Tests for fsspec non-HF catalogs and Euclid MER / Roman FITS tile-mosaic streaming (#137)."""

from __future__ import annotations

import os
import threading
import time
from contextlib import closing
from pathlib import Path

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
from astropt3.data import catalog_stream as streaming
from astropt3.data import mosaic_io as mio
from astropt3.data import mosaic_stream as mstream
from astropt3.data import nanotron_loader as loader
from astropt3.data import tile_mosaic as tm
from astropt3.data.packing import ObjectSequencer
from astropt3.data.validation_panel import load_validation_panel

EUCLID_MODALITIES = [
    {"name": "euclid_vis", "family": "image", "source": "euclid", "record_keys": ["euclid_image"],
     "band": "euclid-vis", "input_size": 64, "patch_size": 8, "max_positions": 144, "image_crop": 96},
    {"name": "euclid_y", "family": "image", "source": "euclid", "record_keys": ["euclid_image"],
     "band": "euclid-y", "input_size": 64, "patch_size": 8, "max_positions": 144, "image_crop": 96},
    {"name": "euclid_j", "family": "image", "source": "euclid", "record_keys": ["euclid_image"],
     "band": "euclid-j", "input_size": 64, "patch_size": 8, "max_positions": 144, "image_crop": 96},
    {"name": "euclid_h", "family": "image", "source": "euclid", "record_keys": ["euclid_image"],
     "band": "euclid-h", "input_size": 64, "patch_size": 8, "max_positions": 144, "image_crop": 96},
]


def _make_tan_header(ra0: float, dec0: float, size: int, scale_arcsec: float, magzero: float, flt: str) -> fits.Header:
    scale_deg = scale_arcsec / 3600.0
    return fits.Header({
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CUNIT1": "deg",
        "CUNIT2": "deg",
        "CRVAL1": ra0,
        "CRVAL2": dec0,
        "CRPIX1": size / 2.0,
        "CRPIX2": size / 2.0,
        "CD1_1": -scale_deg,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": scale_deg,
        "RADESYS": "ICRS",
        "MAGZERO": magzero,
        "FILTER": flt,
    })


def _write_synthetic_euclid_tiles(root: Path, tile_specs: list[tuple[int, float, float, float]]) -> pd.DataFrame:
    """Create synthetic Euclid DR1 MER tiles (VIS/Y/J/H at 0.10"/pix) and matching catalog rows."""
    size = 420  # fits 288x288 NIR raw cutouts around interior galaxies
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rows = []
    rng = np.random.default_rng(137)
    for tile_id, ra0, dec0, vis_zp in tile_specs:
        base_hdr = _make_tan_header(ra0, dec0, size, 0.10, vis_zp, "VIS")
        wcs = WCS(base_hdr)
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
        for idx, (cx, cy) in enumerate(centers):
            ra, dec = wcs.pixel_to_world_values(cx, cy)
            rows.append({
                "object_id": tile_id * 10 + idx,
                "ra": float(ra),
                "dec": float(dec),
                "tileid": tile_id,
                "vis_det": 1,
                "det_quality_flag": 0,
            })
        # Quality-flagged source (must be dropped by quality_filter).
        ra_bad, dec_bad = wcs.pixel_to_world_values(200.0, 200.0)
        rows.append({
            "object_id": tile_id * 10 + 8,
            "ra": float(ra_bad),
            "dec": float(dec_bad),
            "tileid": tile_id,
            "vis_det": 1,
            "det_quality_flag": 4,
        })
        # Edge source outside mosaic bounds (must be dropped cleanly).
        ra_edge, dec_edge = wcs.pixel_to_world_values(size + 50.0, size + 50.0)
        rows.append({
            "object_id": tile_id * 10 + 9,
            "ra": float(ra_edge),
            "dec": float(dec_edge),
            "tileid": tile_id,
            "vis_det": 1,
            "det_quality_flag": 0,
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
    hats_dir = tmp_path / "euclid_hats"
    from_dataframe(df, catalog_name="euclid", lowest_order=5, margin_threshold=None).write_catalog(
        hats_dir, as_collection=False, progress_bar=False, should_write_skymap=False
    )

    # Non-HF streams must never invoke HF listing caches or HF parquet/range monkeypatches.
    for fn_name in ("seed_hf_listing", "enable_hf_concurrent_ranges", "enable_hf_coalesced_parquet_reads"):
        monkeypatch.setattr(streaming, fn_name, lambda *a, **kw: (_ for _ in ()).throw(AssertionError(fn_name)))

    cache_dir = tmp_path / "nvme_cache"
    spec = {
        "anchors": [{
            "name": "euclid",
            "draw_weight": 1,
            "repo": str(hats_dir),
            "decoder": "euclid_mer_mosaic",
            "record_key": "euclid_image",
            "mosaic": {
                "root": str(mosaic_root),
                "ring_tiles": 4,
                "prefetch_tiles": 2,
                "draw_size": 12,
                "cache_dir": str(cache_dir),
                "cache_max_bytes": 64 * 1024 * 1024,
            },
        }],
        "catalogs": [],
    }
    config = AstroPT3Config(
        modalities=EUCLID_MODALITIES,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        jetformer_flow_steps=2,
        jetformer_flow_hidden=16,
        jetformer_flow_depth=1,
        jetformer_flow_heads=2,
    )
    stream = streaming.CatalogStream(spec, config)
    with closing(stream.draws(seed=7, rank=0, worker_id=0)) as draws:
        epoch, rec_iter = next(draws)
        records = list(rec_iter)
    assert epoch == 0
    assert len(records) == 12  # 4 tiles x 3 clean objects (flagged & out-of-bounds dropped)

    # Spatial decorrelation: first 8 records span multiple distinct tiles (not single-tile order).
    tile_ids_first8 = {int(r["source_ids"]["euclid"]) // 10 for r in records[:8]}
    assert len(tile_ids_first8) >= 3
    # Disk read-through cache was populated.
    assert any((cache_dir / "astropt3-mosaic").glob("*.bin"))

    # Check MAGZERO alignment and ensure per-record arrays own their memory (no whole-tile view pinning).
    by_id = {int(r["source_ids"]["euclid"]): r for r in records}
    assert by_id[1020000010]["euclid_image"]["flux"].base is None
    vis_peak_1 = float(by_id[1020000010]["euclid_image"]["flux"][0].max())
    vis_peak_2 = float(by_id[1020000020]["euclid_image"]["flux"][0].max())
    assert vis_peak_2 == pytest.approx(vis_peak_1, rel=0.03)
    # Check 3x3 flux-summed NIR central pixel (center 0.30" pixel sums 9 subpixels ~ 9x single 0.10" peak).
    y_center = float(by_id[1020000010]["euclid_image"]["flux"][1, 48, 48])
    assert 350.0 < y_center < 500.0  # ~9 * 50 = 450
    # Wider 28.8" NIR FOV also captures the 3x brighter neighbor 60 subpixels away (~9 * 150).
    assert float(by_id[1020000010]["euclid_image"]["flux"][1].max()) > 1000.0

    # End-to-end through PackedMicroBatches -> AstroPT3Model forward pass (zero changes to nanotron_loader).
    dataset = loader.PackedMicroBatches(config, micro_batch_size=1, seq_len=1024, catalog_stream=spec, seed=7)
    with closing(iter(dataset)) as batches:
        flat = next(batches)
    for mod_name in ("euclid_vis", "euclid_y", "euclid_j", "euclid_h"):
        assert flat[f"{mod_name}_values"].shape == (144, 64)
        assert torch.isfinite(flat[f"{mod_name}_values"]).all()
    model = AstroPT3Model(config)
    out = model(**loader.regroup_micro_batch(flat, config.modality_registry().names()))
    assert torch.isfinite(out.loss)

    # Verify ZERO new model weights when adding Euclid + Roman bands to an existing photon_2d config!
    base_legacy = AstroPT3Config(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2,
        jetformer_flow_steps=2, jetformer_flow_hidden=16, jetformer_flow_depth=1, jetformer_flow_heads=2,
        modalities=[
            {"name": "legacy_north_g", "family": "image", "source": "legacy_north",
             "record_keys": ["image"], "band": "des-g", "input_size": 64, "patch_size": 8, "max_positions": 144},
        ],
    )
    with_space = AstroPT3Config(
        **{**base_legacy.to_dict(), "modalities": [*base_legacy.modalities, *EUCLID_MODALITIES, {
            "name": "roman_f158", "family": "image", "source": "roman", "record_keys": ["roman_image"],
            "band": "roman-f158", "input_size": 64, "patch_size": 8, "max_positions": 144,
        }]}
    )
    assert sum(p.numel() for p in AstroPT3Model(with_space).parameters()) == sum(
        p.numel() for p in AstroPT3Model(base_legacy).parameters()
    )


def test_euclid_mosaic_crossmatched_with_mmu_partner_catalog(tmp_path):
    mosaic_root = tmp_path / "mer"
    euclid_df = _write_synthetic_euclid_tiles(mosaic_root, [(102000010, 30.0, -5.0, 24.5)])
    clean = euclid_df[euclid_df["det_quality_flag"] == 0].iloc[:2]
    # Partner synthetic DESI spectrum catalog matching the first Euclid galaxy.
    spec_src = make_record(1, image_only_fraction=0.0)["spectrum"]
    partner_row = {
        "object_id": "desi-1",
        "ra": float(clean.iloc[0]["ra"]),
        "dec": float(clean.iloc[0]["dec"]),
        "spectrum": {k: np.asarray(spec_src[k]).tolist() for k in ("flux", "lambda", "mask")},
    }
    euclid_hats = tmp_path / "euclid_hats"
    partner_hats = tmp_path / "desi_hats"
    from_dataframe(euclid_df, catalog_name="euclid", lowest_order=5, margin_threshold=None).write_catalog(
        euclid_hats, as_collection=False, progress_bar=False, should_write_skymap=False
    )
    from_dataframe(nested_frame([partner_row], ("spectrum",)), catalog_name="desi", lowest_order=5, margin_threshold=None).write_catalog(
        partner_hats, as_collection=False, progress_bar=False, should_write_skymap=False
    )
    spec = {
        "anchors": [{
            "name": "euclid",
            "draw_weight": 1,
            "repo": str(euclid_hats),
            "decoder": "euclid_mer_mosaic",
            "record_key": "euclid_image",
            "mosaic": {"root": str(mosaic_root), "ring_tiles": 1, "prefetch_tiles": 1, "draw_size": 3},
        }],
        "catalogs": [{
            "name": "desi",
            "repo": str(partner_hats),
            "decoder": "desi_spectrum",
            "record_key": "spectrum",
            "how": "left",
        }],
        "min_catalogs": 1,
        "partitions_per_chunk": 1,
    }
    config = AstroPT3Config(modalities=[
        *EUCLID_MODALITIES,
        {"name": "spectra", "family": "spectrum", "source": "desi", "record_keys": ["spectrum"],
         "input_size": 64, "patch_size": 64, "max_positions": 256},
    ])
    stream = streaming.CatalogStream(spec, config)
    with closing(stream.draws(seed=0, rank=0, worker_id=0)) as draws:
        _, records = next(draws)
        items = list(records)
    assert len(items) == 3
    matched = [r for r in items if "spectrum" in r]
    assert len(matched) == 1
    assert set(ObjectSequencer(config).build(matched[0]).values) == {
        "euclid_vis", "euclid_y", "euclid_j", "euclid_h", "spectra"
    }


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
    orig_cat = fs.cat_file
    bytes_read = 0

    def spy_cat(p, start=None, end=None, **kw):
        nonlocal bytes_read
        data = orig_cat(p, start=start, end=end, **kw)
        bytes_read += len(data)
        return data

    fs.cat_file = spy_cat
    info = mio.read_fits_plane_info(fs, fpath)
    block = mio.read_decoded_row_block(fs, fpath, info, 20, 116)
    np.testing.assert_array_equal(block, cube[0, 0, 20:116])
    # Only header + 96 rows of plane 0 read (< 6% of the 16-plane file!).
    assert bytes_read < path.stat().st_size * 0.08


def test_rolling_row_window_slicer_handles_boundary_straddle_with_zero_re_reads(tmp_path):
    # Force window_rows < image height so a galaxy at row 180 straddles two rolling windows.
    mosaic_root = tmp_path / "mer_roll"
    df = _write_synthetic_euclid_tiles(mosaic_root, [(102000099, 15.0, 5.0, 24.5)])
    clean = df[df["det_quality_flag"] == 0].iloc[:3]
    resolver = tm.TileMosaicResolver(str(mosaic_root), layout="euclid_mer")
    band_uris = resolver.resolve(102000099, tm.EUCLID_MER_BANDS)
    ref_idx, ref_flux, ref_mask, _ = tm.slice_mosaic_cutouts(
        band_uris, clean["ra"].to_numpy(), clean["dec"].to_numpy(),
        chunk_bytes=64 * 1024 * 1024, max_concurrency=1,
    )
    # 420 floats * 4 B = 1680 B/row; chunk_bytes=40960 -> ~24 rows per chunk, window_rows=288 (straddles 288!)
    roll_idx, roll_flux, roll_mask, _ = tm.slice_mosaic_cutouts(
        band_uris, clean["ra"].to_numpy(), clean["dec"].to_numpy(),
        chunk_bytes=40960, max_concurrency=2,
    )
    np.testing.assert_array_equal(roll_idx, ref_idx)
    np.testing.assert_array_equal(roll_mask, ref_mask)
    np.testing.assert_allclose(roll_flux, ref_flux, atol=0, rtol=0)


def test_bounded_file_cache_lru_eviction(tmp_path, monkeypatch):
    cache = mio.BoundedFileCache(tmp_path / "ring", max_bytes=200)
    unrelated = [tmp_path / "ring" / "checkpoint.bin", cache.directory / "other.bin"]
    for path in unrelated:
        path.write_bytes(b"x" * 300)
    k1, k2, k3 = cache.key_for("u", "1"), cache.key_for("u", "2"), cache.key_for("u", "3")
    cache.put(k1, b"a" * 90)
    cache.put(k2, b"b" * 90)
    os.utime(cache._entry_path(k2), (1000.0, 1000.0))
    assert cache.get(k1) == b"a" * 90  # refreshes k1 mtime -> k2 becomes oldest
    cache.put(k3, b"c" * 90)  # total 270 > 200 -> evicts oldest
    assert cache.get(k1) == b"a" * 90
    assert cache.get(k2) is None
    assert cache.get(k3) == b"c" * 90
    for path in unrelated:
        assert path.read_bytes() == b"x" * 300

    # Concurrent eviction: if another worker already deleted the oldest file, do not evict a second one.
    cache2 = mio.BoundedFileCache(tmp_path / "race", max_bytes=200)
    r1, r2, r3 = cache2.key_for("r", "1"), cache2.key_for("r", "2"), cache2.key_for("r", "3")
    cache2.put(r1, b"1" * 90)
    cache2.put(r2, b"2" * 90)
    p1, p2 = cache2._entry_path(r1), cache2._entry_path(r2)
    os.utime(p1, (1000.0, 1000.0))
    os.utime(p2, (2000.0, 2000.0))
    orig_unlink = Path.unlink
    unlinked: list[str] = []

    def racing_unlink(self, missing_ok=False):
        unlinked.append(self.name)
        if self == p1:
            orig_unlink(self, missing_ok=True)  # simulate sibling worker deleting p1 first
            if not missing_ok:
                raise FileNotFoundError(self)
            return
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", racing_unlink)
    cache2.put(r3, b"3" * 90)
    assert unlinked == [p1.name]
    assert cache2.get(r2) == b"2" * 90
    assert cache2.get(r3) == b"3" * 90


def test_mosaic_partner_preserves_anchor_rows_on_flagged_or_edge_cutouts(tmp_path):
    mosaic_root = tmp_path / "mer"
    euclid_df = _write_synthetic_euclid_tiles(mosaic_root, [(102000010, 30.0, -5.0, 24.5)])
    clean = euclid_df[euclid_df["det_quality_flag"] == 0].iloc[0]
    flagged = euclid_df[euclid_df["det_quality_flag"] == 4].iloc[0]
    edge = euclid_df.iloc[-1]

    spec_src = make_record(1, image_only_fraction=0.0)["spectrum"]
    desi_rows = [
        {
            "object_id": f"desi-{label}",
            "ra": float(row["ra"]),
            "dec": float(row["dec"]),
            "spectrum": {k: np.asarray(spec_src[k]).tolist() for k in ("flux", "lambda", "mask")},
        }
        for label, row in (("clean", clean), ("flagged", flagged), ("edge", edge))
    ]
    euclid_hats = tmp_path / "euclid_hats"
    desi_hats = tmp_path / "desi_hats"
    from_dataframe(euclid_df, catalog_name="euclid", lowest_order=5, margin_threshold=None).write_catalog(
        euclid_hats, as_collection=False, progress_bar=False, should_write_skymap=False
    )
    from_dataframe(nested_frame(desi_rows, ("spectrum",)), catalog_name="desi", lowest_order=5, margin_threshold=None).write_catalog(
        desi_hats, as_collection=False, progress_bar=False, should_write_skymap=False
    )
    spec = {
        "anchors": [{
            "name": "desi", "draw_weight": 1, "repo": str(desi_hats),
            "decoder": "desi_spectrum", "record_key": "spectrum",
        }],
        "catalogs": [{
            "name": "euclid", "repo": str(euclid_hats),
            "decoder": "euclid_mer_mosaic", "record_key": "euclid_image", "how": "left",
            "mosaic": {"root": str(mosaic_root), "ring_tiles": 1, "prefetch_tiles": 1, "draw_size": 3},
        }],
        "min_catalogs": 1,
        "partitions_per_chunk": 1,
    }
    config = AstroPT3Config(modalities=[
        *EUCLID_MODALITIES,
        {"name": "spectra", "family": "spectrum", "source": "desi", "record_keys": ["spectrum"],
         "input_size": 64, "patch_size": 64, "max_positions": 256},
    ])
    stream = streaming.CatalogStream(spec, config)
    with closing(stream.draws(seed=0, rank=0, worker_id=0)) as draws:
        _, records = next(draws)
        items = list(records)
    by_desi = {r["source_ids"]["desi"]: r for r in items}
    assert set(by_desi) == {"desi-clean", "desi-flagged", "desi-edge"}
    assert "euclid_image" in by_desi["desi-clean"]
    assert "euclid_image" not in by_desi["desi-flagged"]
    assert "euclid_image" not in by_desi["desi-edge"]


def test_fixed_sample_mosaic_stream_is_deterministic_across_tile_latencies(tmp_path, monkeypatch):
    tiles = [
        (102000021, 20.0, 10.0, 24.5),
        (102000022, 20.4, 10.0, 24.5),
        (102000023, 20.8, 10.0, 24.5),
    ]
    mosaic_root = tmp_path / "mer"
    df = _write_synthetic_euclid_tiles(mosaic_root, tiles)
    hats_dir = tmp_path / "euclid_hats"
    from_dataframe(df, catalog_name="euclid", lowest_order=5, margin_threshold=None).write_catalog(
        hats_dir, as_collection=False, progress_bar=False, should_write_skymap=False
    )
    spec = {
        "anchors": [{
            "name": "euclid", "draw_weight": 1, "repo": str(hats_dir),
            "decoder": "euclid_mer_mosaic", "record_key": "euclid_image",
            "mosaic": {"root": str(mosaic_root), "ring_tiles": 4, "prefetch_tiles": 2, "draw_size": 9},
        }],
        "catalogs": [],
        "split": "validation",
    }
    monkeypatch.setattr(streaming, "_split_sky", lambda split: streaming._data_coverage(
        streaming.open_catalog(str(hats_dir))
    ))
    config = AstroPT3Config(modalities=EUCLID_MODALITIES)
    orig_slice = tm.slice_mosaic_cutouts

    def run_with_delay(delay_tile: int, delay_s: float) -> list[str]:
        def delayed_slice(band_uris, *args, **kwargs):
            if any(str(delay_tile) in uri for uri in band_uris.values()):
                time.sleep(delay_s)
            return orig_slice(band_uris, *args, **kwargs)

        monkeypatch.setattr(tm, "slice_mosaic_cutouts", delayed_slice)
        stream = streaming.CatalogStream(spec, config)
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
    hats_dir = tmp_path / "euclid_scalars_hats"
    from_dataframe(df, catalog_name="euclid", lowest_order=5, margin_threshold=None).write_catalog(
        hats_dir, as_collection=False, progress_bar=False, should_write_skymap=False
    )
    spec = {
        "anchors": [{
            "name": "euclid",
            "draw_weight": 1,
            "repo": str(hats_dir),
            "decoder": "euclid_mer_mosaic",
            "record_key": "euclid_image",
            "scalar_columns": {"ebv": "ebv_val"},
            "mosaic": {"root": str(mosaic_root), "ring_tiles": 1, "prefetch_tiles": 1, "draw_size": 5},
        }],
        "catalogs": [],
    }
    config = AstroPT3Config(modalities=[
        *EUCLID_MODALITIES,
        {"name": "ebv", "family": "scalar", "source": "euclid", "record_keys": ["ebv"],
         "input_size": 1, "patch_size": 1, "max_positions": 1},
    ])
    stream = streaming.CatalogStream(spec, config)
    with closing(stream.draws(seed=0, rank=0, worker_id=0)) as draws:
        _, records = next(draws)
        items = list(records)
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
    hats_dir = tmp_path / "euclid_two_part_hats"
    from_dataframe(df, catalog_name="euclid", lowest_order=5, margin_threshold=None).write_catalog(
        hats_dir, as_collection=False, progress_bar=False, should_write_skymap=False
    )
    spec = {
        "anchors": [{
            "name": "euclid", "draw_weight": 1, "repo": str(hats_dir),
            "decoder": "euclid_mer_mosaic", "record_key": "euclid_image",
            "mosaic": {"root": str(mosaic_root), "ring_tiles": 2, "prefetch_tiles": 1, "draw_size": 4},
        }],
        "catalogs": [],
        "split": "validation",
    }
    monkeypatch.setattr(streaming, "_split_sky", lambda split: streaming._data_coverage(
        streaming.open_catalog(str(hats_dir))
    ))
    stream = streaming.CatalogStream(spec, AstroPT3Config(modalities=EUCLID_MODALITIES))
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
    cat_calls = 0
    orig_cat = fs.cat_file

    def counting_cat(p, start=None, end=None, **kw):
        nonlocal cat_calls
        cat_calls += 1
        return orig_cat(p, start=start, end=end, **kw)

    fs.cat_file = counting_cat
    # chunk_bytes=64000 -> 100 rows per aligned grid chunk (160 * 4 = 640 B/row).
    b1 = mio.read_decoded_row_block(fs, fpath, info, 10, 90, cache=cache, chunk_bytes=64000, max_concurrency=1)
    first_calls = cat_calls
    b2 = mio.read_decoded_row_block(fs, fpath, info, 15, 95, cache=cache, chunk_bytes=64000, max_concurrency=1)
    np.testing.assert_array_equal(b1, plane[10:90])
    np.testing.assert_array_equal(b2, plane[15:95])
    assert first_calls == 1 and cat_calls == 1  # shifted read hit the exact same aligned block!

    # Failed write cleans up its .tmp file so dotfiles never leak in cache_dir.
    def boom_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("astropt3.data.mosaic_io.os.replace", boom_replace)
    with pytest.raises(OSError, match="disk full"):
        cache.put(cache.key_for("u", "fail"), b"hello")
    assert not list(cache.directory.glob(".*.tmp"))


def test_short_or_empty_range_reads_raise_retryable_oserror_without_poisoning_cache(tmp_path):
    path = tmp_path / "short.fits"
    plane = np.full((64, 64), 7.5, dtype=np.float32)
    fits.PrimaryHDU(data=plane, header=_make_tan_header(10.0, 0.0, 64, 0.10, 24.5, "VIS")).writeto(path, overwrite=True)
    fs, fpath = mio.open_fs_and_path(str(path))
    info = mio.read_fits_plane_info(fs, fpath)
    orig_cat = fs.cat_file
    cache = mio.BoundedFileCache(tmp_path / "short_cache", max_bytes=1024 * 1024)

    try:
        for bad_payload in (b"", b"\x00" * 100):
            fs.cat_file = lambda p, start=None, end=None, _b=bad_payload, **kw: _b
            with pytest.raises(OSError, match="short range read") as exc:
                mio.read_fits_plane_info(fs, fpath)
            assert loader._retryable(exc.value)
            with pytest.raises(OSError, match="short range read") as exc:
                mio.read_decoded_row_block(fs, fpath, info, 0, 16, cache=cache, max_concurrency=1)
            assert loader._retryable(exc.value)
            assert not list(cache.directory.glob("*.bin"))
    finally:
        fs.cat_file = orig_cat

    # Permanently truncated FITS headers or science planes fail fast with non-retryable ValueError.
    trunc_hdr = tmp_path / "trunc_hdr.fits"
    trunc_hdr.write_bytes(path.read_bytes()[:160])
    fs_th, p_th = mio.open_fs_and_path(str(trunc_hdr))
    with pytest.raises(ValueError, match="truncated FITS header") as exc:
        mio.read_fits_plane_info(fs_th, p_th)
    assert not loader._retryable(exc.value)

    trunc_data = tmp_path / "trunc_data.fits"
    trunc_data.write_bytes(path.read_bytes()[: info.data_offset + 128])
    fs_td, p_td = mio.open_fs_and_path(str(trunc_data))
    with pytest.raises(ValueError, match="truncated FITS science plane") as exc:
        mio.read_fits_plane_info(fs_td, p_td)
    assert not loader._retryable(exc.value)

    # A stale wrong-length cache entry is ignored and replaced by a valid remote read.
    row_bytes = info.width * info.dtype.itemsize
    key = cache.key_for(fpath, f"{info.data_offset}:{info.data_offset + 64 * row_bytes}")
    cache.put(key, b"bad")
    decoded = mio.read_decoded_row_block(fs, fpath, info, 0, 16, cache=cache, max_concurrency=1)
    np.testing.assert_array_equal(decoded, plane[:16])


def test_fixed_sample_draws_do_not_starve_mosaic_cutouts_behind_non_mosaic_rows(tmp_path, monkeypatch):
    mosaic_root = tmp_path / "mer"
    # 2 tiles -> 6 clean Euclid rows + 2 flagged rows; add 2 more flagged -> 4 flagged rows (>= rows_per_draw=4).
    # Starving mosaic rows behind non-mosaic rows would fill all 4 slots with flagged rows and emit 0 images.
    df = _write_synthetic_euclid_tiles(mosaic_root, [(102000071, 25.0, 5.0, 24.5), (102000072, 25.4, 5.0, 24.5)])
    df = df[df["object_id"] % 10 != 9].reset_index(drop=True)  # drop out-of-bounds edge rows
    flagged = df[df["det_quality_flag"] == 4].iloc[[0]]
    df = pd.concat([df, flagged.assign(object_id=1020000710 + 101), flagged.assign(object_id=1020000710 + 102)], ignore_index=True)
    df["ebv_val"] = 0.05
    hats_dir = tmp_path / "euclid_val_scalars_hats"
    from_dataframe(df, catalog_name="euclid", lowest_order=5, margin_threshold=None).write_catalog(
        hats_dir, as_collection=False, progress_bar=False, should_write_skymap=False
    )
    spec = {
        "anchors": [{
            "name": "euclid", "draw_weight": 1, "repo": str(hats_dir),
            "decoder": "euclid_mer_mosaic", "record_key": "euclid_image",
            "scalar_columns": {"ebv": "ebv_val"},
            "mosaic": {"root": str(mosaic_root), "ring_tiles": 1, "prefetch_tiles": 1, "draw_size": 4},
        }],
        "catalogs": [],
        "split": "validation",
    }
    monkeypatch.setattr(streaming, "_split_sky", lambda split: streaming._data_coverage(
        streaming.open_catalog(str(hats_dir))
    ))
    config = AstroPT3Config(modalities=[
        *EUCLID_MODALITIES,
        {"name": "ebv", "family": "scalar", "source": "euclid", "record_keys": ["ebv"],
         "input_size": 1, "patch_size": 1, "max_positions": 1},
    ])
    stream = streaming.CatalogStream(spec, config)
    with closing(stream.draws(seed=76, rank=0, worker_id=0, rows_per_draw=4)) as draws:
        _, recs = next(draws)
        items = list(recs)
    assert len(items) == 4
    assert sum("euclid_image" in r for r in items) >= 2

    # Direct order check: clean rows before flagged rows yield 100% mosaic cutouts without over-fetching.
    ordered = pd.concat([df[df["det_quality_flag"] == 0].iloc[:3], df[df["det_quality_flag"] == 4].iloc[:3]], ignore_index=True)
    calls: list[tuple[object, int]] = []
    mcfg = mstream.normalize_mosaic_config({"root": str(mosaic_root)}, "euclid_mer_mosaic")

    def fake_fetch(tid, sub):
        calls.append((tid, len(sub)))
        return [{"tile": tid, "id": oid} for oid in sub["object_id"].tolist()]

    with closing(mstream._fixed_sample_draws(
        iter([ordered]), mcfg=mcfg, fetch_tile=fake_fetch, keep_non_mosaic=True,
        rows_per_draw=3, stop_event=threading.Event(),
    )) as fixed:
        batch = next(fixed)
    assert len(batch) == 3 and all(r["tile"] is not None for r in batch)
    assert sum(n for _, n in calls) == 3

    # Nullable PyArrow quality flags (<NA>) must be treated as False (not dropped or crashing validation).
    na_df = pd.DataFrame({
        "object_id": [1, 2, 3],
        "tileid": pd.Series([102000071, 102000071, 102000071], dtype="int64[pyarrow]"),
        "ra": pd.Series([25.0, 25.01, 25.02], dtype="double[pyarrow]"),
        "dec": pd.Series([5.0, 5.01, 5.02], dtype="double[pyarrow]"),
        "vis_det": pd.Series([1, pd.NA, 1], dtype="int64[pyarrow]"),
        "det_quality_flag": pd.Series([0, 0, pd.NA], dtype="int64[pyarrow]"),
    })
    elig = mstream._eligible_mask(na_df, mcfg)
    assert elig.dtype == bool and elig.tolist() == [True, False, False]
    tasks = list(mstream._iter_tile_tasks(iter([na_df]), mcfg, keep_non_mosaic=True, rng=np.random.default_rng(0)))
    assert [(tid, sub["object_id"].tolist()) for tid, sub in tasks] == [(None, [2, 3]), (102000071, [1])]
    with closing(mstream._fixed_sample_draws(
        iter([na_df]), mcfg=mcfg, fetch_tile=fake_fetch, keep_non_mosaic=True,
        rows_per_draw=3, stop_event=threading.Event(),
    )) as fixed_na:
        na_batch = next(fixed_na)
    assert sorted((r["tile"] is not None, r["id"]) for r in na_batch) == [
        (False, 2), (False, 3), (True, 1),
    ]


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
    size = 160
    ra0, dec0 = 12.0, -30.0
    sci_hdr = _make_tan_header(ra0, dec0, size, 0.11, 25.2652, "F158")
    wcs = WCS(sci_hdr)
    raw_i16 = np.full((size, size), 100, dtype=np.int16)
    raw_i16[80, 80] = 250
    bscale, bzero = 0.25, 10.0  # expected physical values: 35.0 background, 72.5 at center
    hdu_primary = fits.PrimaryHDU()
    hdu_weight = fits.ImageHDU(data=np.ones((size, size), dtype=np.float32), name="WEIGHT")
    # Write unscaled int16 payload with explicit BSCALE/BZERO keywords so reader applies scaling.
    hdu_sci = fits.ImageHDU(data=raw_i16, header=sci_hdr, name="SCI")
    hdu_sci.header["BSCALE"] = bscale
    hdu_sci.header["BZERO"] = bzero
    tiles_root = tmp_path / "roman_tiles"
    (tiles_root / "tile42").mkdir(parents=True)
    fits.HDUList([hdu_primary, hdu_weight, hdu_sci]).writeto(
        tiles_root / "tile42" / "roman-f158.fits", overwrite=True
    )

    ra, dec = wcs.pixel_to_world_values(80.0, 80.0)
    df = pd.DataFrame([{"object_id": "rom-1", "ra": float(ra), "dec": float(dec), "skycell": "tile42"}])
    hats_dir = tmp_path / "roman_hats"
    from_dataframe(df, catalog_name="roman", lowest_order=5, margin_threshold=None).write_catalog(
        hats_dir, as_collection=False, progress_bar=False, should_write_skymap=False
    )
    spec = {
        "anchors": [{
            "name": "roman", "draw_weight": 1, "repo": str(hats_dir),
            "decoder": "roman_wfi_mosaic", "record_key": "roman_image",
            "mosaic": {
                "root": str(tiles_root),
                "layout": "template",
                "path_template": "{root}/{tileid}/{band}.fits",
                "bands": ["roman-f158"],
                "tile_column": "skycell",
                "ring_tiles": 1,
                "prefetch_tiles": 1,
                "draw_size": 1,
            },
        }],
        "catalogs": [],
    }
    config = AstroPT3Config(modalities=[{
        "name": "roman_f158", "family": "image", "source": "roman", "record_keys": ["roman_image"],
        "band": "roman-f158", "input_size": 64, "patch_size": 8, "max_positions": 144, "image_crop": 96,
    }])
    stream = streaming.CatalogStream(spec, config)
    with closing(stream.draws(seed=0, rank=0, worker_id=0)) as draws:
        _, recs = next(draws)
        items = list(recs)
    assert len(items) == 1
    flux = items[0]["roman_image"]["flux"]
    assert flux.shape == (1, 96, 96)
    assert float(flux[0, 48, 48]) == pytest.approx(250 * bscale + bzero)
    assert float(flux[0, 10, 10]) == pytest.approx(100 * bscale + bzero)

    # The trainer can use the same FITS layout with a separately selected held-out sky.
    panel_path = tmp_path / "roman_validation.yaml"
    panel_path.write_text(yaml.safe_dump({**spec, "split": "validation"}))
    monkeypatch.setenv("ASTROPT3_VALIDATION_CATALOGS", str(panel_path))
    monkeypatch.setattr(streaming, "_split_sky", lambda split: streaming._data_coverage(
        streaming.open_catalog(str(hats_dir))
    ))
    ids, shards = load_validation_panel(config, 1, 1024, 1, 1)
    assert ids == ["roman:rom-1"]
    assert shards[0][0]["roman_f158_values"].shape == (144, 64)


@pytest.mark.parametrize("reason", ["empty", "flagged", "no_cutouts"])
def test_mosaic_training_bounds_draws_without_records(monkeypatch, reason):
    monkeypatch.setattr(mstream, "_MAX_EMPTY_FRAMES", 3)
    spec = {
        "anchors": [{
            "name": "euclid", "draw_weight": 1, "repo": "/tmp/hats",
            "decoder": "euclid_mer_mosaic", "record_key": "euclid_image",
            "mosaic": {"root": "/tmp/mer", "ring_tiles": 1, "draw_size": 1},
        }],
        "catalogs": [],
    }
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


def test_tile_shuffle_ring_bounds_active_ring_signals_stop_and_classifies_s3_errors():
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

    # Ring must never grow beyond ring_tiles active buckets even when prefetch futures finish early.
    ring_bounded = mstream.TileShuffleRing(
        iter([(i, None) for i in range(6)]),
        lambda tid, _: [{"id": tid * 10 + j} for j in range(3)],
        ring_tiles=2,
        prefetch_tiles=2,
        seed=0,
    )
    try:
        first = next(ring_bounded)
        assert "id" in first
        assert len(ring_bounded._ring) <= 2
    finally:
        ring_bounded.close()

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


def test_mosaic_config_validation_rejects_bad_configs():
    default_cfg = mstream.normalize_mosaic_config({"root": "/tmp"}, "euclid_mer_mosaic")
    assert default_cfg.max_objects_per_tile == mstream.DEFAULT_MAX_OBJECTS_PER_TILE
    assert mstream.normalize_mosaic_config(
        {"root": "/tmp", "max_objects_per_tile": None}, "euclid_mer_mosaic"
    ).max_objects_per_tile is None

    with pytest.raises(ValueError, match="mosaic.bands"):
        mstream.normalize_mosaic_config({"root": "/tmp", "bands": ["unknown-x"]}, "euclid_mer_mosaic")
    with pytest.raises(ValueError, match="Euclid MER"):
        mstream.normalize_mosaic_config({"root": "/tmp", "bands": ["des-g"]}, "euclid_mer_mosaic")
    with pytest.raises(ValueError, match="path_template"):
        mstream.normalize_mosaic_config({"root": "/tmp", "bands": ["roman-f158"]}, "roman_wfi_mosaic")
    with pytest.raises(ValueError, match="cache_max_bytes"):
        mstream.normalize_mosaic_config({"root": "/tmp", "cache_dir": "/tmp/c"}, "euclid_mer_mosaic")
    with pytest.raises(ValueError, match="tile_column"):
        mstream.normalize_mosaic_config({"root": "/tmp", "tile_column": ""}, "euclid_mer_mosaic")
    with pytest.raises(ValueError, match="quality_filter"):
        mstream.normalize_mosaic_config({"root": "/tmp", "quality_filter": "yes"}, "euclid_mer_mosaic")
    with pytest.raises(ValueError, match="unknown fields"):
        mstream.normalize_mosaic_config({"root": "/tmp", "chunk_bytes": 1024}, "euclid_mer_mosaic")
    # Modality requesting a band omitted from mosaic.bands must fail at CatalogStream init.
    bad_spec = {
        "anchors": [{
            "name": "euclid", "draw_weight": 1, "repo": "/tmp/hats",
            "decoder": "euclid_mer_mosaic", "record_key": "euclid_image",
            "mosaic": {"root": "/tmp/mer", "bands": ["euclid-vis"]},
        }],
        "catalogs": [],
    }
    with pytest.raises(ValueError, match="not configured in mosaic.bands"):
        streaming.CatalogStream(bad_spec, AstroPT3Config(modalities=EUCLID_MODALITIES))


@pytest.mark.network
def test_live_euclid_dr1_s3_tile_slice_smoke():
    """Live anonymous S3 smoke test against NASA IRSA Euclid DR1 HATS + MER FITS."""
    spec = {
        "anchors": [{
            "name": "euclid",
            "draw_weight": 1,
            "repo": "s3://nasa-irsa-euclid-dr1/contributed/dr1/hats/reformatted_catalogs/mer_catalogue_wide_survey",
            "decoder": "euclid_mer_mosaic",
            "record_key": "euclid_image",
            "mosaic": {
                "root": "s3://nasa-irsa-euclid-dr1/dr1/MER",
                "ring_tiles": 1,
                "prefetch_tiles": 1,
                "min_initial_tiles": 1,
                "max_objects_per_tile": 8,
                "draw_size": 4,
            },
        }],
        "catalogs": [],
    }
    config = AstroPT3Config(modalities=EUCLID_MODALITIES)
    dataset = loader.PackedMicroBatches(config, micro_batch_size=1, seq_len=1024, catalog_stream=spec, seed=0)
    with closing(iter(dataset)) as batches:
        flat = next(batches)
    for mod_name in ("euclid_vis", "euclid_y", "euclid_j", "euclid_h"):
        assert flat[f"{mod_name}_values"].shape == (144, 64)
        assert torch.isfinite(flat[f"{mod_name}_values"]).all()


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

    kept, flux, mask, bands = tm.slice_mosaic_cutouts(
        {"roman-f106": img_uri},
        inside["ra"].to_numpy(),
        inside["dec"].to_numpy(),
        cutout_size=96,
        min_valid_fraction=0.5,
    )
    assert len(kept) >= 2
    assert bands == ["roman-f106"]
    assert flux.shape[1:] == (1, 96, 96)
    assert np.isfinite(flux).all()
