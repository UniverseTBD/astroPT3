"""Tests for fsspec non-HF catalogs, Euclid MER / Roman ASDF tile-mosaic streaming, and noise schedules (#137)."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from astropy.io import fits
from astropy.wcs import WCS
from legacy_fixture import make_record, nested_frame
from lsdb.loaders.dataframe.from_dataframe import from_dataframe

from astropt3 import AstroPT3Config, AstroPT3Model
from astropt3.data import catalog_stream as streaming
from astropt3.data import nanotron_loader as loader
from astropt3.data import tile_mosaic as tm
from astropt3.data.packing import ObjectSequencer
from astropt3.flows import pre_flow_noise_scale
from astropt3.modalities import jet_noise_fraction, noise_sigmas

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
    assert any(cache_dir.glob("*.bin"))

    # Check MAGZERO alignment: object 0 on tile 102000001 (ZP=24.5) and 102000002 (ZP=24.4) have matching VIS peak!
    by_id = {int(r["source_ids"]["euclid"]): r for r in records}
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

    fs, fpath = tm.open_fs_and_path(str(path))
    orig_cat = fs.cat_file
    bytes_read = 0

    def spy_cat(p, start=None, end=None, **kw):
        nonlocal bytes_read
        data = orig_cat(p, start=start, end=end, **kw)
        bytes_read += len(data)
        return data

    fs.cat_file = spy_cat
    info = tm.read_fits_plane_info(fs, fpath)
    strips = tm.read_fits_science_strips(fs, fpath, info, [(20, 116)])
    assert len(strips) == 1
    np.testing.assert_array_equal(strips[0][2], cube[0, 0, 20:116])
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


@pytest.mark.parametrize("compression", [None, "zlib"])
def test_asdf_roman_l3_selective_science_block_read_skips_dq_weight_context(tmp_path, compression):
    asdf = pytest.importorskip("asdf")
    path = tmp_path / f"roman_wfi_{compression or 'raw'}.asdf"
    size = 160
    sci = (np.arange(size * size, dtype=np.float32).reshape(size, size) / 100.0 + 1.0)
    # Place dq/weight/err/context BEFORE and AFTER data so the reader must jump straight to data!
    tree = {
        "roman": {
            "dq": np.full((size, size), 7, dtype=np.uint32),
            "weight": np.ones((size, size), dtype=np.float32),
            "data": sci,
            "err": np.full((size, size), 0.05, dtype=np.float32),
            "context": np.zeros((4, size, size), dtype=np.uint32),
            "meta": {
                "instrument": {"optical_element": "F158"},
                "wcsinfo": {
                    "ra_ref": 10.0,
                    "dec_ref": -20.0,
                    "crpix1": size / 2.0,
                    "crpix2": size / 2.0,
                    "pixel_scale": 0.11,
                },
            },
        }
    }
    af = asdf.AsdfFile(tree)
    if compression:
        af.write_to(path, all_array_compression=compression)
    else:
        af.write_to(path)

    fs, fpath = tm.open_fs_and_path(str(path))
    orig_cat = fs.cat_file
    reads: list[tuple[int | None, int | None, int]] = []

    def spy_cat(p, start=None, end=None, **kw):
        data = orig_cat(p, start=start, end=end, **kw)
        reads.append((start, end, len(data)))
        return data

    fs.cat_file = spy_cat
    info = tm.read_asdf_plane_info(fs, fpath)
    assert (info.width, info.height) == (size, size)
    assert info.wcs is not None
    strips = tm.read_asdf_science_strips(fs, fpath, info, [(32, 128)])
    if compression is None:
        np.testing.assert_array_equal(strips[0][2], sci[32:128])
        # Uncompressed file has 8 blocks of 160x160x4 = 819 KB; reading 96 rows skips dq/weight/err/context!
        assert sum(r[2] for r in reads) < path.stat().st_size * 0.25
    else:
        np.testing.assert_array_equal(strips[0][2], sci)

    # Full slice_mosaic_cutouts through WCS works identically on .asdf files.
    kept, flux, mask, bands = tm.slice_mosaic_cutouts(
        {"roman-f158": str(path)}, np.array([10.0]), np.array([-20.0]), cutout_size=96
    )
    assert kept.tolist() == [0]
    assert bands == ["roman-f158"] and flux.shape == (1, 1, 96, 96) and not mask.any()
    # FITS CRPIX=(80, 80) is 1-based -> 0-based pixel (79, 79) lands at cutout center (48, 48).
    assert float(flux[0, 0, 48, 48]) == pytest.approx(float(sci[79, 79]), rel=1e-5)


def test_bounded_file_cache_lru_eviction(tmp_path):
    cache = tm.BoundedFileCache(tmp_path / "ring", max_bytes=200)
    k1, k2, k3 = cache.key_for("u", "1"), cache.key_for("u", "2"), cache.key_for("u", "3")
    cache.put(k1, b"a" * 90)
    cache.put(k2, b"b" * 90)
    assert cache.get(k1) == b"a" * 90  # refreshes k1 mtime -> k2 becomes oldest
    cache.put(k3, b"c" * 90)  # total 270 > 200 -> evicts oldest
    remaining = [p.stat().st_size for p in (tmp_path / "ring").glob("*.bin")]
    assert sum(remaining) <= 200
    assert cache.get(k3) == b"c" * 90


def test_mosaic_config_validation_rejects_bad_configs():
    with pytest.raises(ValueError, match="mosaic.bands"):
        tm.normalize_mosaic_config({"root": "/tmp", "bands": ["unknown-x"]}, "euclid_mer_mosaic")
    with pytest.raises(ValueError, match="path_template"):
        tm.normalize_mosaic_config({"root": "/tmp", "bands": ["roman-f158"]}, "roman_wfi_mosaic")
    with pytest.raises(ValueError, match="cache_max_bytes"):
        tm.normalize_mosaic_config({"root": "/tmp", "cache_dir": "/tmp/c"}, "euclid_mer_mosaic")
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


def test_jet_noise_fraction_monotonic_across_midtraining_branches():
    # Standard fresh run [0, 100k].
    assert jet_noise_fraction(0, 100_000) == pytest.approx(0.0)
    assert jet_noise_fraction(80_000, 100_000) == pytest.approx(0.80)
    assert jet_noise_fraction(100_000, 100_000) == pytest.approx(1.0)

    # Branching from 80k/100k plateau to 120k must NEVER snap backward to 80k/120k = 0.667!
    steps = [80_000, 85_000, 100_000, 110_000, 120_000]
    fracs = [jet_noise_fraction(s, 120_000, branch_step=80_000, branch_frac=0.80) for s in steps]
    assert fracs == pytest.approx([0.80, 0.825, 0.90, 0.95, 1.0])
    assert all(a <= b for a, b in zip(fracs[:-1], fracs[1:], strict=True))
    # Pre-flow cosine scale and latent noise sigma both stay monotonically non-increasing.
    pre_scales = [pre_flow_noise_scale(f) for f in fracs]
    lat_sigmas = [noise_sigmas(f, 0.1, 0.0, True)[1] for f in fracs]
    assert all(a >= b for a, b in zip(pre_scales[:-1], pre_scales[1:], strict=True))
    assert all(a >= b for a, b in zip(lat_sigmas[:-1], lat_sigmas[1:], strict=True))
    assert pre_scales[0] == pytest.approx(pre_flow_noise_scale(0.80))
    assert lat_sigmas[0] == pytest.approx(0.020)

    # Cooled continuation from 100k pins frac=1.0 (zero noise).
    for s in (100_000, 110_000, 150_000):
        assert jet_noise_fraction(s, 150_000, branch_step=100_000, branch_frac=1.0) == 1.0
        assert noise_sigmas(1.0, 0.1, 0.0, True) == (0.0, 0.0)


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

    fs_img, img_path = tm.open_fs_and_path(img_uri)
    info = tm.read_fits_plane_info(fs_img, img_path)
    # Pick 4 truth galaxies that fall inside this coadd tile's WCS footprint.
    corners_ra, corners_dec = info.wcs.pixel_to_world_values([100, info.width - 100], [100, info.height - 100])
    ra_lo, ra_hi = float(min(corners_ra)), float(max(corners_ra))
    dec_lo, dec_hi = float(min(corners_dec)), float(max(corners_dec))

    fs_cat, cat_path = tm.open_fs_and_path(cat_uri)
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
