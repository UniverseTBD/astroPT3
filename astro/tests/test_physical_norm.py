"""Physical band-registry image normalization (data/band_registry.py)."""

import math

import pytest
import torch
from test_model import single_band_config as single_band_config

from astropt3.data.band_registry import (
    _DIV_FACTOR,
    BAND_REGISTRY,
    RGB_SCALE,
    clamp_flux,
    physical_inverse,
    physical_normalize,
    rescale_factors,
)

DES_BANDS = ["des-g", "des-r", "des-z"]


def test_registry_constants():
    # DES is the reference scale -> identity rescale.
    assert rescale_factors("des-g") == (1.0, 1.0)
    for band in BAND_REGISTRY:
        zpscale, pxscale = rescale_factors(band)
        assert math.isfinite(zpscale) and zpscale > 0, band
        assert math.isfinite(pxscale) and pxscale > 0, band
        cf = clamp_flux(band)
        assert math.isfinite(cf) and cf > 0, band


@pytest.mark.parametrize("band", BAND_REGISTRY)
def test_zero_point_conversion_preserves_ab_magnitude(band):
    zp, _, _ = BAND_REGISTRY[band]
    # A 22.5 AB-mag source is one nanomaggy, regardless of the native zero point.
    native_flux = 10 ** ((zp - 22.5) / 2.5)
    zpscale, _ = rescale_factors(band)
    assert native_flux * zpscale == pytest.approx(1.0)


def test_hsc_native_dn_normalization_and_inverse():
    bands = [f"hsc-{band}" for band in "grizy"]
    flux = torch.ones(5, 2, 2, dtype=torch.float64)
    nmgy = 10 ** ((22.5 - 27.0) / 2.5) * (0.262 / 0.168) ** 2
    expected = torch.full_like(flux, math.asinh(nmgy / _DIV_FACTOR))
    actual = physical_normalize(flux, bands)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(physical_inverse(actual, bands), flux)


def test_normalize_des_is_arcsinh_over_divisor():
    torch.manual_seed(0)
    flux = torch.randn(3, 8, 8) * 0.05  # nMgy-scale, below the ~398 nMgy clamp
    out = physical_normalize(flux, DES_BANDS)
    assert torch.allclose(out, torch.arcsinh(flux / _DIV_FACTOR))
    assert torch.isfinite(out).all()
    # output is bounded by the compressed bright ceiling
    ceiling = math.asinh(clamp_flux("des-g") / _DIV_FACTOR)
    assert out.abs().max() <= ceiling


def test_raw_bands_rescale_and_roundtrip():
    flux = torch.linspace(0.0, 1.0, 48, dtype=torch.float64).reshape(3, 4, 4)
    rgb = ["rgb-r", "rgb-g", "rgb-b"]
    out = physical_normalize(flux, rgb)
    torch.testing.assert_close(out, flux * RGB_SCALE)
    assert out[0, 0, 0].item() == 0.0  # preserves zero so noise_fill never fires on nonzero RGB
    torch.testing.assert_close(physical_inverse(out, rgb), flux)


def test_unknown_band_raises():
    flux = torch.randn(1, 4, 4)
    with pytest.raises(NotImplementedError, match="euclid-g"):
        physical_normalize(flux, ["euclid-g"])
    with pytest.raises(NotImplementedError, match="euclid-g"):
        physical_inverse(flux, ["euclid-g"])


def test_empty_band_list_passes_through():
    # all(...) is vacuously True on [] -> nothing to key the physics on
    flux = torch.randn(3, 4, 4)
    assert physical_normalize(flux, []) is flux


def test_roundtrip_below_clamp_is_exact_and_clamp_is_lossy():
    torch.manual_seed(0)
    flux = torch.randn(3, 8, 8).double() * 10  # well below the DES ~398 nMgy clamp
    back = physical_inverse(physical_normalize(flux, DES_BANDS), DES_BANDS)
    assert torch.allclose(back, flux, atol=1e-9)

    bright = torch.full((3, 2, 2), 2 * clamp_flux("des-g"), dtype=torch.float64)
    clipped = physical_inverse(physical_normalize(bright, DES_BANDS), DES_BANDS)
    assert torch.allclose(clipped, torch.full_like(bright, clamp_flux("des-g")))


def test_non_default_divisor_changes_output_and_roundtrips():
    torch.manual_seed(0)
    flux = torch.randn(3, 8, 8).double() * 0.05
    default = physical_normalize(flux, DES_BANDS)
    moved = physical_normalize(flux, DES_BANDS, divisor=0.5)
    assert not torch.allclose(default, moved)  # the knob actually acts
    back = physical_inverse(moved, DES_BANDS, divisor=0.5)
    assert torch.allclose(back, flux, atol=1e-9)


def test_sequencer_uses_config_divisor(single_band_config):
    """config.image_norm_divisor must reach the sequencer's normalization."""
    from legacy_fixture import make_record

    from astropt3 import AstroPT3Config
    from astropt3.data.packing import IMAGE_CROP, ObjectSequencer
    from astropt3.tokenization import antispiralise, patchify_image

    record = make_record(3)
    moved_config = AstroPT3Config(
        **{**single_band_config.to_dict(), "image_norm_divisor": 0.5}
    )
    seq = ObjectSequencer(moved_config).build(record)
    flux = torch.as_tensor(record["image"]["flux"])
    h, w = flux.shape[-2:]
    top, left = (h - IMAGE_CROP) // 2, (w - IMAGE_CROP) // 2
    g = record["image"]["band"].index("des-g")
    flux = flux[g : g + 1, top : top + IMAGE_CROP, left : left + IMAGE_CROP]
    expected = patchify_image(physical_normalize(flux, ["des-g"], divisor=0.5), 8)
    # undo the config's spiral patch order before comparing to raster patchify
    patches = seq.values["legacy_north_g"]
    actual = antispiralise(patches) if moved_config.spiral else patches
    assert torch.allclose(actual, expected)
    default_seq = ObjectSequencer(single_band_config).build(record)
    assert not torch.allclose(patches, default_seq.values["legacy_north_g"])


@pytest.mark.parametrize("band", ["euclid-vis", "euclid-y", "euclid-j", "euclid-h"])
def test_euclid_bands_roundtrip_and_4d_metadata(band):
    from astropt3.data.band_registry import band_4d_metadata

    pixel_scale, lam_eff, dlam, psf_fwhm, noise_sigma = band_4d_metadata("euclid", band)
    assert pixel_scale == pytest.approx(0.10 if band == "euclid-vis" else 0.30)
    assert 5000.0 < lam_eff < 20000.0 and dlam > 1000.0
    assert 0.10 < psf_fwhm < 0.50 and 0.10 < noise_sigma < 1.0

    torch.manual_seed(7)
    raw = torch.randn(1, 8, 8, dtype=torch.float64) * 5.0
    norm = physical_normalize(raw, [band])
    assert torch.isfinite(norm).all()
    torch.testing.assert_close(physical_inverse(norm, [band]), raw, atol=1e-8, rtol=1e-8)


def test_euclid_nir_3x3_flux_sum_preserves_surface_brightness():
    import numpy as np

    from astropt3.data.tile_mosaic import downsample_flux_sum

    # Uniform flux per 0.10" MER subpixel; 3x3 sum gives 9x flux per 0.30" native pixel.
    raw_010 = np.full((288, 288), 2.5, dtype=np.float32)
    valid = np.ones((288, 288), dtype=bool)
    down_030, mask = downsample_flux_sum(raw_010, valid, factor=3)
    assert down_030.shape == (96, 96) and not mask.any()
    assert np.allclose(down_030, 22.5)
    # Surface brightness in LegacySurvey nanomaggies per 0.262" ref pixel is invariant!
    zp_y = BAND_REGISTRY["euclid-y"][0]
    sb_from_010 = 2.5 * (10 ** ((22.5 - zp_y) / 2.5)) * (0.262 / 0.10) ** 2
    zpscale, pxscale = rescale_factors("euclid-y")
    sb_from_030 = float(down_030[0, 0]) * zpscale * pxscale
    assert sb_from_030 == pytest.approx(sb_from_010, rel=1e-6)


@pytest.mark.parametrize(
    "band",
    ["roman-f062", "roman-f087", "roman-f106", "roman-f129", "roman-f146", "roman-f158", "roman-f184", "roman-f213"],
)
def test_roman_wfi_bands_mjy_sr_calibration_and_roundtrip(band):
    from astropt3.data.band_registry import band_4d_metadata

    pixel_scale, lam_eff, dlam, psf_fwhm, noise_sigma = band_4d_metadata("roman", band)
    assert pixel_scale == pytest.approx(0.11)
    assert 5000.0 < lam_eff < 23000.0 and dlam > 1000.0 and 0.05 < psf_fwhm < 0.25 and noise_sigma > 0
    # 1 MJy/sr integrated over one 0.262" reference pixel in AB nanomaggies.
    omega_ref = (0.262 * math.pi / 648_000.0) ** 2
    expected_nmgy = omega_ref * 1e6 / 3631.0 * 1e9  # 1 nMgy = 3.631e-6 Jy -> 1e6 Jy / 3631 Jy * 1e9 nMgy/Mgy
    zpscale, pxscale = rescale_factors(band)
    assert zpscale * pxscale == pytest.approx(expected_nmgy, rel=1e-4)
    sample = torch.tensor([[[0.5, 2.0], [-0.1, 10.0]]], dtype=torch.float64)
    torch.testing.assert_close(physical_inverse(physical_normalize(sample, [band]), [band]), sample, atol=1e-8, rtol=1e-8)
