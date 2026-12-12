"""Physical per-band constants and normalization for the image modality.

Ported from galactiktok (branch ``feat/norm``,
``models/image_transformer/band_registry.py`` + the tokenizer's
``_normalize``/``_physical_factors``/``decode`` methods). Source of truth for
the constants is the **surveys' own documentation**, not any external model.
Each band carries a magnitude zeropoint, pixel scale, and a bright-star
magnitude ``m_bright``; the pipeline uses these to rescale raw survey flux to
a common LegacySurvey nanomaggies scale and to clamp survey-flagged bright
pixels.

Everything is keyed to LegacySurvey: nanomaggies with AB zeropoint 22.5 and
0.262 arcsec/pixel (``m_AB = 22.5 - 2.5*log10(flux_nmgy)``).

Records with bands that are all in :data:`RAW_BANDS` skip physical flux
calibration and are multiplied by :data:`RGB_SCALE` (invertibly in
:func:`physical_inverse`) so their token scale matches arcsinh-normalized
physical bands; records mixing RAW and registry bands raise (not a real case
for us — records are all-``des-*`` or all-``rgb-*``).

Constants and citations
------------------------
DES / LegacySurvey (``des-g/r/i/z``)
    zeropoint 22.5, pixel scale 0.262 arcsec/pix (reference scale, identity
    rescale). ``m_bright = 16.0`` from the LegacySurvey ``MEDIUM`` bright-star
    mask (Gaia DR2 ``phot_g_mean_mag < 16``), the full extent of masked stars.
    https://www.legacysurvey.org/dr9/external/ (BRIGHT = G<13, MEDIUM = G<16).

HSC PDR3 (``hsc-g/r/i/z/y``)
    zeropoint 27.0, pixel scale 0.168 arcsec/pix (hsc-release coadd docs).
    ``m_bright = 18.0`` all bands: PDR3 defines the mask "for stars brighter
    than 18mag in each HSC broad-band filter".
    https://hsc-release.mtk.nao.ac.jp/doc/index.php/bright-star-masks__pdr3/
    https://hsc-release.mtk.nao.ac.jp/doc/index.php/faq__pdr3/ (27 mag/DN).

JWST NIRCam, GOODS-South (``jwst-f090w`` ... ``jwst-f444w``)
    zeropoint 28.9. Pixel scale 0.02 (short-wave f090..f200) / 0.04 (long-wave
    f277..f444) arcsec/pix per the ADR.  ``m_bright`` is the NIRCam full-frame
    saturation magnitude (K-mag Vega, G2V star, ~80% full well) per filter,
    from the NIRCam sensitivity/saturation tables.
    http://ircamera.as.arizona.edu/nircam/in_sensitivity.php
    GOODS-South is a deep field with no bright stars, so this clamp is a safety
    ceiling that effectively never fires. Two accepted approximations: the
    quoted magnitude is K-mag Vega of a G2V star (not in-filter AB), and the
    0.02/0.04 pixel scales are the ADR values — verify against the parquet
    ``image.scale`` field, since the 7 bands share one 96x96 grid and so may
    share a single common pixel scale.

Euclid DR1 MER (``euclid-vis``, ``euclid-y``, ``euclid-j``, ``euclid-h``)
    Nominal DR1 MER background-subtracted mosaic AB zeropoints from FITS
    ``MAGZERO`` (``VIS = 24.5`` in ``ADU/s``, ``Y = 29.8``, ``J = 30.1``,
    ``H = 30.0`` in ``ELECTRON/s``; per-tile ``MAGZERO`` variations such as
    ``VIS = 24.4`` are rescaled to the nominal registry zeropoint at slice time).
    Native pixel scales are ``0.10"/pix`` for VIS and ``0.30"/pix`` for NISP
    ``Y/J/H`` (MER resamples NIR onto VIS's ``0.10"`` grid; the tile slicer
    sums 3x3 blocks back to native ``0.30"/pix`` so total flux is conserved and
    ``rescale_factors`` preserves surface brightness). ``m_bright`` is the
    detector saturation ceiling (``15.5`` VIS, ``14.5`` NISP).
    https://irsa.ipac.caltech.edu/data/Euclid/docs/overview_dr1.html

Roman WFI (``roman-f062`` ... ``roman-f213``)
    Level-3 ``romancal`` mosaics are calibrated in ``MJy/sr`` at ``0.11"/pix``.
    On a ``0.11"`` pixel, ``1 MJy/sr`` equals ``(0.11 * pi / 648000)^2 * 1e6 /
    3631 = 7.8327e-11`` of 3631 Jy, i.e. AB zeropoint ``25.2652``; multiplying
    by ``pxscale = (0.262 / 0.11)^2`` yields exact nanomaggies per ``0.262"``
    reference pixel. Filter pivot wavelengths and equivalent widths come from
    the STScI WFI Optical Elements table; ``m_bright = 15.0`` is a placeholder
    saturation ceiling until on-orbit calibration products land in 2027.
    https://roman-docs.stsci.edu/roman-instruments-home/wfi-imaging-mode-user-guide/wfi-design/wfi-optical-elements
"""

from __future__ import annotations

import math

import torch

LEGACYSURVEY_REFERENCE_ZP = 22.5
LEGACYSURVEY_REFERENCE_SCALE = 0.262  # arcsec/pixel

# arcsinh range-compression divisor (nanomaggies). See the galactiktok
# band_registry ADR: 0.01 nMgy puts the linear->log knee in the faint/sky
# regime so noise stays linear and galaxy light is log-compressed.
_DIV_FACTOR = 0.01

# band -> (zeropoint, pixel_scale_arcsec_per_pix, m_bright)
BAND_REGISTRY: dict[str, tuple[float, float, float]] = {
    # DES / LegacySurvey — reference scale, identity rescale.
    "des-g": (22.5, 0.262, 16.0),
    "des-r": (22.5, 0.262, 16.0),
    "des-i": (22.5, 0.262, 16.0),
    "des-z": (22.5, 0.262, 16.0),
    # HSC PDR3.
    "hsc-g": (27.0, 0.168, 18.0),
    "hsc-r": (27.0, 0.168, 18.0),
    "hsc-i": (27.0, 0.168, 18.0),
    "hsc-z": (27.0, 0.168, 18.0),
    "hsc-y": (27.0, 0.168, 18.0),
    # JWST NIRCam short-wave (0.02"/pix).
    "jwst-f090w": (28.9, 0.02, 15.35),
    "jwst-f115w": (28.9, 0.02, 15.47),
    "jwst-f150w": (28.9, 0.02, 15.63),
    "jwst-f200w": (28.9, 0.02, 15.11),
    # JWST NIRCam long-wave (0.04"/pix).
    "jwst-f277w": (28.9, 0.04, 15.48),
    "jwst-f356w": (28.9, 0.04, 14.76),
    "jwst-f444w": (28.9, 0.04, 13.82),
    # Euclid DR1 MER (VIS 0.10"/pix; NISP Y/J/H native 0.30"/pix after 3x3 flux sum).
    "euclid-vis": (24.5, 0.10, 15.5),
    "euclid-y": (29.8, 0.30, 14.5),
    "euclid-j": (30.1, 0.30, 14.5),
    "euclid-h": (30.0, 0.30, 14.5),
    # Roman WFI Level-3 mosaics (MJy/sr at 0.11"/pix -> AB ZP 25.2652).
    # shortcut: placeholder m_bright=15.0 and MJy/sr ZP until 2027 on-orbit calibration lands.
    "roman-f062": (25.2652, 0.11, 15.0),
    "roman-f087": (25.2652, 0.11, 15.0),
    "roman-f106": (25.2652, 0.11, 15.0),
    "roman-f129": (25.2652, 0.11, 15.0),
    "roman-f146": (25.2652, 0.11, 15.0),
    "roman-f158": (25.2652, 0.11, 15.0),
    "roman-f184": (25.2652, 0.11, 15.0),
    "roman-f213": (25.2652, 0.11, 15.0),
}

# Physical bandpass and static survey-typical observing conditions for unified 4D
# conditioning (#119): (lam_eff_A, dlam_A, psf_fwhm_arcsec, noise_sigma).
# Filter centers/widths come from survey docs (BASS/MzLS, DECam, HSC PDR3, NIRCam);
# noise_sigma matches the calibrated sky-noise floors in docs/jetformer-flow.md.
# shortcut: static survey-typical seeing and sky noise; upgrade to per-object
# psf_fwhm and psfdepth once catalog_stream projects them into image payloads.
_SURVEY_BAND_4D_METADATA: dict[tuple[str | None, str], tuple[float, float, float, float]] = {
    # Legacy North: BASS g/r (Bok 2.3m) + MzLS z (Mayall 4m)
    ("legacy_north", "des-g"): (4770.0, 1480.0, 1.60, 0.21),
    ("legacy_north", "des-r"): (6380.0, 1420.0, 1.45, 0.37),
    ("legacy_north", "des-z"): (9180.0, 1480.0, 1.15, 1.08),
    # Legacy South: DECam g/r/i/z (Blanco 4m)
    ("legacy_south", "des-g"): (4810.0, 1470.0, 1.29, 0.15),
    ("legacy_south", "des-r"): (6420.0, 1480.0, 1.18, 0.14),
    ("legacy_south", "des-i"): (7840.0, 1470.0, 1.11, 0.45),
    ("legacy_south", "des-z"): (9160.0, 1470.0, 1.07, 0.64),
    # Default fallbacks keyed by band label alone
    (None, "des-g"): (4810.0, 1470.0, 1.35, 0.18),
    (None, "des-r"): (6420.0, 1480.0, 1.25, 0.25),
    (None, "des-i"): (7840.0, 1470.0, 1.11, 0.45),
    (None, "des-z"): (9160.0, 1470.0, 1.10, 0.80),
    # HSC PDR3 (Subaru 8.2m)
    (None, "hsc-g"): (4754.0, 1390.0, 0.77, 0.15),
    (None, "hsc-r"): (6222.0, 1500.0, 0.76, 0.20),
    (None, "hsc-i"): (7761.0, 1550.0, 0.61, 0.32),
    (None, "hsc-z"): (8908.0, 780.0, 0.68, 0.49),
    (None, "hsc-y"): (9761.0, 800.0, 0.68, 0.93),
    # JWST NIRCam (diffraction-limited PSF FWHM)
    (None, "jwst-f090w"): (9020.0, 1940.0, 0.033, 0.30),
    (None, "jwst-f115w"): (11540.0, 2250.0, 0.040, 0.30),
    (None, "jwst-f150w"): (15010.0, 3180.0, 0.050, 0.30),
    (None, "jwst-f200w"): (19890.0, 4570.0, 0.066, 0.30),
    (None, "jwst-f277w"): (27620.0, 6830.0, 0.092, 0.30),
    (None, "jwst-f356w"): (35680.0, 7810.0, 0.116, 0.30),
    (None, "jwst-f444w"): (44080.0, 10290.0, 0.145, 0.30),
    # Euclid DR1 MER (VIS 0.16" PSF; NISP Y/J/H mosaic PSF; DR1 Wide sky-noise floors)
    (None, "euclid-vis"): (7150.0, 3500.0, 0.16, 0.26),
    (None, "euclid-y"): (10810.0, 2630.0, 0.33, 0.34),
    (None, "euclid-j"): (13670.0, 3520.0, 0.36, 0.30),
    (None, "euclid-h"): (17710.0, 4560.0, 0.38, 0.31),
    # Roman WFI (STScI pivot wavelength, equivalent width, diffraction-limited PSF FWHM)
    (None, "roman-f062"): (6291.0, 1856.0, 0.080, 0.30),
    (None, "roman-f087"): (8696.0, 1490.0, 0.095, 0.30),
    (None, "roman-f106"): (10567.0, 1823.0, 0.110, 0.30),
    (None, "roman-f129"): (12901.0, 2223.0, 0.125, 0.30),
    (None, "roman-f146"): (14429.0, 7712.0, 0.135, 0.30),
    (None, "roman-f158"): (15744.0, 2644.0, 0.145, 0.30),
    (None, "roman-f184"): (18415.0, 2229.0, 0.165, 0.30),
    (None, "roman-f213"): (21226.0, 2335.0, 0.185, 0.30),
}


def band_4d_metadata(
    source: str | None, band: str
) -> tuple[float, float, float, float, float]:
    """Return ``(pixel_scale_arcsec, lam_eff_A, dlam_A, psf_fwhm_arcsec, noise_sigma)``."""
    validate_physical_bands([band])
    meta = _SURVEY_BAND_4D_METADATA.get((source, band)) or _SURVEY_BAND_4D_METADATA.get(
        (None, band)
    )
    if meta is None:
        raise NotImplementedError(
            f"4D metadata not registered for source={source!r}, band={band!r}"
        )
    _, pixel_scale, _ = BAND_REGISTRY[band]
    return pixel_scale, *meta


# Display-stretched 8-bit RGB composites scaled to [0, 1] skip physical flux
# calibration (no zeropoint rescale / clamp / arcsinh) and are multiplied by
# RGB_SCALE so token std (~0.78 vs ~0.155 unscaled) matches arcsinh-normalized
# physical bands under the shared JetFormer noise schedule and flow bounds.
# Named by channel (rgb-*), not by file format, since the encoding (PNG/JPG) is
# irrelevant once decoded to pixels. Deliberately separate from BAND_REGISTRY:
# unknown bands (e.g. euclid-g) must still raise.
RGB_CHANNELS = ("rgb-r", "rgb-g", "rgb-b")
RAW_BANDS = frozenset(RGB_CHANNELS)
RGB_SCALE = 5.0


def rescale_factors(band: str) -> tuple[float, float]:
    """Return ``(zpscale, pxscale)`` mapping raw flux to LegacySurvey nanomaggies.

    ``zpscale = 10**((22.5 - zp)/2.5)`` (zeropoint alignment),
    ``pxscale = (0.262 / pixel_scale)**2`` (per-pixel flux is proportional to
    pixel area; this rescales to a 0.262" reference pixel).
    """
    zp, pixel_scale, _ = BAND_REGISTRY[band]
    zpscale = 10 ** ((LEGACYSURVEY_REFERENCE_ZP - zp) / 2.5)
    pxscale = (LEGACYSURVEY_REFERENCE_SCALE / pixel_scale) ** 2
    return zpscale, pxscale


def clamp_flux(band: str) -> float:
    """Per-pixel bright clamp in nanomaggies: ``10**((22.5 - m_bright)/2.5)``."""
    _, _, m_bright = BAND_REGISTRY[band]
    return 10 ** ((LEGACYSURVEY_REFERENCE_ZP - m_bright) / 2.5)


def validate_physical_bands(bands: list[str]) -> None:
    missing = [band for band in bands if band not in BAND_REGISTRY]
    if missing:
        raise NotImplementedError(
            f"physical normalization not supported for bands {missing!r}; "
            "add them to band_registry.BAND_REGISTRY"
        )


def physical_factors(
    bands: list[str],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel ``(rescale, clamp_flux)`` tensors shaped ``(C, 1, 1)``.

    The shape broadcasts over channel-first flux cubes ``(C, H, W)`` and
    batches thereof ``(..., C, H, W)``. ``rescale = zpscale * pxscale`` maps
    raw flux to nanomaggies; ``clamp`` is the per-band bright ceiling. Raises
    ``NotImplementedError`` for any band without a physical entry (e.g.
    ``euclid-g``).
    """
    validate_physical_bands(bands)
    rescale = []
    clamp = []
    for b in bands:
        zpscale, pxscale = rescale_factors(b)
        rescale.append(zpscale * pxscale)
        clamp.append(clamp_flux(b))
    shape = (len(bands), 1, 1)
    return (
        torch.tensor(rescale, device=device, dtype=dtype).reshape(shape),
        torch.tensor(clamp, device=device, dtype=dtype).reshape(shape),
    )


def physical_normalize(
    flux: torch.Tensor, bands: list[str], divisor: float = _DIV_FACTOR
) -> torch.Tensor:
    """Rescale to nanomaggies -> clamp bright pixels (lossy) -> arcsinh.

    The physical, invertible-up-to-the-clamp forward normalization. Raw bands
    (RGB composites in [0, 1]) are rescaled by :data:`RGB_SCALE`; an empty band
    list passes through untouched (nothing to key normalization on).
    ``divisor`` is the arcsinh knee in nanomaggies — pass the checkpoint's
    ``config.image_norm_divisor`` so data and inverse stay in the regime the
    model was trained on.

    Output is flux denominated in units of the divisor (default 0.01 nMgy =
    10 pMgy): below the knee ``arcsinh(x/d) ≈ x/d`` reads as flux in tens of
    picomaggies, above it as log-flux. Keeping tokens O(1) (noise ~0.1, DES
    ceiling ~11.3) matters for the jetformer exact-likelihood path, which
    feeds these values to the flow/GMM unstandardized.
    """
    if not bands:
        return flux
    if all(b in RAW_BANDS for b in bands):
        return flux * RGB_SCALE
    rescale, clamp = physical_factors(bands, flux.device, flux.dtype)
    flux = flux * rescale
    flux = flux.clamp(min=-clamp, max=clamp)
    return torch.arcsinh(flux / divisor)


def physical_inverse(
    flux: torch.Tensor, bands: list[str], divisor: float = _DIV_FACTOR
) -> torch.Tensor:
    """Invert :func:`physical_normalize`: sinh -> un-rescale (or divide RGB by :data:`RGB_SCALE`).

    The clamp is lossy: bright pixels above the ceiling are not recoverable
    (accepted, see the galactiktok ADR). Model output is clamped to the
    compressed ceiling first so sinh cannot overflow — the encoder clamps to
    the same physical ceiling, so this is the symmetric representable range,
    not extra information loss. ``divisor`` must match the forward pass
    (the checkpoint's ``config.image_norm_divisor``).
    """
    if not bands:
        return flux
    if all(b in RAW_BANDS for b in bands):
        return flux / RGB_SCALE
    rescale, clamp = physical_factors(bands, flux.device, flux.dtype)
    ceiling = torch.arcsinh(clamp / divisor)
    flux = flux.clamp(min=-ceiling, max=ceiling)
    flux = torch.sinh(flux) * divisor
    return flux / rescale


if __name__ == "__main__":
    for b in BAND_REGISTRY:
        zpscale, pxscale = rescale_factors(b)
        assert math.isfinite(zpscale) and zpscale > 0, b
        assert math.isfinite(pxscale) and pxscale > 0, b
        cf = clamp_flux(b)
        assert math.isfinite(cf) and cf > 0, b
    # DES is the reference scale -> identity rescale.
    assert rescale_factors("des-g") == (1.0, 1.0)
    print(f"ok: {len(BAND_REGISTRY)} bands")
