"""Single-tile mosaic cutout slicing, Euclid MER downsampling, and tile URI resolution.

Streams Euclid DR1 ``MER`` FITS mosaics (``s3://nasa-irsa-euclid-dr1/dr1/MER/``)
and OpenUniverse2024 Roman testbed FITS coadds without pre-cutting postage stamps
on disk. Low-level FITS/cache I/O lives in :mod:`.mosaic_io`; async streaming
and ``CatalogStream`` integration live in :mod:`.mosaic_stream`.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from typing import Any

import fsspec
import numpy as np
from astropy.coordinates import SkyCoord

from .band_registry import BAND_REGISTRY
from .mosaic_io import (
    DEFAULT_CHUNK_BYTES,
    DEFAULT_CONCURRENCY,
    DEFAULT_MAX_GAP_ROWS,
    BoundedFileCache,
    MosaicPlaneInfo,
    merge_row_spans,
    open_fs_and_path,
    read_decoded_row_block,
    read_fits_plane_info,
)

# Euclid MER resamples NISP Y/J/H onto VIS's 0.10"/pix grid; 3x3 flux sum restores native 0.30"/pix.
EUCLID_MER_PATTERNS: dict[str, tuple[str, str]] = {
    "euclid-vis": ("VIS", "BGSUB-MOSAIC-VIS"),
    "euclid-y": ("NISP", "BGSUB-MOSAIC-NIR-Y"),
    "euclid-j": ("NISP", "BGSUB-MOSAIC-NIR-J"),
    "euclid-h": ("NISP", "BGSUB-MOSAIC-NIR-H"),
}
EUCLID_MER_BANDS = tuple(EUCLID_MER_PATTERNS)
EUCLID_MER_DOWNSAMPLE = {band: 3 if subdir == "NISP" else 1 for band, (subdir, _) in EUCLID_MER_PATTERNS.items()}


def validate_downsample(downsample: Mapping[str, int]) -> None:
    """The band registry fixes both flux per pixel and each patch's sky extent."""
    if not isinstance(downsample, Mapping):
        raise ValueError("mosaic.downsample must map band names to positive integers")
    for band, factor in downsample.items():
        if band not in BAND_REGISTRY:
            raise ValueError(f"mosaic.downsample has unknown band {band!r}")
        expected = EUCLID_MER_DOWNSAMPLE.get(band, 1)
        if type(factor) is not int or factor != expected:
            raise ValueError(f"mosaic.downsample for {band!r} must be {expected} for its calibrated pixel scale")


def downsample_flux_sum(
    raw: np.ndarray, valid: np.ndarray, factor: int
) -> tuple[np.ndarray, np.ndarray]:
    """Flux-conserving ``factor x factor`` block sum and propagated validity mask.

    For Euclid MER ``Y/J/H`` (resampled onto ``0.10"/pix``), ``factor=3`` sums
    3x3 subpixels into native ``0.30"/pix`` pixels so total flux is conserved and
    ``band_registry.rescale_factors`` preserves exact surface brightness. Any
    invalid subpixel invalidates the combined output pixel.
    """
    clean = np.where(valid, raw, np.float32(0.0)).astype(np.float32, copy=False)
    if factor == 1:
        return clean, ~valid
    h, w = raw.shape
    if h % factor or w % factor:
        raise ValueError(f"raw cutout shape {(h, w)} not divisible by downsample factor {factor}")
    blocks = (h // factor, factor, w // factor, factor)
    flux = clean.reshape(blocks).sum(axis=(1, 3), dtype=np.float32)
    fill_mask = ~valid.reshape(blocks).all(axis=(1, 3))
    flux[fill_mask] = 0
    return flux, fill_mask


def _cutout(strip: np.ndarray, x: int, y: int, size: int, factor: int, *, zero_is_missing: bool):
    """Mark padding independently of measured zeros before combining native pixels."""
    raw = strip[max(0, y) : y + size, max(0, x) : x + size]
    if raw.shape != (size, size):
        padded = np.full((size, size), np.nan, dtype=np.float32)
        dy, dx = max(-y, 0), max(-x, 0)
        padded[dy : dy + raw.shape[0], dx : dx + raw.shape[1]] = raw
        raw = padded
    valid = np.isfinite(raw)
    if zero_is_missing:
        valid &= raw != 0
    return downsample_flux_sum(raw, valid, factor)


def _row_windows(
    fs: fsspec.AbstractFileSystem,
    path: str,
    info: MosaicPlaneInfo,
    top: np.ndarray,
    size: int,
    *,
    cache: BoundedFileCache | None,
    cache_uri: str,
    chunk_bytes: int,
    max_concurrency: int,
    max_gap_rows: int,
    stop_event: threading.Event | None,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield the row origin, reusable strip, and cutouts whose last row just arrived."""
    bottom = np.minimum(top + size, info.height)
    spans = [(int(y), int(y) + size) for y in top]
    window_bytes = max(chunk_bytes, 1) * max(max_concurrency, 1)
    window_rows = max(size, window_bytes // (info.width * info.dtype.itemsize))

    for start, end in merge_row_spans(spans, height=info.height, max_gap_rows=max_gap_rows):
        buf = np.empty((min(end - start, window_rows + size), info.width), dtype=np.float32)
        carry = 0
        for pos in range(start, end, window_rows):
            if stop_event is not None and stop_event.is_set():
                return
            stop = min(end, pos + window_rows)
            n = carry + stop - pos
            read_decoded_row_block(
                fs, path, info, pos, stop, out=buf[carry:n], cache=cache, cache_uri=cache_uri,
                chunk_bytes=chunk_bytes, max_concurrency=max_concurrency, stop_event=stop_event,
            )
            if stop_event is not None and stop_event.is_set():
                return
            ready = np.flatnonzero((pos < bottom) & (bottom <= stop))
            yield stop - n, buf[:n], ready
            if stop < end:
                # Retain one cutout of overlap to avoid re-reading boundary rows.
                buf[:size] = buf[n - size : n]
                carry = size
        del buf


def slice_mosaic_cutouts(
    band_uris: Mapping[str, str],
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    cutout_size: int = 96,
    downsample_map: Mapping[str, int] | None = None,
    storage_options: Mapping[str, Any] | None = None,
    cache: BoundedFileCache | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    max_gap_rows: int = DEFAULT_MAX_GAP_ROWS,
    min_valid_fraction: float = 0.5,
    stop_event: threading.Event | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Fetch only required science strips for ``band_uris`` and slice ``96x96`` cutouts.

    Returns ``(kept_indices, flux[K, C, S, S], fill_mask[K, C, S, S], bands)``.
    """
    bands = list(band_uris)
    empty = (
        np.empty(0, dtype=np.int64),
        np.empty((0, len(bands), cutout_size, cutout_size), dtype=np.float32),
        np.empty((0, len(bands), cutout_size, cutout_size), dtype=bool),
        bands,
    )
    if not bands or len(ra) == 0 or (stop_event is not None and stop_event.is_set()):
        return empty
    # A bad latitude must not prevent projecting the other objects in the tile.
    sky = SkyCoord(ra, np.where(np.abs(dec) <= 90, dec, np.nan), unit="deg", frame="icrs")
    if downsample_map is not None:
        validate_downsample(downsample_map)

    n = len(ra)
    flux_cube = np.zeros((n, len(bands), cutout_size, cutout_size), dtype=np.float32)
    mask_cube = np.ones((n, len(bands), cutout_size, cutout_size), dtype=bool)
    in_bounds = np.ones(n, dtype=bool)

    for b_idx, (band, uri) in enumerate(band_uris.items()):
        if stop_event is not None and stop_event.is_set():
            return empty
        fs, path = open_fs_and_path(uri, storage_options)
        info = read_fits_plane_info(fs, path, refresh=cache is not None)

        px, py = info.wcs.world_to_pixel(sky)
        in_bounds &= (px >= 0) & (px < info.width) & (py >= 0) & (py < info.height)
        if not in_bounds.any():
            break

        zp_scale = 1.0
        if info.magzero is not None and band in BAND_REGISTRY:
            registry_zp = BAND_REGISTRY[band][0]
            if abs(info.magzero - registry_zp) > 1e-6:
                zp_scale = 10.0 ** ((registry_zp - info.magzero) / 2.5)

        indices = np.flatnonzero(in_bounds)
        factor = EUCLID_MER_DOWNSAMPLE.get(band, 1)
        # Only floating-point Euclid MER maps use zero as a no-coverage sentinel.
        zero_is_missing = band in EUCLID_MER_BANDS and info.dtype.kind == "f"
        size = cutout_size * factor
        left = np.rint(px[indices]).astype(np.int64) - size // 2
        top = np.rint(py[indices]).astype(np.int64) - size // 2
        windows = _row_windows(
            fs, path, info, top, size, cache=cache, cache_uri=uri,
            chunk_bytes=chunk_bytes, max_concurrency=max_concurrency,
            max_gap_rows=max_gap_rows, stop_event=stop_event,
        )
        for origin, strip, ready in windows:
            for i in ready:
                flux, mask = _cutout(
                    strip, int(left[i]), int(top[i]) - origin, size, factor, zero_is_missing=zero_is_missing
                )
                if zp_scale != 1.0:
                    flux *= np.float32(zp_scale)
                flux_cube[indices[i], b_idx] = flux
                mask_cube[indices[i], b_idx] = mask
            del strip  # Release the view before allocating the next disjoint strip.
        if stop_event is not None and stop_event.is_set():
            return empty

    valid_frac = (~mask_cube).mean(axis=(-2, -1))  # (N, C)
    keep = in_bounds & (valid_frac >= min_valid_fraction).all(axis=1)
    kept_idx = np.flatnonzero(keep)
    if len(kept_idx) == n:
        return kept_idx, flux_cube, mask_cube, bands
    return kept_idx, flux_cube[kept_idx], mask_cube[kept_idx], bands


class TileMosaicResolver:
    """Resolve ``(tile_id, bands) -> {band: uri}`` for Euclid DR1 MER or template layouts."""

    def __init__(
        self,
        root: str,
        *,
        layout: str = "euclid_mer",
        path_template: str | None = None,
        storage_options: Mapping[str, Any] | None = None,
    ):
        self.root = root.rstrip("/")
        self.layout = layout
        self.path_template = path_template
        self.storage_options = dict(storage_options) if storage_options else None
        self._resolve = lru_cache(maxsize=1024)(self._resolve_tile)

    def resolve(self, tile_id: Any, bands: Sequence[str]) -> dict[str, str]:
        if isinstance(tile_id, (float, np.floating)) and float(tile_id).is_integer():
            tile_id = int(tile_id)
        return self._resolve(str(tile_id), tuple(bands))

    def _resolve_tile(self, tid: str, bands: tuple[str, ...]) -> dict[str, str]:
        if self.layout == "template":
            if not self.path_template:
                raise ValueError("mosaic.path_template is required for layout='template'")
            return {b: self.path_template.format(root=self.root, tileid=tid, band=b) for b in bands}
        if self.layout != "euclid_mer":
            raise ValueError(f"unsupported mosaic layout {self.layout!r}")

        fs, root_path = open_fs_and_path(self.root, self.storage_options)
        listings = {}
        resolved = {}
        for band in bands:
            if band not in EUCLID_MER_PATTERNS:
                raise ValueError(f"unsupported Euclid MER band {band!r}")
            sub, pattern = EUCLID_MER_PATTERNS[band]
            if sub not in listings:
                listings[sub] = fs.ls(f"{root_path}/{tid}/{sub}", detail=False)
            matches = [p for p in listings[sub] if pattern in p and p.endswith(".fits")]
            if not matches:
                raise FileNotFoundError(
                    f"missing Euclid MER mosaic for tile={tid} band={band!r} under {self.root}/{tid}/{sub}"
                )
            chosen = max(matches)
            if "://" in self.root and "://" not in chosen:
                chosen = fs.unstrip_protocol(chosen)
            resolved[band] = chosen
        return resolved
