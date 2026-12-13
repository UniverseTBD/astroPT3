"""Single-tile mosaic cutout slicing, Euclid MER downsampling, and tile URI resolution.

Streams Euclid DR1 ``MER`` FITS mosaics (``s3://nasa-irsa-euclid-dr1/dr1/MER/``)
and OpenUniverse2024 Roman testbed FITS coadds without pre-cutting postage stamps
on disk. Low-level FITS/cache I/O lives in :mod:`.mosaic_io`; async streaming
and ``CatalogStream`` integration live in :mod:`.mosaic_stream`.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

import fsspec
import numpy as np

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
EUCLID_MER_BANDS = ("euclid-vis", "euclid-y", "euclid-j", "euclid-h")
EUCLID_MER_DOWNSAMPLE: dict[str, int] = {
    "euclid-vis": 1,
    "euclid-y": 3,
    "euclid-j": 3,
    "euclid-h": 3,
}
EUCLID_MER_PATTERNS: dict[str, tuple[str, str]] = {
    "euclid-vis": ("VIS", "BGSUB-MOSAIC-VIS"),
    "euclid-y": ("NISP", "BGSUB-MOSAIC-NIR-Y"),
    "euclid-j": ("NISP", "BGSUB-MOSAIC-NIR-J"),
    "euclid-h": ("NISP", "BGSUB-MOSAIC-NIR-H"),
}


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
    if factor == 1:
        return np.where(valid, raw, np.float32(0.0)).astype(np.float32, copy=False), ~valid
    h, w = raw.shape
    if h % factor or w % factor:
        raise ValueError(f"raw cutout shape {(h, w)} not divisible by downsample factor {factor}")
    oh, ow = h // factor, w // factor
    clean = np.where(valid, raw, np.float32(0.0)).astype(np.float32, copy=False)
    flux = clean.reshape(oh, factor, ow, factor).sum(axis=(1, 3), dtype=np.float32)
    fill_mask = ~valid.reshape(oh, factor, ow, factor).all(axis=(1, 3))
    flux = np.where(fill_mask, np.float32(0.0), flux)
    return flux, fill_mask


def _slice_band_from_strip(
    strip_arr: np.ndarray,
    strip_y0: int,
    px: np.ndarray,
    py: np.ndarray,
    *,
    width: int,
    height: int,
    cutout_size: int,
    downsample: int,
    zp_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``(N, cutout_size, cutout_size)`` flux and ``fill_mask`` from one row strip."""
    raw_size = cutout_size * downsample
    half = raw_size // 2
    n = len(px)
    flux_out = np.zeros((n, cutout_size, cutout_size), dtype=np.float32)
    mask_out = np.ones((n, cutout_size, cutout_size), dtype=bool)
    ix = np.rint(px).astype(np.int64)
    iy = np.rint(py).astype(np.int64)
    strip_y1 = strip_y0 + strip_arr.shape[0]

    for idx in range(n):
        x0 = int(ix[idx]) - half
        y0 = int(iy[idx]) - half
        cy0, cy1 = max(0, y0), min(height, y0 + raw_size)
        cx0, cx1 = max(0, x0), min(width, x0 + raw_size)
        if cy0 >= cy1 or cx0 >= cx1 or cy0 < strip_y0 or cy1 > strip_y1:
            continue
        sub = strip_arr[cy0 - strip_y0 : cy1 - strip_y0, cx0:cx1]
        if cy1 - cy0 == raw_size and cx1 - cx0 == raw_size:
            raw = sub
            valid = np.isfinite(sub) & (sub != 0.0)
        else:
            raw = np.zeros((raw_size, raw_size), dtype=np.float32)
            valid = np.zeros((raw_size, raw_size), dtype=bool)
            dy0, dx0 = cy0 - y0, cx0 - x0
            raw[dy0 : dy0 + (cy1 - cy0), dx0 : dx0 + (cx1 - cx0)] = sub
            valid[dy0 : dy0 + (cy1 - cy0), dx0 : dx0 + (cx1 - cx0)] = np.isfinite(sub) & (sub != 0.0)
        flux_i, mask_i = downsample_flux_sum(raw, valid, downsample)
        if zp_scale != 1.0:
            flux_i = flux_i * np.float32(zp_scale)
        flux_out[idx] = flux_i
        mask_out[idx] = mask_i
    return flux_out, mask_out


def _slice_band_streaming(
    fs: fsspec.AbstractFileSystem,
    path: str,
    info: MosaicPlaneInfo,
    px: np.ndarray,
    py: np.ndarray,
    *,
    cutout_size: int,
    downsample: int,
    zp_scale: float = 1.0,
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    max_gap_rows: int = DEFAULT_MAX_GAP_ROWS,
    stop_event: threading.Event | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream uncompressed FITS row windows in bounded RAM without overlapping reads."""
    raw_size = cutout_size * downsample
    half = raw_size // 2
    n = len(px)
    flux_out = np.zeros((n, cutout_size, cutout_size), dtype=np.float32)
    mask_out = np.ones((n, cutout_size, cutout_size), dtype=bool)
    if n == 0 or (stop_event is not None and stop_event.is_set()):
        return flux_out, mask_out

    iy = np.rint(py).astype(np.int64)
    cy0 = np.clip(iy - half, 0, info.height)
    cy1 = np.clip(iy - half + raw_size, 0, info.height)
    row_spans = [(int(a), int(b)) for a, b in zip(cy0, cy1, strict=True) if b > a]
    merged = merge_row_spans(row_spans, height=info.height, max_gap_rows=max_gap_rows)
    if not merged:
        return flux_out, mask_out

    row_bytes = info.width * info.dtype.itemsize
    window_bytes = max(chunk_bytes, 1) * max(max_concurrency, 1)
    window_rows = max(raw_size, window_bytes // max(row_bytes, 1))
    sliced = np.zeros(n, dtype=bool)

    for strip_y0, strip_y1 in merged:
        carry: np.ndarray | None = None
        carry_y0 = strip_y0
        pos = strip_y0
        while pos < strip_y1:
            if stop_event is not None and stop_event.is_set():
                return flux_out, mask_out
            next_pos = min(strip_y1, pos + window_rows)
            carry_rows = 0 if carry is None else carry.shape[0]
            block_rows = next_pos - pos
            # Preallocate carry + block together so rolling windows never double RAM via concatenate.
            buf = np.empty((carry_rows + block_rows, info.width), dtype=np.float32)
            if carry is not None:
                buf[:carry_rows] = carry
                carry = None
            read_decoded_row_block(
                fs,
                path,
                info,
                pos,
                next_pos,
                out=buf[carry_rows:],
                cache=cache,
                cache_uri=cache_uri,
                chunk_bytes=chunk_bytes,
                max_concurrency=max_concurrency,
                stop_event=stop_event,
            )
            if stop_event is not None and stop_event.is_set():
                return flux_out, mask_out
            buf_y0, buf_y1 = (carry_y0 if carry_rows else pos), next_pos
            ready = np.flatnonzero((~sliced) & (cy0 >= buf_y0) & (cy1 <= buf_y1) & (cy1 > cy0))
            if ready.size:
                sub_flux, sub_mask = _slice_band_from_strip(
                    buf,
                    buf_y0,
                    px[ready],
                    py[ready],
                    width=info.width,
                    height=info.height,
                    cutout_size=cutout_size,
                    downsample=downsample,
                    zp_scale=zp_scale,
                )
                flux_out[ready] = sub_flux
                mask_out[ready] = sub_mask
                sliced[ready] = True
            if next_pos < strip_y1:
                keep_rows = min(raw_size, buf.shape[0])
                carry = buf[-keep_rows:].copy()
                carry_y0 = buf_y1 - keep_rows
            del buf
            pos = next_pos
    return flux_out, mask_out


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
    bands = list(band_uris.keys())
    empty = (
        np.empty(0, dtype=np.int64),
        np.empty((0, len(bands), cutout_size, cutout_size), dtype=np.float32),
        np.empty((0, len(bands), cutout_size, cutout_size), dtype=bool),
        bands,
    )
    if not bands or len(ra) == 0 or (stop_event is not None and stop_event.is_set()):
        return empty
    ra_arr = np.asarray(ra, dtype=np.float64)
    dec_arr = np.asarray(dec, dtype=np.float64)
    if downsample_map is not None:
        validate_downsample(downsample_map)

    n = len(ra_arr)
    flux_cube = np.zeros((n, len(bands), cutout_size, cutout_size), dtype=np.float32)
    mask_cube = np.ones((n, len(bands), cutout_size, cutout_size), dtype=bool)
    in_bounds = np.ones(n, dtype=bool)

    for b_idx, band in enumerate(bands):
        if stop_event is not None and stop_event.is_set():
            return empty
        uri = band_uris[band]
        ds = EUCLID_MER_DOWNSAMPLE.get(band, 1)
        fs, path = open_fs_and_path(uri, storage_options)
        info = read_fits_plane_info(fs, path)

        px, py = info.wcs.world_to_pixel_values(ra_arr, dec_arr)
        px = np.asarray(px, dtype=np.float64)
        py = np.asarray(py, dtype=np.float64)
        in_bounds &= (
            np.isfinite(px)
            & np.isfinite(py)
            & (px >= 0)
            & (px < info.width)
            & (py >= 0)
            & (py < info.height)
        )
        if not in_bounds.any():
            break

        zp_scale = 1.0
        if info.magzero is not None and band in BAND_REGISTRY:
            registry_zp = BAND_REGISTRY[band][0]
            if abs(info.magzero - registry_zp) > 1e-6:
                zp_scale = 10.0 ** ((registry_zp - info.magzero) / 2.5)

        active_idx = np.flatnonzero(in_bounds)
        band_flux, band_mask = _slice_band_streaming(
            fs,
            path,
            info,
            px[active_idx],
            py[active_idx],
            cutout_size=cutout_size,
            downsample=ds,
            zp_scale=zp_scale,
            cache=cache,
            cache_uri=uri,
            chunk_bytes=chunk_bytes,
            max_concurrency=max_concurrency,
            max_gap_rows=max_gap_rows,
            stop_event=stop_event,
        )
        if stop_event is not None and stop_event.is_set():
            return empty
        flux_cube[active_idx, b_idx] = band_flux
        mask_cube[active_idx, b_idx] = band_mask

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
        self._cache: dict[tuple[str, tuple[str, ...]], dict[str, str]] = {}
        self._lock = threading.Lock()

    def resolve(self, tile_id: Any, bands: Sequence[str]) -> dict[str, str]:
        if isinstance(tile_id, (int, np.integer)):
            tid = str(int(tile_id))
        elif isinstance(tile_id, (float, np.floating)) and float(tile_id).is_integer():
            tid = str(int(tile_id))
        else:
            tid = str(tile_id)
        key = (tid, tuple(bands))
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        if self.layout == "template":
            if not self.path_template:
                raise ValueError("mosaic.path_template is required for layout='template'")
            resolved = {
                band: self.path_template.format(root=self.root, tileid=tid, band=band)
                for band in bands
            }
        elif self.layout == "euclid_mer":
            for band in bands:
                if band not in EUCLID_MER_PATTERNS:
                    raise ValueError(f"unsupported Euclid MER band {band!r}")
            fs, root_path = open_fs_and_path(self.root, self.storage_options)
            scheme = self.root.split("://", 1)[0] + "://" if "://" in self.root else ""
            subdirs_needed = {EUCLID_MER_PATTERNS[b][0] for b in bands}
            listings: dict[str, list[str]] = {}
            for sub in sorted(subdirs_needed):
                sub_path = f"{root_path.rstrip('/')}/{tid}/{sub}"
                try:
                    listings[sub] = [str(p) for p in fs.ls(sub_path, detail=False)]
                except FileNotFoundError:
                    listings[sub] = []
            resolved = {}
            for band in bands:
                sub, pattern = EUCLID_MER_PATTERNS[band]
                matches = [p for p in listings.get(sub, ()) if pattern in p and p.endswith(".fits")]
                if not matches:
                    raise FileNotFoundError(
                        f"missing Euclid MER mosaic for tile={tid} band={band!r} under {self.root}/{tid}/{sub}"
                    )
                chosen = sorted(matches)[-1]
                if "://" in chosen or not scheme:
                    resolved[band] = chosen
                elif scheme == "file://":
                    resolved[band] = f"file://{chosen}"
                else:
                    resolved[band] = f"{scheme}{chosen.lstrip('/')}"
        else:
            raise ValueError(f"unsupported mosaic layout {self.layout!r}")
        with self._lock:
            self._cache[key] = resolved
        return resolved
