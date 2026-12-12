"""Sky-tile mosaic cutout slicing, Euclid MER downsampling, and async shuffle ring.

Streams Euclid DR1 ``MER`` FITS mosaics (``s3://nasa-irsa-euclid-dr1/dr1/MER/``)
and OpenUniverse2024 Roman testbed FITS coadds without pre-cutting postage stamps
on disk. Low-level FITS/cache I/O lives in :mod:`.mosaic_io`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import partial
from pathlib import Path
from typing import Any

import fsspec
import numpy as np

from .band_registry import BAND_REGISTRY
from .mosaic_io import (
    DEFAULT_CHUNK_BYTES as _DEFAULT_CHUNK_BYTES,
    DEFAULT_CONCURRENCY as _DEFAULT_CONCURRENCY,
    DEFAULT_MAX_GAP_ROWS as _DEFAULT_MAX_GAP_ROWS,
    BoundedFileCache,
    MosaicPlaneInfo,
    merge_row_spans,
    open_fs_and_path,
    read_byte_range,
    read_decoded_row_block,
    read_fits_plane_info,
    read_fits_science_strips,
    read_gzip_fits_plane,
)

# Euclid MER resamples NISP Y/J/H onto VIS's 0.10"/pix grid; 3x3 flux sum restores native 0.30"/pix.
EUCLID_MER_BANDS = ("euclid-vis", "euclid-y", "euclid-j", "euclid-h")
EUCLID_MER_DOWNSAMPLE: dict[str, int] = {
    "euclid-vis": 1,
    "euclid-y": 3,
    "euclid-j": 3,
    "euclid-h": 3,
}
_EUCLID_MER_PATTERNS: dict[str, tuple[str, str]] = {
    "euclid-vis": ("VIS", "BGSUB-MOSAIC-VIS"),
    "euclid-y": ("NISP", "BGSUB-MOSAIC-NIR-Y"),
    "euclid-j": ("NISP", "BGSUB-MOSAIC-NIR-J"),
    "euclid-h": ("NISP", "BGSUB-MOSAIC-NIR-H"),
}

__all__ = [
    "BoundedFileCache",
    "EUCLID_MER_BANDS",
    "EUCLID_MER_DOWNSAMPLE",
    "MosaicPlaneInfo",
    "TileMosaicResolver",
    "TileShuffleRing",
    "downsample_flux_sum",
    "merge_row_spans",
    "normalize_mosaic_config",
    "open_fs_and_path",
    "open_mosaic_stream",
    "read_byte_range",
    "read_fits_plane_info",
    "read_fits_science_strips",
    "read_gzip_fits_plane",
    "slice_mosaic_cutouts",
]


# -- cutout slicing and Euclid MER 3x3 NIR downsampling -----------------------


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


def _slice_band_from_strips(
    strips: Sequence[tuple[int, int, np.ndarray]],
    px: np.ndarray,
    py: np.ndarray,
    *,
    width: int,
    height: int,
    cutout_size: int,
    downsample: int,
    zp_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``(N, cutout_size, cutout_size)`` flux and ``fill_mask`` from loaded row strips."""
    raw_size = cutout_size * downsample
    half = raw_size // 2
    n = len(px)
    flux_out = np.zeros((n, cutout_size, cutout_size), dtype=np.float32)
    mask_out = np.ones((n, cutout_size, cutout_size), dtype=bool)
    ix = np.rint(px).astype(np.int64)
    iy = np.rint(py).astype(np.int64)

    for idx in range(n):
        x0, x1 = int(ix[idx]) - half, int(ix[idx]) - half + raw_size
        y0, y1 = int(iy[idx]) - half, int(iy[idx]) - half + raw_size
        cy0, cy1 = max(0, y0), min(height, y1)
        cx0, cx1 = max(0, x0), min(width, x1)
        if cy0 >= cy1 or cx0 >= cx1:
            continue
        strip_arr = None
        strip_y0 = 0
        for sy0, sy1, arr in strips:
            if sy0 <= cy0 and cy1 <= sy1:
                strip_arr = arr
                strip_y0 = sy0
                break
        if strip_arr is None:
            continue
        raw = np.zeros((raw_size, raw_size), dtype=np.float32)
        valid = np.zeros((raw_size, raw_size), dtype=bool)
        dy0, dx0 = cy0 - y0, cx0 - x0
        sub = strip_arr[cy0 - strip_y0 : cy1 - strip_y0, cx0:cx1]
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
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    max_concurrency: int = _DEFAULT_CONCURRENCY,
    max_gap_rows: int = _DEFAULT_MAX_GAP_ROWS,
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
            block = read_decoded_row_block(
                fs,
                path,
                info,
                pos,
                next_pos,
                cache=cache,
                cache_uri=cache_uri,
                chunk_bytes=chunk_bytes,
                max_concurrency=max_concurrency,
                stop_event=stop_event,
            )
            if stop_event is not None and stop_event.is_set():
                return flux_out, mask_out
            if carry is not None:
                buf = np.concatenate((carry, block), axis=0)
                buf_y0, buf_y1 = carry_y0, next_pos
                del block
            else:
                buf = block
                buf_y0, buf_y1 = pos, next_pos
            ready = np.flatnonzero((~sliced) & (cy0 >= buf_y0) & (cy1 <= buf_y1) & (cy1 > cy0))
            if ready.size:
                sub_flux, sub_mask = _slice_band_from_strips(
                    [(buf_y0, buf_y1, buf)],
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
            else:
                carry = None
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
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    max_concurrency: int = _DEFAULT_CONCURRENCY,
    max_gap_rows: int = _DEFAULT_MAX_GAP_ROWS,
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
    ds_map = dict(EUCLID_MER_DOWNSAMPLE)
    if downsample_map:
        ds_map.update(downsample_map)

    n = len(ra_arr)
    flux_cube = np.zeros((n, len(bands), cutout_size, cutout_size), dtype=np.float32)
    mask_cube = np.ones((n, len(bands), cutout_size, cutout_size), dtype=bool)
    in_bounds = np.ones(n, dtype=bool)

    for b_idx, band in enumerate(bands):
        if stop_event is not None and stop_event.is_set():
            return empty
        uri = band_uris[band]
        ds = int(ds_map.get(band, 1))
        fs, path = open_fs_and_path(uri, storage_options)
        strips: list[tuple[int, int, np.ndarray]] | None = None
        if path.endswith(".gz"):
            info, plane = read_gzip_fits_plane(
                fs, path, cache=cache, cache_uri=uri, stop_event=stop_event
            )
            strips = [(0, info.height, plane)]
        else:
            info = read_fits_plane_info(fs, path)
            if info.wcs is None:
                raise ValueError(f"mosaic {uri!r} has no readable sky WCS")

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
        if strips is not None:
            band_flux, band_mask = _slice_band_from_strips(
                strips,
                px[active_idx],
                py[active_idx],
                width=info.width,
                height=info.height,
                cutout_size=cutout_size,
                downsample=ds,
                zp_scale=zp_scale,
            )
            del strips
        else:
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
    return kept_idx, flux_cube[kept_idx], mask_cube[kept_idx], bands


# -- tile path resolution (Euclid DR1 MER + generic template) -----------------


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
            fs, root_path = open_fs_and_path(self.root, self.storage_options)
            scheme = self.root.split("://", 1)[0] + "://" if "://" in self.root else ""
            subdirs_needed = {_EUCLID_MER_PATTERNS[b][0] for b in bands if b in _EUCLID_MER_PATTERNS}
            listings: dict[str, list[str]] = {}
            for sub in sorted(subdirs_needed):
                sub_path = f"{root_path.rstrip('/')}/{tid}/{sub}"
                try:
                    listings[sub] = [str(p) for p in fs.ls(sub_path, detail=False)]
                except FileNotFoundError:
                    listings[sub] = []
            resolved = {}
            for band in bands:
                if band not in _EUCLID_MER_PATTERNS:
                    raise ValueError(f"unsupported Euclid MER band {band!r}")
                sub, pattern = _EUCLID_MER_PATTERNS[band]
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


# -- async multi-tile cutout shuffle ring & deterministic sequential stream ---


class _SequentialTileStream:
    """Deterministic single-threaded tile iterator for fixed-sample validation panels."""

    def __init__(self, tile_tasks: Iterator[tuple[Any, Any]], fetch_fn: Callable[[Any, Any], list[dict]]):
        self._tasks = tile_tasks
        self._fetch_fn = fetch_fn
        self._buffer: list[dict] = []
        self._pos = 0
        self._closed = False

    def __iter__(self) -> Iterator[dict]:
        return self

    def __next__(self) -> dict:
        if self._closed:
            raise StopIteration
        while self._pos >= len(self._buffer):
            tile_id, payload = next(self._tasks)
            self._buffer = self._fetch_fn(tile_id, payload)
            self._pos = 0
        item = self._buffer[self._pos]
        self._pos += 1
        return item

    def close(self) -> None:
        self._closed = True
        self._buffer.clear()


class TileShuffleRing:
    """Async tile fetcher + ``ring_tiles`` in-RAM cutout shuffle ring.

    Prefetches up to ``prefetch_tiles`` sky tiles on background threads while
    popping uniformly decorrelated cutouts across up to ``ring_tiles`` active
    tiles in RAM, keeping steady-state loader stalls near zero.
    """

    def __init__(
        self,
        tile_tasks: Iterator[tuple[Any, Any]],
        fetch_fn: Callable[[Any, Any], list[dict]],
        *,
        ring_tiles: int = 4,
        prefetch_tiles: int = 2,
        min_initial_tiles: int | None = None,
        seed: int = 0,
        stop_event: threading.Event | None = None,
    ):
        if ring_tiles < 1:
            raise ValueError("ring_tiles must be >= 1")
        if prefetch_tiles < 1:
            raise ValueError("prefetch_tiles must be >= 1")
        self._tasks = tile_tasks
        self._fetch_fn = fetch_fn
        self._ring_tiles = ring_tiles
        self._prefetch_tiles = prefetch_tiles
        self._min_initial = ring_tiles if min_initial_tiles is None else max(1, min(min_initial_tiles, ring_tiles))
        self._rng = np.random.default_rng(seed)
        self._stop = stop_event if stop_event is not None else threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=prefetch_tiles, thread_name_prefix="tile-prefetch")
        self._in_flight: list[Future[list[dict]]] = []
        self._ring: list[list[dict]] = []
        self._exhausted = False
        self._started = False
        self._closed = False

    def _submit_up_to_capacity(self) -> None:
        capacity = self._ring_tiles + self._prefetch_tiles
        while not self._exhausted and len(self._ring) + len(self._in_flight) < capacity:
            try:
                tile_id, payload = next(self._tasks)
            except StopIteration:
                self._exhausted = True
                break
            self._in_flight.append(self._pool.submit(self._fetch_fn, tile_id, payload))

    def _drain_ready(self, *, block: bool = False) -> None:
        if not self._in_flight:
            return
        if block:
            done, _ = wait(self._in_flight, return_when="FIRST_COMPLETED")
        else:
            done = {fut for fut in self._in_flight if fut.done()}
        if not done:
            return
        remaining: list[Future[list[dict]]] = []
        for fut in self._in_flight:
            if fut in done:
                records = fut.result()
                if records:
                    self._ring.append(records)
            else:
                remaining.append(fut)
        self._in_flight = remaining

    def _prime(self) -> None:
        self._started = True
        self._submit_up_to_capacity()
        while len(self._ring) < self._min_initial and self._in_flight:
            self._drain_ready(block=True)
            self._submit_up_to_capacity()

    def __iter__(self) -> Iterator[dict]:
        return self

    def __next__(self) -> dict:
        if self._closed:
            raise StopIteration
        if not self._started:
            self._prime()
        while True:
            self._drain_ready(block=False)
            self._submit_up_to_capacity()
            if self._ring:
                counts = np.fromiter((len(bucket) for bucket in self._ring), dtype=np.int64, count=len(self._ring))
                pick = int(self._rng.integers(0, int(counts.sum())))
                tile_idx = int(np.searchsorted(counts.cumsum(), pick, side="right"))
                bucket = self._ring[tile_idx]
                item_idx = int(self._rng.integers(0, len(bucket)))
                bucket[item_idx], bucket[-1] = bucket[-1], bucket[item_idx]
                record = bucket.pop()
                if not bucket:
                    self._ring.pop(tile_idx)
                    self._submit_up_to_capacity()
                return record
            if not self._in_flight:
                self.close()
                raise StopIteration
            self._drain_ready(block=True)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._stop.set()
            for fut in self._in_flight:
                fut.cancel()
            self._in_flight.clear()
            self._ring.clear()
            self._pool.shutdown(wait=False, cancel_futures=True)


# -- CatalogStream adapter ----------------------------------------------------


def _extract_mapped_rows(df, star) -> list[dict[str, Any]]:
    if star.nested:
        return df.map_rows(
            lambda row: {"mapped": dict(row)}, columns=star.columns, infer_nesting=False
        )["mapped"].tolist()
    cols = [c for c in star.columns if c in df.columns]
    col_values = [df[c].tolist() for c in cols]
    return [dict(zip(cols, vals, strict=True)) for vals in zip(*col_values, strict=True)]


def open_mosaic_stream(
    star, reader, *, seed: int, fixed_sample: bool
) -> tuple[TileShuffleRing | _SequentialTileStream, int]:
    """Adapt an LSDB star-partition iterator into a mosaic cutout record stream."""
    mosaic_name, mcfg = next(iter(star.mosaics.items()))
    suffix = mcfg["suffix"]
    tile_col = f"{mcfg['tile_column']}{suffix}"
    ra_col = f"{mcfg['ra_column']}{suffix}"
    dec_col = f"{mcfg['dec_column']}{suffix}"
    mosaic_cat = next(c for c in star.catalogs if c["name"] == mosaic_name)
    keep_non_mosaic = len(star.catalogs) > 1 or bool(mosaic_cat["scalar_columns"])
    resolver = TileMosaicResolver(
        mcfg["root"],
        layout=mcfg["layout"],
        path_template=mcfg["path_template"],
        storage_options=mcfg["storage_options"],
    )
    cache = (
        BoundedFileCache(mcfg["cache_dir"], mcfg["cache_max_bytes"])
        if mcfg["cache_dir"] is not None
        else None
    )
    task_rng = np.random.default_rng(seed)
    dequantize_seed = seed if fixed_sample else None
    stop_event = threading.Event()
    draw_size = mcfg["draw_size"]

    def tile_tasks():
        while True:
            frame = next(reader, None)
            if frame is None:
                return
            if frame.empty:
                continue
            has_mosaic = frame[tile_col].notna() & frame[ra_col].notna() & frame[dec_col].notna()
            eligible = has_mosaic
            if mcfg["quality_filter"] and mcfg["decoder"] == "euclid_mer_mosaic":
                vis_col, flag_col = f"vis_det{suffix}", f"det_quality_flag{suffix}"
                if vis_col in frame.columns:
                    eligible = eligible & (frame[vis_col] == 1)
                if flag_col in frame.columns:
                    eligible = eligible & (frame[flag_col] == 0)
            # Keep partner/anchor modalities on rows without mosaic data or failing Euclid quality_filter;
            # chunk into draw_size slices so partner mode never buffers 5 whole Legacy partitions in RAM.
            non_mosaic = ~eligible
            if non_mosaic.any() and len(star.catalogs) > 1:
                non_mosaic_df = frame.loc[non_mosaic]
                for start in range(0, len(non_mosaic_df), draw_size):
                    yield None, non_mosaic_df.iloc[start : start + draw_size]
                del non_mosaic_df
            sub = frame.loc[eligible]
            del frame
            if sub.empty:
                continue
            groups = list(sub.groupby(tile_col, sort=False))
            del sub
            if len(groups) > 1 and not fixed_sample:
                order = task_rng.permutation(len(groups))
                groups = [groups[i] for i in order]
            cap = mcfg["max_objects_per_tile"]
            for tile_id, group_df in groups:
                if cap is not None and len(group_df) > cap:
                    if fixed_sample:
                        group_df = group_df.iloc[:cap]
                    else:
                        chosen = task_rng.choice(len(group_df), size=cap, replace=False)
                        group_df = group_df.iloc[np.sort(chosen)]
                yield tile_id, group_df

    def fetch_tile(tile_id, sub_df) -> list[dict]:
        if stop_event.is_set():
            return []
        if tile_id is None:
            decode = partial(star.decode_row, dequantize_seed=dequantize_seed)
            decoded = sub_df.map_rows(decode, columns=star.columns, infer_nesting=False)
            return [rec for rec in decoded["record"].tolist() if rec is not None]
        ra = sub_df[ra_col].to_numpy(dtype=np.float64, copy=False)
        dec = sub_df[dec_col].to_numpy(dtype=np.float64, copy=False)
        band_uris = resolver.resolve(tile_id, mcfg["bands"])
        kept_idx, flux_cube, mask_cube, bands = slice_mosaic_cutouts(
            band_uris,
            ra,
            dec,
            cutout_size=mcfg["cutout_size"],
            downsample_map=mcfg["downsample"],
            storage_options=mcfg["storage_options"],
            cache=cache,
            chunk_bytes=mcfg["chunk_bytes"],
            max_concurrency=mcfg["max_concurrency"],
            max_gap_rows=mcfg["max_gap_rows"],
            min_valid_fraction=mcfg["min_valid_fraction"],
            stop_event=stop_event,
        )
        if stop_event.is_set():
            return []
        if not keep_non_mosaic:
            if len(kept_idx) == 0:
                return []
            target_df = sub_df.iloc[kept_idx]
            kept_map = {pos: pos for pos in range(len(kept_idx))}
        else:
            target_df = sub_df
            kept_map = {int(orig_idx): pos for pos, orig_idx in enumerate(kept_idx)}
        mapped_rows = _extract_mapped_rows(target_df, star)
        records: list[dict] = []
        for row_idx, mapped in enumerate(mapped_rows):
            mosaic_images = None
            if (cube_idx := kept_map.get(row_idx)) is not None:
                # Copy per-galaxy arrays so one live record never pins the whole tile cube in RAM.
                img: dict[str, Any] = {"flux": flux_cube[cube_idx].copy(), "band": list(bands)}
                if mask_cube[cube_idx].any():
                    img["fill_mask"] = mask_cube[cube_idx].copy()
                mosaic_images = {mosaic_name: img}
            rec = star.decode_row(
                mapped, dequantize_seed=dequantize_seed, mosaic_images=mosaic_images
            )["record"]
            if rec is not None:
                records.append(rec)
        return records

    if fixed_sample:
        return _SequentialTileStream(tile_tasks(), fetch_tile), draw_size
    ring = TileShuffleRing(
        tile_tasks(),
        fetch_tile,
        ring_tiles=mcfg["ring_tiles"],
        prefetch_tiles=mcfg["prefetch_tiles"],
        min_initial_tiles=mcfg["min_initial_tiles"],
        seed=seed,
        stop_event=stop_event,
    )
    return ring, draw_size


# -- mosaic config validation -------------------------------------------------


_MOSAIC_ALLOWED_KEYS = frozenset({
    "root", "layout", "path_template", "bands", "cutout_size", "downsample",
    "ring_tiles", "prefetch_tiles", "min_initial_tiles", "draw_size",
    "max_objects_per_tile", "min_valid_fraction", "tile_column",
    "ra_column", "dec_column", "quality_filter", "cache_dir",
    "cache_max_bytes", "chunk_bytes", "max_concurrency", "max_gap_rows",
})


def normalize_mosaic_config(raw: Any, decoder: str) -> dict[str, Any]:
    """Validate and fill defaults for a catalog entry's ``mosaic`` configuration."""
    if not isinstance(raw, dict) or set(raw) - _MOSAIC_ALLOWED_KEYS:
        raise ValueError("catalog mosaic config has unknown fields or is not a mapping")
    root = raw.get("root")
    if not isinstance(root, str) or not root.strip():
        raise ValueError("mosaic.root must be a nonempty URI or local path")
    default_layout = "euclid_mer" if decoder == "euclid_mer_mosaic" else "template"
    default_bands = list(EUCLID_MER_BANDS) if decoder == "euclid_mer_mosaic" else []
    layout = raw.get("layout", default_layout)
    if layout not in ("euclid_mer", "template"):
        raise ValueError(f"mosaic.layout must be 'euclid_mer' or 'template', got {layout!r}")
    if layout == "template" and not (isinstance(raw.get("path_template"), str) and raw["path_template"]):
        raise ValueError("mosaic.path_template is required when mosaic.layout == 'template'")
    bands = list(raw.get("bands", default_bands))
    if not bands or not all(isinstance(b, str) and b in BAND_REGISTRY for b in bands):
        raise ValueError(f"mosaic.bands must name registered physical bands, got {bands!r}")
    cutout_size = raw.get("cutout_size", 96)
    if type(cutout_size) is not int or cutout_size < 8 or cutout_size % 2:
        raise ValueError("mosaic.cutout_size must be an even integer >= 8")
    downsample = dict(EUCLID_MER_DOWNSAMPLE if decoder == "euclid_mer_mosaic" else {})
    if "downsample" in raw:
        if not isinstance(raw["downsample"], dict) or any(
            type(v) is not int or v < 1 for v in raw["downsample"].values()
        ):
            raise ValueError("mosaic.downsample must map band names to positive integers")
        downsample.update(raw["downsample"])
    for key, minimum in (
        ("ring_tiles", 1), ("prefetch_tiles", 1), ("draw_size", 1),
        ("chunk_bytes", 1), ("max_concurrency", 1),
    ):
        val = raw.get(key)
        if val is not None and (type(val) is not int or val < minimum):
            raise ValueError(f"mosaic.{key} must be an integer >= {minimum}")
    for key in ("min_initial_tiles", "max_objects_per_tile"):
        val = raw.get(key)
        if val is not None and (type(val) is not int or val < 1):
            raise ValueError(f"mosaic.{key} must be a positive integer when set")
    min_valid = raw.get("min_valid_fraction", 0.5)
    if type(min_valid) not in (int, float) or not (0.0 <= float(min_valid) <= 1.0):
        raise ValueError("mosaic.min_valid_fraction must be in [0, 1]")
    cache_dir = raw.get("cache_dir")
    cache_max_bytes = raw.get("cache_max_bytes", 0)
    if cache_dir is not None:
        if not isinstance(cache_dir, (str, Path)) or not str(cache_dir):
            raise ValueError("mosaic.cache_dir must be a nonempty path string")
        if type(cache_max_bytes) is not int or cache_max_bytes < 1:
            raise ValueError("mosaic.cache_max_bytes must be a positive integer when cache_dir is set")
    return {
        "root": root,
        "layout": layout,
        "path_template": raw.get("path_template"),
        "bands": bands,
        "cutout_size": cutout_size,
        "downsample": downsample,
        "ring_tiles": raw.get("ring_tiles", 4),
        "prefetch_tiles": raw.get("prefetch_tiles", 1),
        "min_initial_tiles": raw.get("min_initial_tiles"),
        "draw_size": raw.get("draw_size", 224),
        "max_objects_per_tile": raw.get("max_objects_per_tile"),
        "min_valid_fraction": float(min_valid),
        "tile_column": raw.get("tile_column", "tileid"),
        "ra_column": raw.get("ra_column", "ra"),
        "dec_column": raw.get("dec_column", "dec"),
        "quality_filter": raw.get("quality_filter", decoder == "euclid_mer_mosaic"),
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "cache_max_bytes": cache_max_bytes,
        "chunk_bytes": raw.get("chunk_bytes", _DEFAULT_CHUNK_BYTES),
        "max_concurrency": raw.get("max_concurrency", _DEFAULT_CONCURRENCY),
        "max_gap_rows": raw.get("max_gap_rows", _DEFAULT_MAX_GAP_ROWS),
    }
