"""Mosaic stream configuration, async shuffle ring, and CatalogStream adapter."""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from . import tile_mosaic as _tile_mosaic
from .band_registry import BAND_REGISTRY
from .mosaic_io import BoundedFileCache
from .tile_mosaic import (
    EUCLID_MER_BANDS,
    EUCLID_MER_DOWNSAMPLE,
    EUCLID_MER_PATTERNS,
    TileMosaicResolver,
    validate_downsample,
)

DEFAULT_MAX_OBJECTS_PER_TILE = 2048
_MAX_EMPTY_FRAMES = 64

_MOSAIC_ALLOWED_KEYS = frozenset({
    "root", "layout", "path_template", "bands", "cutout_size", "downsample",
    "ring_tiles", "prefetch_tiles", "min_initial_tiles", "draw_size",
    "max_objects_per_tile", "min_valid_fraction", "tile_column",
    "ra_column", "dec_column", "quality_filter", "cache_dir", "cache_max_bytes",
})


@dataclass(frozen=True)
class MosaicConfig:
    """Validated configuration for one sky-tile mosaic catalog."""

    root: str
    layout: str
    bands: tuple[str, ...]
    path_template: str | None = None
    cutout_size: int = 96
    downsample: Mapping[str, int] = field(default_factory=dict)
    ring_tiles: int = 4
    prefetch_tiles: int = 1
    min_initial_tiles: int | None = None
    draw_size: int = 224
    max_objects_per_tile: int | None = DEFAULT_MAX_OBJECTS_PER_TILE
    min_valid_fraction: float = 0.5
    tile_column: str = "tileid"
    ra_column: str = "ra"
    dec_column: str = "dec"
    quality_filter: bool = False
    cache_dir: str | None = None
    cache_max_bytes: int = 0
    suffix: str = ""
    record_key: str = ""
    decoder: str = ""
    storage_options: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.root, str) or not self.root.strip():
            raise ValueError("mosaic.root must be a nonempty URI or local path")
        if self.layout not in ("euclid_mer", "template"):
            raise ValueError(f"mosaic.layout must be 'euclid_mer' or 'template', got {self.layout!r}")
        if self.layout == "template" and not (isinstance(self.path_template, str) and self.path_template):
            raise ValueError("mosaic.path_template is required when mosaic.layout == 'template'")
        if not isinstance(self.bands, tuple) or not self.bands or not all(
            isinstance(b, str) and b in BAND_REGISTRY for b in self.bands
        ):
            raise ValueError(f"mosaic.bands must name registered physical bands, got {self.bands!r}")
        if self.layout == "euclid_mer" and any(b not in EUCLID_MER_PATTERNS for b in self.bands):
            raise ValueError(f"mosaic.bands contains unsupported Euclid MER band(s): {list(self.bands)!r}")
        if type(self.cutout_size) is not int or self.cutout_size < 8 or self.cutout_size % 2:
            raise ValueError("mosaic.cutout_size must be an even integer >= 8")
        validate_downsample(self.downsample)
        for key in ("ring_tiles", "prefetch_tiles", "draw_size"):
            val = getattr(self, key)
            if type(val) is not int or val < 1:
                raise ValueError(f"mosaic.{key} must be an integer >= 1")
        for key in ("min_initial_tiles", "max_objects_per_tile"):
            val = getattr(self, key)
            if val is not None and (type(val) is not int or val < 1):
                raise ValueError(f"mosaic.{key} must be a positive integer when set")
        if type(self.min_valid_fraction) not in (int, float) or not (0.0 <= float(self.min_valid_fraction) <= 1.0):
            raise ValueError("mosaic.min_valid_fraction must be in [0, 1]")
        object.__setattr__(self, "min_valid_fraction", float(self.min_valid_fraction))
        for key in ("tile_column", "ra_column", "dec_column"):
            col = getattr(self, key)
            if not isinstance(col, str) or not col or "." in col:
                raise ValueError(f"mosaic.{key} must be a nonempty flat column name")
        if type(self.quality_filter) is not bool:
            raise ValueError("mosaic.quality_filter must be a boolean")
        if self.cache_dir is not None:
            if not isinstance(self.cache_dir, str) or not self.cache_dir:
                raise ValueError("mosaic.cache_dir must be a nonempty path string")
            if type(self.cache_max_bytes) is not int or self.cache_max_bytes < 1:
                raise ValueError("mosaic.cache_max_bytes must be a positive integer when cache_dir is set")

    def catalog_columns(self, *, with_suffix: bool = False) -> list[str]:
        sfx = self.suffix if with_suffix else ""
        cols = [f"{self.ra_column}{sfx}", f"{self.dec_column}{sfx}", f"{self.tile_column}{sfx}"]
        if self.quality_filter and self.decoder == "euclid_mer_mosaic":
            cols.extend([f"vis_det{sfx}", f"det_quality_flag{sfx}"])
        return cols


def normalize_mosaic_config(
    raw: Any,
    decoder: str,
    *,
    suffix: str = "",
    record_key: str = "",
    storage_options: Mapping[str, Any] | None = None,
) -> MosaicConfig:
    """Validate and fill defaults for a catalog entry's ``mosaic`` configuration."""
    if not isinstance(raw, dict) or set(raw) - _MOSAIC_ALLOWED_KEYS:
        raise ValueError("catalog mosaic config has unknown fields or is not a mapping")
    is_euclid = decoder == "euclid_mer_mosaic"
    params: dict[str, Any] = {
        "root": "",
        "layout": "euclid_mer" if is_euclid else "template",
        "bands": EUCLID_MER_BANDS if is_euclid else (),
        "quality_filter": is_euclid,
        **raw,
    }
    if isinstance(params["bands"], list):
        params["bands"] = tuple(params["bands"])
    if is_euclid and isinstance(params.get("downsample"), dict):
        params["downsample"] = {**EUCLID_MER_DOWNSAMPLE, **params["downsample"]}
    elif "downsample" not in params:
        params["downsample"] = dict(EUCLID_MER_DOWNSAMPLE if is_euclid else {})
    if isinstance(params.get("cache_dir"), Path):
        params["cache_dir"] = str(params["cache_dir"])
    return MosaicConfig(
        **params,
        suffix=suffix,
        record_key=record_key,
        decoder=decoder,
        storage_options=dict(storage_options) if storage_options else None,
    )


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
        prefetch_tiles: int = 1,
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
        if not self._in_flight or (not block and len(self._ring) >= self._ring_tiles):
            return
        if block:
            done, _ = wait(self._in_flight, return_when="FIRST_COMPLETED")
        else:
            done = {fut for fut in self._in_flight if fut.done()}
        if not done:
            return
        remaining: list[Future[list[dict]]] = []
        for fut in self._in_flight:
            if fut in done and len(self._ring) < self._ring_tiles:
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
                total = sum(len(bucket) for bucket in self._ring)
                pick = int(self._rng.integers(0, total))
                for tile_idx, bucket in enumerate(self._ring):
                    if pick < len(bucket):
                        bucket[pick], bucket[-1] = bucket[-1], bucket[pick]
                        record = bucket.pop()
                        if not bucket:
                            self._ring.pop(tile_idx)
                            self._drain_ready(block=False)
                            self._submit_up_to_capacity()
                        return record
                    pick -= len(bucket)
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


# -- CatalogStream adapter helpers --------------------------------------------


def _extract_mapped_rows(df, star) -> list[dict[str, Any]]:
    if star.nested:
        return df.map_rows(
            lambda row: {"mapped": dict(row)}, columns=star.columns, infer_nesting=False
        )["mapped"].tolist()
    cols = [c for c in star.columns if c in df.columns]
    col_values = [df[c].tolist() for c in cols]
    return [dict(zip(cols, vals, strict=True)) for vals in zip(*col_values, strict=True)]


def _eligible_mask(frame, mcfg: MosaicConfig):
    sfx = mcfg.suffix
    eligible = (
        frame[f"{mcfg.tile_column}{sfx}"].notna()
        & frame[f"{mcfg.ra_column}{sfx}"].notna()
        & frame[f"{mcfg.dec_column}{sfx}"].notna()
    )
    if mcfg.quality_filter and mcfg.decoder == "euclid_mer_mosaic":
        vis_col, flag_col = f"vis_det{sfx}", f"det_quality_flag{sfx}"
        if vis_col in frame.columns:
            eligible = eligible & (frame[vis_col] == 1)
        if flag_col in frame.columns:
            eligible = eligible & (frame[flag_col] == 0)
    return eligible.fillna(False).astype(bool)


def _iter_tile_tasks(
    reader, mcfg: MosaicConfig, *, keep_non_mosaic: bool, rng: np.random.Generator
) -> Iterator[tuple[Any, Any]]:
    tile_col = f"{mcfg.tile_column}{mcfg.suffix}"
    draw_size = mcfg.draw_size
    cap = mcfg.max_objects_per_tile
    while (frame := next(reader, None)) is not None:
        if frame.empty:
            continue
        eligible = _eligible_mask(frame, mcfg)
        non_mosaic = ~eligible
        # Keep partner/anchor or scalar modalities on rows without mosaic cutouts; chunk to bound RAM.
        if non_mosaic.any() and keep_non_mosaic:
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
        if len(groups) > 1:
            groups = [groups[i] for i in rng.permutation(len(groups))]
        for tile_id, group_df in groups:
            if cap is not None and len(group_df) > cap:
                chosen = rng.choice(len(group_df), size=cap, replace=False)
                group_df = group_df.iloc[np.sort(chosen)]
            yield tile_id, group_df


def _fetch_mosaic_tile(
    tile_id: Any,
    sub_df: Any,
    *,
    star: Any,
    mosaic_name: str,
    mcfg: MosaicConfig,
    resolver: TileMosaicResolver,
    cache: BoundedFileCache | None,
    keep_non_mosaic: bool,
    dequantize_seed: int | None,
    stop_event: threading.Event,
) -> list[dict]:
    if stop_event.is_set():
        return []
    if tile_id is None:
        decode = partial(star.decode_row, dequantize_seed=dequantize_seed)
        decoded = sub_df.map_rows(decode, columns=star.columns, infer_nesting=False)
        return [rec for rec in decoded["record"].tolist() if rec is not None]
    ra_col = f"{mcfg.ra_column}{mcfg.suffix}"
    dec_col = f"{mcfg.dec_column}{mcfg.suffix}"
    ra = sub_df[ra_col].to_numpy(dtype=np.float64, copy=False)
    dec = sub_df[dec_col].to_numpy(dtype=np.float64, copy=False)
    band_uris = resolver.resolve(tile_id, mcfg.bands)
    kept_idx, flux_cube, mask_cube, bands = _tile_mosaic.slice_mosaic_cutouts(
        band_uris,
        ra,
        dec,
        cutout_size=mcfg.cutout_size,
        downsample_map=mcfg.downsample,
        storage_options=mcfg.storage_options,
        cache=cache,
        min_valid_fraction=mcfg.min_valid_fraction,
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
    # Extract independent per-galaxy arrays and free the tile cube immediately.
    per_row_images: dict[int, dict[str, Any]] = {}
    for row_idx, cube_idx in kept_map.items():
        img: dict[str, Any] = {"flux": flux_cube[cube_idx].copy(), "band": list(bands)}
        if mask_cube[cube_idx].any():
            img["fill_mask"] = mask_cube[cube_idx].copy()
        per_row_images[row_idx] = {mosaic_name: img}
    del flux_cube, mask_cube

    mapped_rows = _extract_mapped_rows(target_df, star)
    records: list[dict] = []
    for row_idx, mapped in enumerate(mapped_rows):
        rec = star.decode_row(
            mapped, dequantize_seed=dequantize_seed, mosaic_images=per_row_images.pop(row_idx, None)
        )["record"]
        if rec is not None:
            records.append(rec)
    return records


def _fixed_sample_draws(
    reader,
    *,
    mcfg: MosaicConfig,
    fetch_tile: Callable[[Any, Any], list[dict]],
    keep_non_mosaic: bool,
    rows_per_draw: int,
    stop_event: threading.Event,
) -> Generator[list[dict], None, None]:
    """Yield one deterministic partition draw of up to ``rows_per_draw`` records."""
    tile_col = f"{mcfg.tile_column}{mcfg.suffix}"
    cap = mcfg.max_objects_per_tile
    try:
        while (frame := next(reader, None)) is not None:
            if frame.empty:
                yield []
                continue
            eligible = _eligible_mask(frame, mcfg)
            candidates = frame if keep_non_mosaic else frame.loc[eligible]
            cand_eligible = eligible.to_numpy(dtype=bool, copy=False) if keep_non_mosaic else None
            batch: list[dict] = []
            tile_seen: dict[Any, int] = {}
            offset = 0
            while offset < len(candidates) and len(batch) < rows_per_draw:
                need = rows_per_draw - len(batch)
                chunk = candidates.iloc[offset : offset + need]
                if cand_eligible is None:
                    elig_df = chunk
                else:
                    mask = cand_eligible[offset : offset + len(chunk)]
                    if mask.all():
                        elig_df = chunk
                    elif not mask.any():
                        batch.extend(fetch_tile(None, chunk))
                        elig_df = None
                    else:
                        batch.extend(fetch_tile(None, chunk.loc[~mask]))
                        elig_df = chunk.loc[mask]
                offset += len(chunk)
                if elig_df is not None and not elig_df.empty:
                    for tile_id, group_df in elig_df.groupby(tile_col, sort=False):
                        if cap is not None:
                            room = cap - tile_seen.get(tile_id, 0)
                            if room <= 0:
                                continue
                            group_df = group_df.iloc[:room]
                            tile_seen[tile_id] = tile_seen.get(tile_id, 0) + len(group_df)
                        batch.extend(fetch_tile(tile_id, group_df))
            yield batch[:rows_per_draw]
    finally:
        stop_event.set()


def open_mosaic_draws(
    star, reader, *, seed: int, rows_per_draw: int | None = None
) -> Generator[list[dict], None, None]:
    """Adapt an LSDB star-partition iterator into finite closeable mosaic record draws."""
    mosaic_name, mcfg = next(iter(star.mosaics.items()))
    mosaic_cat = next(c for c in star.catalogs if c["name"] == mosaic_name)
    keep_non_mosaic = len(star.catalogs) > 1 or bool(mosaic_cat["scalar_columns"])
    resolver = TileMosaicResolver(
        mcfg.root,
        layout=mcfg.layout,
        path_template=mcfg.path_template,
        storage_options=mcfg.storage_options,
    )
    cache = (
        BoundedFileCache(mcfg.cache_dir, mcfg.cache_max_bytes)
        if mcfg.cache_dir is not None
        else None
    )
    fixed_sample = rows_per_draw is not None
    stop_event = threading.Event()
    fetch_tile = partial(
        _fetch_mosaic_tile,
        star=star,
        mosaic_name=mosaic_name,
        mcfg=mcfg,
        resolver=resolver,
        cache=cache,
        keep_non_mosaic=keep_non_mosaic,
        dequantize_seed=seed if fixed_sample else None,
        stop_event=stop_event,
    )
    if fixed_sample:
        assert rows_per_draw is not None
        return _fixed_sample_draws(
            reader,
            mcfg=mcfg,
            fetch_tile=fetch_tile,
            keep_non_mosaic=keep_non_mosaic,
            rows_per_draw=rows_per_draw,
            stop_event=stop_event,
        )

    def ring_draws() -> Generator[list[dict], None, None]:
        # Count upstream draws because a single partition can have many empty
        # partner chunks. Allow the ring to prime and refill before its first record.
        frames_read = 0
        limit = _MAX_EMPTY_FRAMES + mcfg.ring_tiles + mcfg.prefetch_tiles

        def checked_frames():
            nonlocal frames_read
            for frame in reader:
                frames_read += 1
                if frames_read > limit:
                    raise RuntimeError(
                        f"Mosaic catalog {mosaic_name!r} produced no records in {limit} consecutive "
                        "draws. Check shard coverage, quality flags, WCS and min_valid_fraction."
                    )
                yield frame

        ring = TileShuffleRing(
            _iter_tile_tasks(checked_frames(), mcfg, keep_non_mosaic=keep_non_mosaic, rng=np.random.default_rng(seed)),
            fetch_tile,
            ring_tiles=mcfg.ring_tiles,
            prefetch_tiles=mcfg.prefetch_tiles,
            min_initial_tiles=mcfg.min_initial_tiles,
            seed=seed,
            stop_event=stop_event,
        )
        try:
            batch: list[dict] = []
            for record in ring:
                frames_read = 0
                batch.append(record)
                if len(batch) == mcfg.draw_size:
                    yield batch
                    batch = []
            if batch:
                yield batch
        finally:
            ring.close()

    return ring_draws()
