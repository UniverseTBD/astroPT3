"""Mosaic stream configuration, async shuffle ring, and CatalogStream adapter."""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, field, fields
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from . import tile_mosaic
from .band_registry import BAND_REGISTRY
from .mosaic_io import BoundedFileCache

DEFAULT_MAX_OBJECTS_PER_TILE = 2048
_MAX_EMPTY_FRAMES = 64
_EUCLID_QUALITY = {"vis_det": 1, "det_quality_flag": 0}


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
    name: str = ""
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
        if self.layout == "euclid_mer" and any(b not in tile_mosaic.EUCLID_MER_BANDS for b in self.bands):
            raise ValueError(f"mosaic.bands contains unsupported Euclid MER band(s): {list(self.bands)!r}")
        if type(self.cutout_size) is not int or self.cutout_size < 8 or self.cutout_size % 2:
            raise ValueError("mosaic.cutout_size must be an even integer >= 8")
        tile_mosaic.validate_downsample(self.downsample)
        for key in ("ring_tiles", "prefetch_tiles", "draw_size", "min_initial_tiles", "max_objects_per_tile"):
            val = getattr(self, key)
            if val is None and key in ("min_initial_tiles", "max_objects_per_tile"):
                continue
            if type(val) is not int or val < 1:
                raise ValueError(f"mosaic.{key} must be a positive integer")
        if type(self.min_valid_fraction) not in (int, float) or not 0 <= self.min_valid_fraction <= 1:
            raise ValueError("mosaic.min_valid_fraction must be in [0, 1]")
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
        columns = [self.ra_column, self.dec_column, self.tile_column]
        if self.quality_filter and self.decoder == "euclid_mer_mosaic":
            columns.extend(_EUCLID_QUALITY)
        return [col + self.suffix for col in columns] if with_suffix else columns


_MOSAIC_ALLOWED_KEYS = {f.name for f in fields(MosaicConfig)} - {
    "name", "suffix", "record_key", "decoder", "storage_options",
}


def normalize_mosaic_config(raw: Any, decoder: str, **catalog) -> MosaicConfig:
    """Apply decoder defaults and validate only the user-configurable fields."""
    if not isinstance(raw, dict) or set(raw) - _MOSAIC_ALLOWED_KEYS:
        raise ValueError("catalog mosaic config has unknown fields or is not a mapping")
    is_euclid = decoder == "euclid_mer_mosaic"
    params = {
        "root": "",
        "layout": "euclid_mer" if is_euclid else "template",
        "bands": tile_mosaic.EUCLID_MER_BANDS if is_euclid else (),
        "quality_filter": is_euclid,
        **raw,
    }
    if isinstance(params["bands"], list):
        params["bands"] = tuple(params["bands"])
    if is_euclid and isinstance(params.get("downsample", {}), dict):
        params["downsample"] = {**tile_mosaic.EUCLID_MER_DOWNSAMPLE, **params.get("downsample", {})}
    if isinstance(params.get("cache_dir"), Path):
        params["cache_dir"] = str(params["cache_dir"])
    return MosaicConfig(**params, decoder=decoder, **catalog)


class TileShuffleRing:
    """Sample uniformly over records in a bounded ring of prefetched tiles."""

    def __init__(
        self,
        tile_tasks: Iterator[tuple[Any, Any] | None],
        fetch_fn: Callable[[Any, Any], list[dict]],
        *,
        ring_tiles: int = 4,
        prefetch_tiles: int = 1,
        min_initial_tiles: int | None = None,
        seed: int = 0,
        stop_event: threading.Event | None = None,
    ):
        if ring_tiles < 1 or prefetch_tiles < 1:
            raise ValueError("ring_tiles and prefetch_tiles must be >= 1")
        self._tasks = tile_tasks
        self._fetch_fn = fetch_fn
        self._ring_tiles = ring_tiles
        self._capacity = ring_tiles + prefetch_tiles
        self._minimum = ring_tiles if min_initial_tiles is None else max(1, min(min_initial_tiles, ring_tiles))
        self._rng = np.random.default_rng(seed)
        self._stop = stop_event or threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=prefetch_tiles, thread_name_prefix="tile-prefetch")
        self._in_flight: list[Future[list[dict]]] = []
        self._ring: list[list[dict]] = []

    def _submit_up_to_capacity(self) -> None:
        while len(self._ring) + len(self._in_flight) < self._capacity:
            task = next(self._tasks, None)
            if task is None:  # Paused or exhausted. Drain outstanding work before reading further.
                break
            self._in_flight.append(self._pool.submit(self._fetch_fn, *task))

    def __iter__(self) -> Iterator[dict]:
        return self

    def __next__(self) -> dict:
        if self._stop.is_set():
            raise StopIteration
        self._submit_up_to_capacity()
        while self._in_flight and len(self._ring) < self._ring_tiles:
            if len(self._ring) < self._minimum:
                wait(self._in_flight, return_when=FIRST_COMPLETED)
            ready = next((f for f in self._in_flight if f.done()), None)
            if ready is None:
                break
            self._in_flight.remove(ready)
            if records := ready.result():
                self._ring.append(records)
            elif len(self._ring) < self._minimum:
                self._submit_up_to_capacity()
        if not self._ring:
            self.close()
            raise StopIteration

        # After priming, only wait when all active tiles are exhausted.
        self._minimum = 1
        pick = int(self._rng.integers(sum(map(len, self._ring))))
        for i, bucket in enumerate(self._ring):
            if pick < len(bucket):
                break
            pick -= len(bucket)
        bucket[pick], bucket[-1] = bucket[-1], bucket[pick]
        record = bucket.pop()
        if not bucket:
            self._ring.pop(i)
            self._submit_up_to_capacity()
        return record

    def close(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._in_flight.clear()
        self._ring.clear()


def _extract_mapped_rows(df, star) -> list[dict[str, Any]]:
    if star.nested:
        return df.map_rows(
            lambda row: {"mapped": dict(row)}, columns=star.columns, infer_nesting=False
        )["mapped"].tolist()
    cols = [c for c in star.columns if c in df.columns]
    col_values = [df[c].tolist() for c in cols]
    return [dict(zip(cols, vals, strict=True)) for vals in zip(*col_values, strict=True)]


def _eligible_mask(frame, mcfg: MosaicConfig):
    suffix = mcfg.suffix
    eligible = frame[mcfg.tile_column + suffix].notna()
    eligible &= frame[mcfg.ra_column + suffix].notna() & frame[mcfg.dec_column + suffix].notna()
    if mcfg.quality_filter and mcfg.decoder == "euclid_mer_mosaic":
        for name, expected in _EUCLID_QUALITY.items():
            if name + suffix in frame:
                eligible &= frame[name + suffix] == expected
    return eligible.fillna(False).astype(bool)


def _iter_tile_tasks(
    frame, mcfg: MosaicConfig, *, keep_non_mosaic: bool, rng: np.random.Generator
) -> Iterator[tuple[Any, Any]]:
    tile_col = mcfg.tile_column + mcfg.suffix
    cap = mcfg.max_objects_per_tile
    if frame.empty:
        return
    eligible = _eligible_mask(frame, mcfg)
    if keep_non_mosaic and not eligible.all():
        others = frame.loc[~eligible]
        for start in range(0, len(others), mcfg.draw_size):
            yield None, others.iloc[start : start + mcfg.draw_size]
        del others
    groups = list(frame.loc[eligible].groupby(tile_col, sort=False))
    del frame
    rng.shuffle(groups)
    for tile_id, group in groups:
        if cap is not None and len(group) > cap:
            group = group.iloc[np.sort(rng.choice(len(group), size=cap, replace=False))]
        yield tile_id, group


def _fetch_mosaic_tile(
    tile_id, frame, *, star, resolver, cache, keep_non_mosaic, dequantize_seed, stop_event,
) -> list[dict]:
    if stop_event.is_set():
        return []
    mcfg = star.mosaic
    images = {}
    if tile_id is not None:
        kept, flux, mask, bands = tile_mosaic.slice_mosaic_cutouts(
            resolver.resolve(tile_id, mcfg.bands),
            frame[mcfg.ra_column + mcfg.suffix].to_numpy(dtype=np.float64, copy=False),
            frame[mcfg.dec_column + mcfg.suffix].to_numpy(dtype=np.float64, copy=False),
            cutout_size=mcfg.cutout_size, downsample_map=mcfg.downsample,
            storage_options=mcfg.storage_options, cache=cache,
            min_valid_fraction=mcfg.min_valid_fraction, stop_event=stop_event,
        )
        if stop_event.is_set() or (not keep_non_mosaic and not len(kept)):
            return []
        if not keep_non_mosaic:
            frame = frame.iloc[kept]
            kept = range(len(kept))
        # Each record owns its cutout so a single record cannot pin a whole tile.
        for j, i in enumerate(kept):
            images[i] = {"flux": flux[j].copy(), "band": list(bands)}
            # Without a mask the sequencer treats exact zeros as missing, including
            # measured zeros and fully valid subpixels whose sum cancels.
            if mask[j].any() or (flux[j] == 0).any():
                images[i]["fill_mask"] = mask[j].copy()
        del flux, mask

    records = []
    for i, row in enumerate(_extract_mapped_rows(frame, star)):
        result = star.decode_row(row, dequantize_seed=dequantize_seed, mosaic_image=images.get(i))
        if result["record"] is not None:
            records.append(result["record"])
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
    tile_col = mcfg.tile_column + mcfg.suffix
    cap = mcfg.max_objects_per_tile
    try:
        for frame in reader:
            if frame.empty:
                yield []
                continue
            eligible = _eligible_mask(frame, mcfg)
            candidates = frame if keep_non_mosaic else frame.loc[eligible]
            batch = []
            tile_seen = {}
            offset = 0
            while offset < len(candidates) and len(batch) < rows_per_draw:
                # Keep the partition order when choosing candidates, then group only
                # this draw's rows by tile to avoid reading unnecessary cutouts.
                end = offset + rows_per_draw - len(batch)
                chunk = candidates.iloc[offset:end]
                if keep_non_mosaic:
                    mask = eligible.iloc[offset:end]
                    if not mask.all():
                        batch.extend(fetch_tile(None, chunk.loc[~mask]))
                        chunk = chunk.loc[mask]
                offset = end
                for tile_id, group in chunk.groupby(tile_col, sort=False):
                    if cap is not None:
                        seen = tile_seen.get(tile_id, 0)
                        if seen >= cap:
                            continue
                        group = group.iloc[:cap - seen]
                        tile_seen[tile_id] = seen + len(group)
                    batch.extend(fetch_tile(tile_id, group))
            yield batch[:rows_per_draw]
    finally:
        stop_event.set()


def open_mosaic_draws(
    star, reader, *, seed: int, rows_per_draw: int | None = None
) -> Generator[list[dict], None, None]:
    """Adapt an LSDB star-partition iterator into finite closeable mosaic record draws."""
    mcfg = star.mosaic
    keep_non_mosaic = len(star.catalogs) > 1 or bool(star.catalogs[0]["scalar_columns"])
    resolver = tile_mosaic.TileMosaicResolver(
        mcfg.root, layout=mcfg.layout, path_template=mcfg.path_template, storage_options=mcfg.storage_options,
    )
    cache = BoundedFileCache(mcfg.cache_dir, mcfg.cache_max_bytes) if mcfg.cache_dir else None
    stop_event = threading.Event()
    fetch_tile = partial(
        _fetch_mosaic_tile, star=star, resolver=resolver, cache=cache, keep_non_mosaic=keep_non_mosaic,
        dequantize_seed=seed if rows_per_draw is not None else None, stop_event=stop_event,
    )
    if rows_per_draw is not None:
        yield from _fixed_sample_draws(
            reader, mcfg=mcfg, fetch_tile=fetch_tile, keep_non_mosaic=keep_non_mosaic,
            rows_per_draw=rows_per_draw, stop_event=stop_event,
        )
        return

    frames_read = 0
    rng = np.random.default_rng(seed)

    def tasks():
        nonlocal frames_read
        for frame in reader:
            frames_read += 1
            yield from _iter_tile_tasks(frame, mcfg, keep_non_mosaic=keep_non_mosaic, rng=rng)
            # At the limit pause submission. The ring can still emit records from
            # these frames, resetting the budget before we read another frame.
            while frames_read >= _MAX_EMPTY_FRAMES:
                yield None

    ring = TileShuffleRing(
        tasks(), fetch_tile, ring_tiles=mcfg.ring_tiles, prefetch_tiles=mcfg.prefetch_tiles,
        min_initial_tiles=mcfg.min_initial_tiles, seed=seed, stop_event=stop_event,
    )
    with closing(ring):
        batch = []
        for record in ring:
            frames_read = 0
            batch.append(record)
            if len(batch) == mcfg.draw_size:
                yield batch
                batch = []
        if frames_read >= _MAX_EMPTY_FRAMES:
            raise RuntimeError(
                f"Mosaic catalog {mcfg.name!r} produced no records in {_MAX_EMPTY_FRAMES} consecutive "
                "draws. Check shard coverage, quality flags, WCS and min_valid_fraction."
            )
        if batch:
            yield batch
