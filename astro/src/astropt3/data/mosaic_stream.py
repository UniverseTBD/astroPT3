"""Mosaic stream configuration, async shuffle ring, and CatalogStream adapter."""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, fields
from functools import partial
from typing import Any

import numpy as np

from . import tile_mosaic
from .catalog_uri import resolve_catalog_uri

DEFAULT_MAX_OBJECTS_PER_TILE = 16384
_MAX_EMPTY_FRAMES = 64
_EUCLID_QUALITY = {"vis_det": 1, "det_quality_flag": 0}
MOSAIC_CATALOG_COLUMNS = ("ra", "dec", "tileid", *_EUCLID_QUALITY)


def _validate_mosaic_uri(uri: Any, label: str) -> str:
    if not isinstance(uri, str) or ("://" not in uri and not uri.startswith("/")):
        raise ValueError(f"{label} must be an fsspec URI or absolute path")
    return resolve_catalog_uri(uri)


@dataclass(frozen=True)
class MosaicConfig:
    """Validated configuration for one sky-tile mosaic catalog."""

    root: str
    bands: tuple[str, ...] = tile_mosaic.EUCLID_MER_BANDS
    ring_tiles: int = 2
    draw_size: int = 1024
    max_objects_per_tile: int | None = DEFAULT_MAX_OBJECTS_PER_TILE
    name: str = ""
    suffix: str = ""
    record_key: str = ""

    def __post_init__(self) -> None:
        _validate_mosaic_uri(self.root, "mosaic.root")
        if not isinstance(self.bands, tuple) or not self.bands or any(
            b not in tile_mosaic.EUCLID_MER_BANDS for b in self.bands
        ):
            shown = list(self.bands) if isinstance(self.bands, tuple) else self.bands
            raise ValueError(f"mosaic.bands must name Euclid MER bands, got {shown!r}")
        for key in ("ring_tiles", "draw_size", "max_objects_per_tile"):
            val = getattr(self, key)
            if val is None and key == "max_objects_per_tile":
                continue
            if type(val) is not int or val < 1:
                raise ValueError(f"mosaic.{key} must be a positive integer")


_MOSAIC_ALLOWED_KEYS = {f.name for f in fields(MosaicConfig)} - {"name", "suffix", "record_key"}


def normalize_mosaic_config(raw: Any, **catalog) -> MosaicConfig:
    """Apply defaults and validate only the user-configurable fields."""
    if not isinstance(raw, dict) or set(raw) - _MOSAIC_ALLOWED_KEYS:
        raise ValueError("catalog mosaic config has unknown fields or is not a mapping")
    params = {"root": "", "bands": tile_mosaic.EUCLID_MER_BANDS, **raw}
    if isinstance(params["bands"], list):
        params["bands"] = tuple(params["bands"])
    return MosaicConfig(**params, **catalog)


class TileShuffleRing:
    """Sample uniformly over records in a bounded ring of prefetched tiles."""

    def __init__(
        self,
        tile_tasks: Iterator[tuple[Any, Any]],
        fetch_fn: Callable[[Any, Any], list[dict]],
        *,
        ring_tiles: int = 2,
        seed: int = 0,
        stop_event: threading.Event | None = None,
        on_tile: Callable[[], None] | None = None,
    ):
        if ring_tiles < 1:
            raise ValueError("ring_tiles must be >= 1")
        self._tasks = tile_tasks
        self._fetch_fn = fetch_fn
        self._ring_tiles = ring_tiles
        self._minimum = ring_tiles
        self._rng = np.random.default_rng(seed)
        self._stop = stop_event or threading.Event()
        self._on_tile = on_tile
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tile-prefetch")
        self._pending: Future[list[dict]] | None = None
        self._ring: list[list[dict]] = []

    def _prefetch(self) -> None:
        if self._pending is None and (task := next(self._tasks, None)) is not None:
            self._pending = self._pool.submit(self._fetch_fn, *task)

    def __iter__(self) -> Iterator[dict]:
        return self

    def __next__(self) -> dict:
        if self._stop.is_set():
            raise StopIteration
        self._prefetch()
        while self._pending is not None and len(self._ring) < self._ring_tiles:
            if len(self._ring) >= self._minimum and not self._pending.done():
                break
            pending, self._pending = self._pending, None
            if records := pending.result():
                self._ring.append(records)
                if self._on_tile is not None:
                    self._on_tile()
            self._prefetch()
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
            self._prefetch()
        return record

    def close(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._pending = None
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
    eligible = frame["tileid" + suffix].notna()
    eligible &= frame["ra" + suffix].notna() & frame["dec" + suffix].notna()
    for name, expected in _EUCLID_QUALITY.items():
        if name + suffix in frame:
            eligible &= frame[name + suffix] == expected
    return eligible.fillna(False).astype(bool)


def _iter_tile_tasks(
    frame, mcfg: MosaicConfig, *, keep_non_mosaic: bool, rng: np.random.Generator
) -> Iterator[tuple[Any, Any]]:
    tile_col = "tileid" + mcfg.suffix
    cap = mcfg.max_objects_per_tile
    if frame.empty:
        return
    eligible = _eligible_mask(frame, mcfg)
    tasks: list[tuple[Any, Any]] = list(frame.loc[eligible].groupby(tile_col, sort=False))
    if keep_non_mosaic and not eligible.all():
        others = frame.loc[~eligible]
        tasks.extend(
            (None, others.iloc[start : start + mcfg.draw_size])
            for start in range(0, len(others), mcfg.draw_size)
        )
        del others
    del frame
    rng.shuffle(tasks)
    for tile_id, group in tasks:
        if tile_id is not None and cap is not None and len(group) > cap:
            group = group.iloc[np.sort(rng.choice(len(group), size=cap, replace=False))]
        yield tile_id, group


def _fetch_mosaic_tile(
    tile_id, frame, *, star, resolver, keep_non_mosaic, dequantize_seed, stop_event,
) -> list[dict]:
    if stop_event.is_set():
        return []
    mcfg = star.mosaic
    images = {}
    if tile_id is not None:
        kept, flux, mask, bands = tile_mosaic.slice_mosaic_cutouts(
            resolver.resolve(tile_id, mcfg.bands),
            frame["ra" + mcfg.suffix].to_numpy(dtype=np.float64, copy=False),
            frame["dec" + mcfg.suffix].to_numpy(dtype=np.float64, copy=False),
            stop_event=stop_event,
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
    tile_col = "tileid" + mcfg.suffix
    cap = mcfg.max_objects_per_tile
    try:
        for frame in reader:
            if frame.empty:
                yield []
                continue
            eligible = _eligible_mask(frame, mcfg)
            candidates = frame if keep_non_mosaic else frame.loc[eligible]
            elig_arr = eligible.to_numpy(dtype=bool, copy=False) if keep_non_mosaic else None
            taken = np.zeros(len(candidates), dtype=bool)
            batch = []
            tile_seen = {}
            while len(batch) < rows_per_draw:
                # Keep partition order when picking candidates, then group by tile.
                remaining = np.flatnonzero(~taken)
                if not len(remaining):
                    break
                pos = remaining[: rows_per_draw - len(batch)]
                taken[pos] = True
                if elig_arr is not None:
                    elig_pos = elig_arr[pos]
                    if not elig_pos.all():
                        batch.extend(fetch_tile(None, candidates.iloc[pos[~elig_pos]]))
                    pos = pos[elig_pos]
                if not len(pos):
                    continue
                groups: dict[Any, list[int]] = {}
                for idx, tile_id in zip(pos.tolist(), candidates[tile_col].iloc[pos].tolist(), strict=True):
                    groups.setdefault(tile_id, []).append(idx)
                for tile_id, group_pos in groups.items():
                    if len(batch) >= rows_per_draw:
                        break
                    seen = tile_seen.get(tile_id, 0)
                    limit = None if cap is None else cap - seen
                    if limit is not None and limit <= 0:
                        continue
                    if limit is not None:
                        group_pos = group_pos[:limit]
                    # Pull a small same-tile buffer so dropped cutouts do not re-download this tile.
                    extra_need = min(rows_per_draw, max(16, len(group_pos) // 2))
                    if limit is not None:
                        extra_need = min(extra_need, max(0, limit - len(group_pos)))
                    if extra_need > 0:
                        same = (~taken) & (candidates[tile_col] == tile_id).fillna(False).to_numpy(
                            dtype=bool, copy=False
                        )
                        if elig_arr is not None:
                            same &= elig_arr
                        extra = np.flatnonzero(same)[:extra_need]
                        if len(extra):
                            taken[extra] = True
                            group_pos = [*group_pos, *extra.tolist()]
                    tile_seen[tile_id] = seen + len(group_pos)
                    batch.extend(fetch_tile(tile_id, candidates.iloc[group_pos]))
            yield batch[:rows_per_draw]
    finally:
        stop_event.set()


def open_mosaic_draws(
    star, reader, *, seed: int, rows_per_draw: int | None = None
) -> Generator[list[dict], None, None]:
    """Adapt an LSDB star-partition iterator into finite closeable mosaic record draws."""
    mcfg = star.mosaic
    keep_non_mosaic = len(star.catalogs) > 1 or bool(star.catalogs[0]["scalar_columns"])
    resolver = tile_mosaic.TileMosaicResolver(mcfg.root)
    stop_event = threading.Event()
    fetch_tile = partial(
        _fetch_mosaic_tile, star=star, resolver=resolver, keep_non_mosaic=keep_non_mosaic,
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

    def reset_empty() -> None:
        nonlocal frames_read
        frames_read = 0

    def tasks():
        nonlocal frames_read
        for frame in reader:
            frames_read += 1
            yield from _iter_tile_tasks(frame, mcfg, keep_non_mosaic=keep_non_mosaic, rng=rng)
            if frames_read >= _MAX_EMPTY_FRAMES:
                return

    ring = TileShuffleRing(
        tasks(), fetch_tile, ring_tiles=mcfg.ring_tiles,
        seed=seed, stop_event=stop_event, on_tile=reset_empty,
    )
    with closing(ring):
        batch = []
        for record in ring:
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
