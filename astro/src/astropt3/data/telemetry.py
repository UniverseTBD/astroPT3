"""ADR 0014 §3 instrumentation: wire bytes in, loss-bearing tokens out.

Two halves, because the numbers live in different processes:

- **Byte probe** — measures returned payloads from ``HfFileSystemFile._fetch_range``,
  ``HfFileSystemStreamFile.read``, ``S3File._fetch_range`` / ``S3FileSystem._cat_file``,
  and ``HTTPFile._fetch_range`` / ``HTTPFile._fetch_all`` / ``HTTPStreamFile.read`` / ``HTTPFileSystem._cat_file``,
  not request counts. It runs inside each loader worker (or the main process with zero
  workers), writing its own world-rank/worker byte log: one line per returned payload with
  the fields §3 asks for — rank, worker, source, path, byte range, payload
  bytes, fetch wait.
- **Step counters** — accumulated in the MAIN process by :class:`TelemetryLoader`,
  because worker-process counters have no way back to the trainer. Everything
  §3 wants per step is recoverable from the flat micro-batch itself
  (non-padding tokens, loss-bearing tokens and target values per modality,
  packing utilisation) plus the measured wait on ``next()``.

The two halves are joined offline by ``scripts/bench_report.py`` on
(rank, wall-clock window). Its optional ``--object-log`` join (distinct base
objects and replica counts via ``#n`` suffixes) needs a per-object log the
loader no longer writes (ADR 0015 dropped ``object_id_log`` with the rest of
the dataset-checkpoint machinery); byte and step-counter telemetry are
unaffected.

Counters and byte probes are off unless ``$ASTROPT3_TELEMETRY_DIR`` is set.
Echo-enabled loaders still strip worker metadata before the device mover.
"""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache, wraps
from pathlib import Path
from threading import Lock
from typing import Any

from ..tokenization import BOS_ID, PAD_ID
from .catalog_uri import FSSPEC_SCHEMES, hf_repo_path
from .echo import ECHO_METADATA

TELEMETRY_DIR_ENV = "ASTROPT3_TELEMETRY_DIR"
ANCHOR_METADATA = "_astropt3_anchors"

_CATALOG_SOURCES = {
    "legacy": "hf://datasets/hugging-science/MMU_LegacySurvey_North_DR11",
    "desi": "hf://datasets/hugging-science/mmu_desi_DR1",
    "legacy_south": "hf://datasets/hugging-science/mmu_legacysurvey_dr10_south_21",
    "euclid": "s3://nasa-irsa-euclid-dr1",
    "roman": "s3://nasa-irsa-simulations/openuniverse2024",
}


def _normalize_source_prefix(uri: str) -> str:
    if (hf_path := hf_repo_path(uri)) is not None:
        return hf_path.split("@")[0].rstrip("/")
    if "://" in uri:
        scheme, rest = uri.split("://", 1)
        if scheme in FSSPEC_SCHEMES:
            return rest.rstrip("/")
    return uri.rstrip("/")


_REPO_TO_SOURCE = {
    _normalize_source_prefix(catalog): source
    for source, catalog in _CATALOG_SOURCES.items()
}


def register_catalog_sources(catalogs) -> None:
    """Register catalog repo and mosaic prefixes for per-source wire byte attribution."""
    for cat in catalogs:
        name = cat["name"]
        if repo := cat.get("repo"):
            if prefix := _normalize_source_prefix(repo):
                _REPO_TO_SOURCE[prefix] = name
        mosaic = cat.get("mosaic")
        if isinstance(mosaic, dict) and (root := mosaic.get("root")):
            if prefix := _normalize_source_prefix(root):
                _REPO_TO_SOURCE[prefix] = name


@lru_cache(maxsize=4)
def _resolved_dir(raw: str) -> Path:
    path = Path(raw)
    path.mkdir(parents=True, exist_ok=True)
    return path


def telemetry_dir() -> Path | None:
    """The configured output directory, or None when instrumentation is off.

    Cached: the trainer calls this once per step, and an mkdir per step on
    BeeGFS is a needless round trip in the logging path.
    """
    raw = os.environ.get(TELEMETRY_DIR_ENV)
    return _resolved_dir(raw) if raw else None


def source_of_path(path: str) -> str:
    """Attribute a hub/S3/HTTP/local path to a catalog source, for per-source byte totals."""
    best_source = "unknown"
    best_len = -1
    for repo, source in _REPO_TO_SOURCE.items():
        if repo and repo in path and len(repo) > best_len:
            best_source = source
            best_len = len(repo)
    return best_source


# -- byte probe (runs inside each loader worker) ------------------------------

_probe_pid: int | None = None


def _unwrap_probe(fn):
    return getattr(fn, "_astropt3_probe_orig", fn)


def install_byte_probe(rank: int = 0, worker: int | None = None) -> bool:
    """Log returned range and streaming-read payloads for HF, S3, and HTTP fsspec reads.

    Idempotent per process (each DataLoader worker is its own process and
    calls this once from :meth:`PackedMicroBatches.__iter__`). Returns whether
    the probe is active.
    """
    global _probe_pid
    if _probe_pid == os.getpid():
        return True
    directory = telemetry_dir()
    if directory is None:
        return False

    world_rank = int(os.environ.get("RANK", rank))
    consumer = "main" if worker is None else f"w{worker}"
    log_path = directory / f"bytes.rank{world_rank}.{consumer}.jsonl"
    lock = Lock()

    def record_path(path: str, payload: bytes, start: int, began: float, clock: float) -> None:
        entry = {
            "t": began, "wait_s": time.perf_counter() - clock,
            "rank": world_rank, "dp_rank": rank, "worker": worker,
            "source": source_of_path(path), "path": path,
            "start": start, "end": start + len(payload), "bytes": len(payload),
        }
        # Dask / concurrent tile readers fetch several ranges concurrently in this process.
        # pi-lens-ignore: unchecked-throwing-call-python -- failed logging must fail the benchmark
        with lock, open(log_path, "a") as log:
            log.write(json.dumps(entry) + "\n")

    def _s3_path(raw: str) -> str:
        return raw if raw.startswith("s3://") else f"s3://{raw.lstrip('/')}"

    def _wrap_fetch(cls, path_of):
        orig = _unwrap_probe(cls._fetch_range)

        @wraps(orig)
        def wrapped(self, start: int, end: int) -> bytes:
            began, clock = time.time(), time.perf_counter()
            payload = orig(self, start, end)
            record_path(path_of(self), payload, start, began, clock)
            return payload

        wrapped._astropt3_probe_orig = orig  # type: ignore[attr-defined]
        cls._fetch_range = wrapped

    def _wrap_read(cls, path_of):
        orig = _unwrap_probe(cls.read)

        @wraps(orig)
        def wrapped(self, *args, **kwargs):
            began, clock, start = time.time(), time.perf_counter(), getattr(self, "loc", 0)
            payload = orig(self, *args, **kwargs)
            record_path(path_of(self), payload, start, began, clock)
            return payload

        wrapped._astropt3_probe_orig = orig  # type: ignore[attr-defined]
        cls.read = wrapped

    def _wrap_async_cat(cls, path_of, *, start_arg_idx: int):
        from fsspec.asyn import sync_wrapper

        orig = _unwrap_probe(cls._cat_file)

        @wraps(orig)
        async def wrapped(self, path, *args, **kwargs):
            began, clock = time.time(), time.perf_counter()
            payload = await orig(self, path, *args, **kwargs)
            start = kwargs.get("start", args[start_arg_idx] if len(args) > start_arg_idx else None)
            offset = int(start) if isinstance(start, int) and start >= 0 else 0
            record_path(path_of(path), payload, offset, began, clock)
            return payload

        wrapped._astropt3_probe_orig = orig  # type: ignore[attr-defined]
        cls._cat_file = wrapped
        # AsyncFileSystem.__init__ binds self.cat_file onto cached instances; rebind them too.
        for inst in list(getattr(cls, "_cache", {}).values()):
            if isinstance(inst, cls):
                inst.cat_file = sync_wrapper(inst._cat_file, obj=inst)

    hooked = False

    try:
        from huggingface_hub.hf_file_system import (
            HfFileSystemFile,
            HfFileSystemStreamFile,
        )
    except ImportError:
        pass
    else:
        _wrap_fetch(HfFileSystemFile, lambda self: str(getattr(self, "path", "")))
        _wrap_read(HfFileSystemStreamFile, lambda self: str(getattr(self, "path", "")))
        hooked = True

    try:
        import s3fs.core as s3fs_core
    except ImportError:
        pass
    else:
        _wrap_fetch(s3fs_core.S3File, lambda self: _s3_path(str(getattr(self, "path", ""))))
        _wrap_async_cat(s3fs_core.S3FileSystem, lambda p: _s3_path(str(p)), start_arg_idx=1)
        hooked = True

    try:
        import fsspec.implementations.http as http_fs
        from fsspec.caching import AllBytes
    except ImportError:
        pass
    else:
        http_path = lambda self: str(getattr(self, "url", getattr(self, "path", "")))
        _wrap_fetch(http_fs.HTTPFile, http_path)
        orig_fetch_all = _unwrap_probe(http_fs.HTTPFile._fetch_all)

        @wraps(orig_fetch_all)
        def wrapped_fetch_all(self):
            already_cached = isinstance(getattr(self, "cache", None), AllBytes)
            began, clock = time.time(), time.perf_counter()
            result = orig_fetch_all(self)
            if not already_cached:
                data = getattr(getattr(self, "cache", None), "data", None)
                if isinstance(data, (bytes, bytearray, memoryview)):
                    record_path(http_path(self), data, 0, began, clock)
            return result

        wrapped_fetch_all._astropt3_probe_orig = orig_fetch_all  # type: ignore[attr-defined]
        http_fs.HTTPFile._fetch_all = wrapped_fetch_all
        _wrap_read(http_fs.HTTPStreamFile, http_path)
        _wrap_async_cat(http_fs.HTTPFileSystem, lambda u: str(u), start_arg_idx=0)
        hooked = True

    if not hooked:
        return False
    log_path.touch()  # an empty log still proves the probe was installed
    _probe_pid = os.getpid()
    return True


# -- per-step counters (main process) -----------------------------------------

_counters: dict[str, Any] = {}


def _blank() -> dict[str, Any]:
    record = {
        "micro_batches": 0,
        "loader_wait_s": 0.0,
        "tokens_total": 0,
        "tokens_nonpad": 0,
        "rows": 0,
        "loss_tokens": {},
        "target_values": {},
        "anchor_counts": {},
        "echo_index": 0,
        "echo_factor": 1,
    }
    for prefix in ("fresh", "replayed"):
        record.update({
            f"{prefix}_micro_batches": 0, f"{prefix}_tokens_nonpad": 0,
            f"{prefix}_rows": 0, f"{prefix}_loss_tokens": {}, f"{prefix}_target_values": {},
            f"{prefix}_anchor_counts": {},
        })
    return record


def observe_micro_batch(flat: dict, wait_s: float, *, echo_index=0, echo_factor=1, anchor_counts=None) -> None:
    """Accumulate one flat micro-batch into the current step's counters.

    ``{m}_mask`` counts loss-bearing tokens per modality (which is also the
    per-step composition measurement ADR 0014 §4 wants — exact, unlike
    inferring composition from object ids); ``{m}_values`` counts the valid
    target dimensions behind ``E_values``. ``rows`` counts galaxies (packed
    objects), via ``<|bos|>`` occurrences — packing puts several objects per
    row, so this is not ``input_ids.shape[0]``.
    """
    if not _counters:
        _counters.update(_blank())
    input_ids = flat.get("input_ids")
    if input_ids is None:
        return
    _counters.update(echo_index=echo_index, echo_factor=echo_factor)
    prefixes = ("", "fresh_" if echo_index == 0 else "replayed_")
    _counters["loader_wait_s"] += wait_s
    # pi-lens-ignore: unchecked-throwing-call-python
    _counters["tokens_total"] += int(input_ids.numel())
    counts = {
        "micro_batches": 1,
        "tokens_nonpad": int((input_ids != PAD_ID).sum().item()),
        "rows": int((input_ids == BOS_ID).sum().item()),
    }
    for prefix in prefixes:
        for key, count in counts.items():
            _counters[f"{prefix}{key}"] += count
        for anchor, anchor_batch in (anchor_counts or {}).items():
            totals = _counters[f"{prefix}anchor_counts"].setdefault(anchor, {"objects": 0, "tokens_nonpad": 0})
            for key, count in anchor_batch.items():
                totals[key] += count
    for key, value in flat.items():
        if key.endswith("_mask"):
            name = key[: -len("_mask")]
            # pi-lens-ignore: unchecked-throwing-call-python
            count = int(value.sum().item())
            if count:
                for prefix in prefixes:
                    totals = _counters[f"{prefix}loss_tokens"]
                    totals[name] = totals.get(name, 0) + count
        elif key.endswith("_values"):
            name = key[: -len("_values")]
            # pi-lens-ignore: unchecked-throwing-call-python
            count = int(value.numel())
            if count:
                for prefix in prefixes:
                    totals = _counters[f"{prefix}target_values"]
                    totals[name] = totals.get(name, 0) + count


def drain_step() -> dict[str, Any]:
    """Return and reset the accumulated counters, with derived ratios.

    ``utilisation_packing`` is the §2a MFU factor: padding earns no credit,
    so a padded-out packed row is wasted compute exactly as a stall is
    wasted time.

    ``rows_per_s`` is galaxies delivered per second of ``loader_wait_s`` —
    the main process was blocked on the loader for exactly that long, so
    this is the loader's own throughput, isolated from step compute time
    (the number a fair loader-backend comparison wants).
    """
    record = dict(_counters) if _counters else _blank()
    _counters.clear()
    total = record["tokens_total"]
    record["utilisation_packing"] = (
        record["tokens_nonpad"] / total if total else 0.0
    )
    record["rows_per_s"] = (
        record["rows"] / record["loader_wait_s"] if record["loader_wait_s"] else 0.0
    )
    return record


def write_step(step: int, record: dict, rank: int = 0) -> None:
    """Append one per-step record; ``rank`` is the WORLD rank, not DP rank."""
    directory = telemetry_dir()
    if directory is None:
        return
    # pi-lens-ignore: unchecked-throwing-call-python
    with open(directory / f"steps.rank{rank}.jsonl", "a") as log:
        log.write(json.dumps({"step": step, **record, "rank": rank}) + "\n")


# -- loader wrapper -----------------------------------------------------------


class TelemetryLoader:
    """Times ``next()`` on a DataLoader and observes each micro-batch.

    Everything else proxies through, so ``loader_state_dict`` (which asks for
    ``state_dict``/``num_workers``) and checkpoint resume are unaffected. The
    wait measured here IS the GPU-visible stall: it is the main process
    blocking on the loader, regardless of how many workers feed it.
    """

    _loader: Any = None  # class attribute: keeps __getattr__ from recursing

    def __init__(self, loader, *, enabled=True):
        self._loader = loader
        self._enabled = enabled
        self.echo_index = 0
        self.echo_factor = 1

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        iterator = iter(self._loader)
        while True:
            began = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            wait_s = time.perf_counter() - began
            if ECHO_METADATA in batch or ANCHOR_METADATA in batch:
                batch = dict(batch)
            self.echo_index, self.echo_factor = batch.pop(ECHO_METADATA, (0, 1))
            anchor_counts = batch.pop(ANCHOR_METADATA, None)
            if self._enabled:
                observe_micro_batch(
                    batch, wait_s, echo_index=self.echo_index, echo_factor=self.echo_factor,
                    anchor_counts=anchor_counts,
                )
            yield batch


def instrument(loader, *, echo_factor=1):
    """Strip echo metadata even with counters off; leave plain loaders untouched."""
    enabled = telemetry_dir() is not None
    return TelemetryLoader(loader, enabled=enabled) if enabled or echo_factor > 1 else loader
