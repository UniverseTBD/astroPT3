"""ADR 0014 §3 instrumentation: wire bytes in, loss-bearing tokens out.

Two halves, because the numbers live in different processes:

- **Byte probe** — measures returned ``HfFileSystemFile._fetch_range`` and
  ``HfFileSystemStreamFile.read`` payloads, not request counts. The latter
  includes whole-file metadata reads that bypass the range reader. It runs
  inside each loader worker (or the main process with zero workers), writing
  its own world-rank/worker byte log: one line per returned payload with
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
from .echo import ECHO_METADATA

TELEMETRY_DIR_ENV = "ASTROPT3_TELEMETRY_DIR"
ANCHOR_METADATA = "_astropt3_anchors"

_CATALOG_SOURCES = {
    "legacy": "hf://datasets/hugging-science/MMU_LegacySurvey_North_DR11",
    "desi": "hf://datasets/hugging-science/mmu_desi_DR1",
    "legacy_south": "hf://datasets/hugging-science/mmu_legacysurvey_dr10_south_21",
}
_REPO_TO_SOURCE = {
    catalog.split("hf://datasets/")[-1].split("@")[0]: source
    for source, catalog in _CATALOG_SOURCES.items()
}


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
    """Attribute a hub path to a catalog source, for per-source byte totals."""
    for repo, source in _REPO_TO_SOURCE.items():
        if repo in path:
            return source
    return "unknown"


# -- byte probe (runs inside each loader worker) ------------------------------

_probe_pid: int | None = None


def install_byte_probe(rank: int = 0, worker: int | None = None) -> bool:
    """Log returned range and streaming-read payloads, including duplicates.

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
    try:
        from huggingface_hub.hf_file_system import (
            HfFileSystemFile,
            HfFileSystemStreamFile,
        )
    except ImportError:  # hub not installed (synthetic-only runs)
        return False

    world_rank = int(os.environ.get("RANK", rank))
    consumer = "main" if worker is None else f"w{worker}"
    log_path = directory / f"bytes.rank{world_rank}.{consumer}.jsonl"
    log_path.touch()  # an empty log still proves the probe was installed
    lock = Lock()

    def record(file, payload, start, began, clock):
        path = str(getattr(file, "path", ""))
        entry = {
            "t": began, "wait_s": time.perf_counter() - clock,
            "rank": world_rank, "dp_rank": rank, "worker": worker,
            "source": source_of_path(path), "path": path,
            "start": start, "end": start + len(payload), "bytes": len(payload),
        }
        # Dask fetches several partitions concurrently in this process.
        # pi-lens-ignore: unchecked-throwing-call-python -- failed logging must fail the benchmark
        with lock, open(log_path, "a") as log:
            log.write(json.dumps(entry) + "\n")

    original = getattr(HfFileSystemFile._fetch_range, "__wrapped__", HfFileSystemFile._fetch_range)
    original_read = getattr(HfFileSystemStreamFile.read, "__wrapped__", HfFileSystemStreamFile.read)

    @wraps(original)
    def _fetch_range(self, start: int, end: int) -> bytes:
        began, clock = time.time(), time.perf_counter()
        payload = original(self, start, end)
        record(self, payload, start, began, clock)
        return payload

    @wraps(original_read)
    def read(self, length=-1):
        began, clock, start = time.time(), time.perf_counter(), self.loc
        payload = original_read(self, length)
        record(self, payload, start, began, clock)
        return payload

    HfFileSystemFile._fetch_range = _fetch_range
    HfFileSystemStreamFile.read = read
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
        if key.endswith("_indices"):
            name = key[: -len("_indices")]
            # pi-lens-ignore: unchecked-throwing-call-python
            count = int(value.numel())
            if count:
                for prefix in prefixes:
                    totals = _counters[f"{prefix}loss_tokens"]
                    totals[name] = totals.get(name, 0) + count
        elif key.endswith("_mask"):
            name = key[: -len("_mask")]
            if f"{name}_indices" in flat:
                continue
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
