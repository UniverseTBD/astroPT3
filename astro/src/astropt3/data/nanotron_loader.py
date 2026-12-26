"""Pack YAML-configured LSDB catalog streams into nanotron micro-batches.

Workers delegate source iteration to ``CatalogStream``. Batches are flattened
because nanotron only moves top-level tensors to the device.
"""

from __future__ import annotations

import math
import queue
import re
import threading
import zlib
from collections.abc import Mapping
from typing import Any

import httpx
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from ..configuration_astropt3 import AstroPT3Config
from ..modalities import BOX_DIM, packed_cu_seqlens, photon_group
from .echo import echo_draw, validate_echo_factor
from .hf_listing import seed_hf_listing, share_hats_metadata, share_hf_listing
from .packing import ObjectSequencer, PackedCollator
from . import telemetry
from .telemetry import ANCHOR_METADATA, install_byte_probe, instrument, telemetry_dir

IMAGE_SHAPE = (3, 160, 160)
LEGACY_NORTH_BANDS = ("bass-g", "bass-r", "mzls-z")
LEGACY_NORTH_CANONICAL_BANDS = ("des-g", "des-r", "des-z")
# DR11 North image pixels are nJy (AB ZP 31.4); convert to LegacySurvey nMgy (ZP 22.5).
NJY_TO_NMGY = np.float32(10.0 ** ((22.5 - 31.4) / 2.5))
_MAX_NET_RETRIES = 60
_MAX_NET_RETRY_WAIT = 120


def hf_config_from_modalities(modalities, **extra) -> AstroPT3Config:
    """Build the HF-side config used by the shared sequencer and collator."""
    return AstroPT3Config(
        modalities=[dict(modality) for modality in modalities],
        **extra,
    )


def flatten_packed_batch(batch: dict, config: AstroPT3Config) -> dict:
    """Convert ``PackedCollator`` output to nanotron's flat input contract.

    Precomputes flat ``int64`` token indices and ``int32`` ``cu_seqlens`` on CPU
    so training avoids GPU ``aten::nonzero`` syncs on boolean masks.
    """
    registry = config.modality_registry()
    input_ids = batch["input_ids"]
    position_ids = batch["position_ids"]
    flat = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "cu_seqlens": packed_cu_seqlens(input_ids, position_ids, config.pad_token_id),
    }
    for name in registry.names():
        modality = registry.get_config(name)
        if name in batch["modality_masks"]:
            mask = batch["modality_masks"][name]
            if mask.shape[1] > 0 and mask[:, 0].any():
                raise ValueError(
                    f"modality {name!r} token at sequence position 0 has no preceding token"
                )
            flat[f"{name}_indices"] = mask.reshape(-1).nonzero(as_tuple=True)[0]
            flat[f"{name}_values"] = batch["modality_values"][name]
            flat[f"{name}_positions"] = batch["modality_positions"][name]
        else:
            flat[f"{name}_indices"] = torch.empty((0,), dtype=torch.long)
            flat[f"{name}_values"] = torch.empty(
                (0, modality.input_size), dtype=torch.float32
            )
            flat[f"{name}_positions"] = (
                torch.empty((0, BOX_DIM), dtype=torch.float32)
                if photon_group(modality) is not None
                else torch.empty((0,), dtype=torch.long)
            )
    return flat


def regroup_micro_batch(flat: dict, names) -> dict:
    """Convert a flat nanotron micro-batch to HF model keyword arguments."""
    shape = flat["input_ids"].shape
    device = flat["input_ids"].device

    def mask_for(name: str) -> torch.Tensor:
        if f"{name}_indices" in flat:
            mask = torch.zeros(shape[0] * shape[1], dtype=torch.bool, device=device)
            mask[flat[f"{name}_indices"]] = True
            return mask.view(shape)
        return flat[f"{name}_mask"]

    active = [name for name in names if flat[f"{name}_values"].shape[0]]
    return {
        "input_ids": flat["input_ids"],
        "position_ids": flat["position_ids"],
        "modality_values": {name: flat[f"{name}_values"] for name in active},
        "modality_masks": {name: mask_for(name) for name in active},
        "modality_positions": {name: flat[f"{name}_positions"] for name in active},
    }


def _as_mapping(value: Any) -> Mapping:
    if hasattr(value, "as_py"):
        value = value.as_py()  # Arrow StructScalar is also a Mapping of boxed scalars.
    if isinstance(value, Mapping):
        return value
    if hasattr(value, "to_dict"):
        try:
            value = value.to_dict(orient="list")
        except TypeError:
            value = value.to_dict()
        if isinstance(value, Mapping):
            return value
    raise ValueError(f"image payload has unsupported type {type(value).__name__}")


def _stack_nested(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == object:
        return np.stack([_stack_nested(item) for item in array])
    return array


def _finite_scalar(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _row_from_map_rows(mapped: Mapping, nested: dict[str, tuple[str, ...]]) -> dict:
    """Reassemble dotted-key arrays without per-record pandas DataFrames.

    ``map_rows`` exposes nested Arrow sub-columns as NumPy arrays; absent
    nested values arrive as empty arrays and become ``None`` here.
    """
    row = dict(mapped)
    for name, subfields in nested.items():
        sub: dict = {}
        present = False
        for field in subfields:
            key = f"{name}.{field}"
            if key not in row:
                continue
            value = row.pop(key)
            sub[field] = value
            if isinstance(value, np.ndarray):
                present = present or bool(value.size)
            else:
                present = present or value is not None
        row[name] = sub if present else None
    return row


def _decode_image_cube(value: Any, *, shape: tuple[int, int, int]) -> tuple[np.ndarray, list[str]]:
    image = _as_mapping(value)
    bands = [str(band) for band in image.get("band", ())]
    if (values := image.get("flux")) is None:
        raise ValueError("image is missing flux")
    flux = _stack_nested(values).astype(np.float32, copy=False)
    if flux.shape != shape:
        raise ValueError(f"image flux has shape {flux.shape}, expected {shape}")
    return flux, bands


def decode_legacy_image(value: Any) -> dict:
    """Decode a DR11 North bass-g/bass-r/mzls-z cube (nJy, ZP 31.4) to nMgy."""
    flux, bands = _decode_image_cube(value, shape=IMAGE_SHAPE)
    if bands != list(LEGACY_NORTH_BANDS):
        raise ValueError(
            f"Legacy North bands must be ordered bass-g/bass-r/mzls-z, got {bands}"
        )
    # Keep internal des-{g,r,z} band keys; band_registry carries BASS/MzLS 4D metadata under source='legacy_north'.
    flux = np.where(np.isfinite(flux), flux, np.float32(0)) * NJY_TO_NMGY
    return {"flux": flux, "band": list(LEGACY_NORTH_CANONICAL_BANDS)}


def decode_legacy_south_image(value: Any) -> dict:
    """Decode the DR10 South griz cube with Legacy's zero-as-missing rule."""
    flux, bands = _decode_image_cube(value, shape=(4, 160, 160))
    if bands != ["des-g", "des-r", "des-i", "des-z"]:
        raise ValueError(f"Legacy South bands must be ordered des-g/r/i/z, got {bands}")
    flux = np.where(np.isfinite(flux), flux, np.float32(0))
    return {"flux": flux, "band": bands}


def _decode_spectrum(value: Any) -> dict:
    if isinstance(value, pd.DataFrame):
        # Column access avoids boxing every cell of a 7781-bin spectrum.
        return {
            "flux": value["flux"].to_numpy(dtype=np.float32, copy=False),
            "lambda": value["lambda"].to_numpy(dtype=np.float32, copy=False),
            "mask": value["mask"].to_numpy(dtype=bool, copy=False),
        }
    spec = _as_mapping(value)
    return {
        "flux": _stack_nested(spec.get("flux")).astype(np.float32, copy=False),
        "lambda": _stack_nested(spec.get("lambda")).astype(np.float32, copy=False),
        "mask": _stack_nested(spec.get("mask")).astype(bool, copy=False),
    }


def consumer_seed(seed: int, rank: int, worker: int, retry_generation: int) -> int:
    """Stable independent seed for one DP-rank/worker/fresh-stream consumer."""
    return zlib.crc32(f"{seed}:{rank}:{worker}:{retry_generation}".encode())


_EXCEPTION_AS_DATA_SUBSCRIPT = re.compile(
    r"'(\w*(Error|Exception))' object is not subscriptable"
)


_RETRYABLE_ERRORS: tuple[type[BaseException], ...] = (httpx.HTTPError, OSError, TimeoutError)
try:
    import httpx2  # huggingface_hub >= 2 raises httpx2.HTTPError (not httpx.HTTPError)
except ImportError:
    pass
else:
    _RETRYABLE_ERRORS = (*_RETRYABLE_ERRORS, httpx2.HTTPError)


def _retryable(error: Exception) -> bool:
    if isinstance(error, _RETRYABLE_ERRORS):
        return True
    if isinstance(error, RuntimeError) and "client has been closed" in str(error):
        return True
    # fsspec can swallow a transport exception into parquet range bytes.
    if isinstance(error, TypeError):
        message = str(error)
        if "can't concat" in message and "to bytes" in message:
            return True
        return bool(_EXCEPTION_AS_DATA_SUBSCRIPT.search(message))
    return False


class PackedMicroBatches(torch.utils.data.IterableDataset):
    """Endless configured LSDB records packed into nanotron micro-batches."""

    def __init__(
        self,
        config: AstroPT3Config,
        micro_batch_size: int,
        seq_len: int,
        *,
        catalog_stream: dict,
        rank: int = 0,
        dp_size: int = 1,
        seed: int = 0,
        echo_factor: int = 1,
    ):
        from .catalog_stream import CatalogStream

        super().__init__()
        validate_echo_factor(echo_factor)
        self.echo_factor = echo_factor
        self.config = config
        self.micro_batch_size = micro_batch_size
        self.seq_len = seq_len
        self.rank = rank
        self.dp_size = dp_size
        self.seed = seed
        self.catalog_stream = CatalogStream(catalog_stream, config)
        self._epoch = 0  # InfiniteStream partition-draw nonce for span ordering
        self.sequencer = ObjectSequencer(config)
        self.collator = PackedCollator(config, seq_len=seq_len)

    def _open_records(self, worker):
        for epoch, records in self._open_draws(worker):
            self._epoch = epoch
            yield from records

    def _open_draws(self, worker, *, stop=None):
        """Yield (epoch, finite record iterator) pairs, one per upstream catalog draw."""
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        return self.catalog_stream.draws(
            seed=self.seed, rank=self.rank, worker_id=worker_id,
            shard=(self.rank * workers + worker_id, self.dp_size * workers),
            stop=stop,
        )

    def _prefetch_packed_draws(self, worker):
        """Pack the next draw on a background thread while echoing the current one."""
        # HfFileSystem only copies cached listings to new threads from the main thread's instance.
        seed_hf_listing(self.catalog_stream.hf_listing)
        ready: queue.Queue[Any] = queue.Queue()
        permits = threading.Semaphore(1)  # 1 lookahead draw beyond the active draw
        stop = threading.Event()
        done = object()

        def produce() -> None:
            draws = None
            try:
                if stop.is_set():
                    return
                draws = self._open_draws(worker, stop=stop)
                for epoch, records in draws:
                    if stop.is_set():
                        return
                    batches = []
                    for batch in self._pack_records(records, flush_tail=True, epoch=epoch):
                        if stop.is_set():
                            return
                        batches.append(batch)
                    if not batches:
                        continue
                    ready.put((epoch, batches))
                    del batches, records
                    permits.acquire()
                    if stop.is_set():
                        return
                if not stop.is_set():
                    ready.put(done)
            except BaseException as exc:
                if not stop.is_set():
                    ready.put(exc)
            finally:
                if close := getattr(draws, "close", None):
                    close()

        thread = threading.Thread(target=produce, name="astropt3-draw-prefetch", daemon=True)
        thread.start()
        try:
            while (item := ready.get()) is not done:
                if isinstance(item, BaseException):
                    raise item
                try:
                    yield item
                finally:
                    item = None
                permits.release()
        finally:
            stop.set()
            permits.release()
            while not ready.empty():
                ready.get_nowait()
            # shortcut: in-flight Dask/HF fetches cannot be interrupted mid-call,
            # so teardown caps wait at 5s; revisit if num_workers=0 needs hard close.
            thread.join(timeout=5.0)

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        worker_id = worker.id if worker else 0
        install_byte_probe(self.rank, worker.id if worker else None)
        if self.echo_factor == 1:
            yield from self._pack_records(self._open_records(worker))
            return
        for epoch, batches in self._prefetch_packed_draws(worker):
            yield from echo_draw(
                batches, self.config, echo_factor=self.echo_factor,
                seed=consumer_seed(self.seed, self.rank, worker_id, epoch),
            )
            del batches

    def _pack_records(self, records, *, flush_tail=False, epoch: int | None = None):
        rows: list[list] = [[] for _ in range(self.micro_batch_size)]
        used = [0] * self.micro_batch_size
        track_anchors = telemetry_dir() is not None
        by_anchor: dict[str, dict[str, int]] = {}

        def flatten(batch):
            flat = flatten_packed_batch(batch, self.config)
            if by_anchor:
                flat[ANCHOR_METADATA] = by_anchor
            return flat

        for record in records:
            obj = self.sequencer.build(
                record, epoch=self._epoch if epoch is None else epoch
            )
            if len(obj) > self.seq_len:
                raise ValueError(
                    f"object of length {len(obj)} exceeds seq_len {self.seq_len}"
                )
            row_index = min(range(len(used)), key=lambda row: (used[row], row))
            if used[row_index] + len(obj) > self.seq_len:
                batch = self.collator.collate_rows(rows)
                expected_shape = (self.micro_batch_size, self.seq_len)
                if batch["input_ids"].shape != expected_shape:
                    raise AssertionError(
                        f"packing mismatch: {batch['input_ids'].shape} != {expected_shape}"
                    )
                yield flatten(batch)
                by_anchor = {}
                rows = [[] for _ in range(self.micro_batch_size)]
                used = [0] * self.micro_batch_size
                row_index = 0
            rows[row_index].append(obj)
            used[row_index] += len(obj)
            if track_anchors and (anchor := record.get("anchor_path")) is not None:
                counts = by_anchor.setdefault(anchor, {"objects": 0, "tokens_nonpad": 0})
                counts["objects"] += 1
                counts["tokens_nonpad"] += len(obj)
        if flush_tail and any(used):
            yield flatten(self.collator.collate_rows(rows))


def build_astropt3_dataloader(
    dataset_args,
    model_config,
    micro_batch_size: int,
    sequence_length: int,
    dp_rank: int,
    dp_size: int,
    num_workers: int = 0,
    seed: int = 0,
    multiprocessing_context: str | None = None,
) -> Any:
    """Build the loader, collectively on all ranks when training under torch.distributed."""
    echo_factor = getattr(dataset_args, "echo_factor", 1)
    validate_echo_factor(echo_factor)
    # Each DP rank echoes its own draws (rank-seeded shuffle), so DP needs no coordination.
    # With accumulation, two exposures of one batch can share an optimizer update.
    config = hf_config_from_modalities(
        model_config.modalities,
        # Fields absent from a partial model_config keep the HF config defaults.
        **{
            field: getattr(model_config, field)
            for field in (
                "jetformer_flow_steps", "jetformer_flow_hidden", "jetformer_flow_depth",
                "jetformer_flow_heads", "jetformer_gmm_k", "jetformer_noise_max",
                "jetformer_noise_min", "scalar_gmm_k", "image_norm_divisor",
                "spectra_norm_divisor", "spiral",
            )
            if hasattr(model_config, field)
        },
    )
    catalog_stream = getattr(dataset_args, "catalog_stream", None)
    if not isinstance(catalog_stream, dict):
        raise ValueError("catalog_stream is required; migrate legacy dataset YAML")
    dataset = PackedMicroBatches(
        config,
        micro_batch_size,
        sequence_length,
        rank=dp_rank,
        dp_size=dp_size,
        seed=seed,
        echo_factor=echo_factor,
        catalog_stream=catalog_stream,
    )
    if dist.is_initialized():
        stream = dataset.catalog_stream
        telemetry._REPO_TO_SOURCE.update({cat["repo"].split("@")[0]: cat["name"] for cat in stream.catalogs})
        if dist.get_world_size() == 1 or dist.get_rank() == 0:
            install_byte_probe(dp_rank, None)
        stream.hf_listing = share_hf_listing(cat["repo"] for cat in stream.catalogs)
        stream.hats_metadata = share_hats_metadata(
            (cat["repo"] for cat in stream.catalogs), listing=stream.hf_listing
        )
    if num_workers and multiprocessing_context is None:
        multiprocessing_context = "spawn"
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        multiprocessing_context=multiprocessing_context,
        in_order=False,  # each worker owns a fixed sky shard; a sparse one must not stall the rest
    )
    return instrument(loader, echo_factor=echo_factor)


def share_tp_batches(loader_factory, tp_group, world_group):
    """Build collectively, then read one stream per DP replica and share its batches."""
    source = dist.get_global_rank(tp_group, 0)
    is_source = dist.get_rank(tp_group) == 0
    device = torch.device("cuda" if dist.get_backend(tp_group) == "nccl" else "cpu")
    failed = torch.zeros((), device=device, dtype=torch.int32)
    batches = setup_error = None
    try:
        loader = loader_factory()  # All ranks receive the listing; only TP leaders start workers.
        batches = iter(loader) if is_source else None
        del loader
    except Exception as exc:
        setup_error = exc
    while True:
        batch: dict[str, torch.Tensor] = {}
        header: list[list[tuple[str, torch.Size, torch.dtype]] | None] = [None]
        error = setup_error
        if batches is not None:
            try:
                batch = {k: v.to(device, non_blocking=True).contiguous() for k, v in next(batches).items()}
                header[0] = [(k, v.shape, v.dtype) for k, v in batch.items()]
            except Exception as exc:
                error = exc
        # Fail across DP replicas too, before any rank enters model collectives.
        failed.fill_(error is not None)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=world_group)
        if failed.item():
            raise RuntimeError("An AstroPT3 catalog reader failed before broadcasting its batch") from error

        dist.broadcast_object_list(header, src=source, group=tp_group, device=device)
        if not is_source:
            assert header[0] is not None
            batch = {k: torch.empty(shape, dtype=dtype, device=device) for k, shape, dtype in header[0]}
        for tensor in batch.values():
            if tensor.numel():
                dist.broadcast(tensor, src=source, group=tp_group)
        yield batch
