"""Pack YAML-configured LSDB catalog streams into nanotron micro-batches.

Workers delegate source iteration to ``CatalogStream``. Batches are flattened
because nanotron only moves top-level tensors to the device.
"""

from __future__ import annotations

import math
import re
import zlib
from collections.abc import Mapping
from typing import Any

import httpx
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from ..configuration_astropt3 import AstroPT3Config
from .echo import echo_draw, validate_echo_factor
from .hf_listing import share_hats_metadata, share_hf_listing
from .packing import ObjectSequencer, PackedCollator
from . import telemetry
from .telemetry import ANCHOR_METADATA, install_byte_probe, instrument, telemetry_dir

IMAGE_SHAPE = (3, 152, 152)
_MAX_NET_RETRIES = 60
_MAX_NET_RETRY_WAIT = 120


def hf_config_from_modalities(modalities, **extra) -> AstroPT3Config:
    """Build the HF-side config used by the shared sequencer and collator."""
    return AstroPT3Config(
        modalities=[dict(modality) for modality in modalities],
        **extra,
    )


def flatten_packed_batch(batch: dict, config: AstroPT3Config, seq_len: int) -> dict:
    """Convert ``PackedCollator`` output to nanotron's flat input contract."""
    registry = config.modality_registry()
    batch_size = batch["input_ids"].shape[0]
    flat = {
        "input_ids": batch["input_ids"],
        "position_ids": batch["position_ids"],
    }
    for name in registry.names():
        modality = registry.get_config(name)
        if name in batch["modality_masks"]:
            flat[f"{name}_mask"] = batch["modality_masks"][name]
            flat[f"{name}_values"] = batch["modality_values"][name]
            flat[f"{name}_positions"] = batch["modality_positions"][name]
        else:
            flat[f"{name}_mask"] = torch.zeros(
                (batch_size, seq_len), dtype=torch.bool
            )
            flat[f"{name}_values"] = torch.empty(
                (0, modality.input_size), dtype=torch.float32
            )
            if modality.pos_type == "index":
                flat[f"{name}_positions"] = torch.empty((0,), dtype=torch.long)
            else:
                flat[f"{name}_positions"] = torch.empty(
                    (0, modality.pos_input_size), dtype=torch.float32
                )
    return flat


def regroup_micro_batch(flat: dict, names) -> dict:
    """Convert a flat nanotron micro-batch to HF model keyword arguments."""
    return {
        "input_ids": flat["input_ids"],
        "position_ids": flat["position_ids"],
        "modality_values": {
            name: flat[f"{name}_values"]
            for name in names
            if flat[f"{name}_values"].shape[0]
        },
        "modality_masks": {
            name: flat[f"{name}_mask"]
            for name in names
            if flat[f"{name}_mask"].any()
        },
        "modality_positions": {
            name: flat[f"{name}_positions"]
            for name in names
            if flat[f"{name}_values"].shape[0]
        },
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


def decode_legacy_image(value: Any, *, shape: tuple[int, int, int] = IMAGE_SHAPE) -> dict:
    """Decode one LegacySurvey image payload to the ``ObjectSequencer`` contract."""
    image = _as_mapping(value)
    bands = [str(band) for band in image.get("band", ())]
    if (values := image.get("flux")) is None:
        raise ValueError("image is missing flux")
    flux = _stack_nested(values).astype(np.float32, copy=False)
    if flux.shape != shape:
        raise ValueError(f"image flux has shape {flux.shape}, expected {shape}")
    if len(bands) != shape[0]:
        raise ValueError(f"image has {len(bands)} bands, expected {shape[0]}")
    return {"flux": flux, "band": bands}


def decode_legacy_south_image(value: Any) -> dict:
    """Decode the DR10 South griz cube with Legacy's zero-as-missing rule."""
    image = _as_mapping(value)
    bands = list(image.get("band", ()))
    if bands != ["des-g", "des-r", "des-i", "des-z"]:
        raise ValueError(f"Legacy South bands must be ordered des-g/r/i/z, got {bands}")
    decoded = decode_legacy_image(image, shape=(4, 160, 160))
    flux = decoded["flux"]
    decoded["flux"] = np.where(np.isfinite(flux), flux, np.float32(0))
    return decoded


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


def _retryable(error: Exception) -> bool:
    if isinstance(error, (httpx.HTTPError, OSError, TimeoutError)):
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
        for records in self._open_draws(worker):
            yield from records

    def _open_draws(self, worker):
        """Yield finite record iterators, one per upstream catalog draw."""
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        for epoch, records in self.catalog_stream.draws(
            seed=self.seed, rank=self.rank, worker_id=worker_id,
            shard=(self.rank * workers + worker_id, self.dp_size * workers),
        ):
            self._epoch = epoch
            yield records

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        worker_id = worker.id if worker else 0
        install_byte_probe(self.rank, worker.id if worker else None)
        if self.echo_factor == 1:
            yield from self._pack_records(self._open_records(worker))
            return
        for records in self._open_draws(worker):
            batches = list(self._pack_records(records, flush_tail=True))
            yield from echo_draw(
                batches, self.config, echo_factor=self.echo_factor,
                seed=consumer_seed(self.seed, self.rank, worker_id, self._epoch),
            )
            del batches

    def _pack_records(self, records, *, flush_tail=False):
        # Online best-fit across an open pool of `micro_batch_size` rows (#115).
        # Rows retire individually (exact-fit or FIFO on overflow) instead of
        # flushing all `micro_batch_size` rows together when one large object arrives.
        open_rows: list[tuple[list, int, dict[str, dict[str, int]]]] = []
        ready_rows: list[tuple[list, int, dict[str, dict[str, int]]]] = []
        waiting_rows = 0  # Oldest open rows passed over at the last emission.
        track_anchors = telemetry_dir() is not None
        expected_shape = (self.micro_batch_size, self.seq_len)

        def record_anchor(row_anchors, anchor, length):
            if anchor is None:
                return
            counts = row_anchors.setdefault(anchor, {"objects": 0, "tokens_nonpad": 0})
            counts["objects"] += 1
            counts["tokens_nonpad"] += length

        def emit(chunk):
            rows = [objs for objs, _, _ in chunk]
            if len(rows) < self.micro_batch_size:
                rows.extend([] for _ in range(self.micro_batch_size - len(rows)))
            batch = self.collator.collate_rows(rows)
            if batch["input_ids"].shape != expected_shape:
                raise AssertionError(
                    f"packing mismatch: {batch['input_ids'].shape} != {expected_shape}"
                )
            flat = flatten_packed_batch(batch, self.config, self.seq_len)
            if track_anchors:
                by_anchor: dict[str, dict[str, int]] = {}
                for _, _, row_anchors in chunk:
                    for anchor, counts in row_anchors.items():
                        merged = by_anchor.setdefault(
                            anchor, {"objects": 0, "tokens_nonpad": 0}
                        )
                        merged["objects"] += counts["objects"]
                        merged["tokens_nonpad"] += counts["tokens_nonpad"]
                if by_anchor:
                    flat[ANCHOR_METADATA] = by_anchor
            return flat

        for record in records:
            obj = self.sequencer.build(record, epoch=self._epoch)
            length = len(obj)
            if length > self.seq_len:
                raise ValueError(
                    f"object of length {length} exceeds seq_len {self.seq_len}"
                )
            anchor = record.get("anchor_path") if track_anchors else None
            if length == self.seq_len:
                row_anchors: dict[str, dict[str, int]] = {}
                record_anchor(row_anchors, anchor, length)
                ready_rows.append(([obj], length, row_anchors))
            else:
                best_index = None
                best_used = -1
                for index, (_, used, _) in enumerate(open_rows):
                    if used + length <= self.seq_len and used > best_used:
                        best_used = used
                        best_index = index
                if best_index is not None:
                    row_objs, used, row_anchors = open_rows[best_index]
                    row_objs.append(obj)
                    record_anchor(row_anchors, anchor, length)
                    new_used = used + length
                    if new_used == self.seq_len:
                        ready_rows.append((row_objs, new_used, row_anchors))
                        open_rows.pop(best_index)
                        if best_index < waiting_rows:
                            waiting_rows -= 1
                    else:
                        open_rows[best_index] = (row_objs, new_used, row_anchors)
                else:
                    if len(open_rows) == self.micro_batch_size:
                        ready_rows.append(open_rows.pop(0))
                        waiting_rows = max(0, waiting_rows - 1)
                    row_anchors = {}
                    record_anchor(row_anchors, anchor, length)
                    open_rows.append(([obj], length, row_anchors))
            while len(ready_rows) >= self.micro_batch_size:
                if waiting_rows:
                    ready_rows[:0] = open_rows[:waiting_rows]
                    del open_rows[:waiting_rows]
                # Finite draws already retire all rows at their boundary.
                waiting_rows = 0 if flush_tail else len(open_rows)
                yield emit(ready_rows[: self.micro_batch_size])
                del ready_rows[: self.micro_batch_size]

        if flush_tail:
            ready_rows.extend(open_rows)
            open_rows.clear()
            while ready_rows:
                yield emit(ready_rows[: self.micro_batch_size])
                del ready_rows[: self.micro_batch_size]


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
