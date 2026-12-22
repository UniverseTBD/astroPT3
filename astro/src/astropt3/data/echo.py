"""Shuffled batch exposures from one already-loaded LSDB draw (no I/O)."""

from __future__ import annotations

import random

import torch

from ..tokenization import BOS_ID, PAD_ID
from .packing import span_order

ECHO_METADATA = "_astropt3_echo"


def validate_echo_factor(factor):
    if type(factor) is not int or factor < 1:
        raise ValueError("echo-factor must be a positive integer")


def reshuffle_spans(batch, token_ids, *, identity, seed):
    """Move whole spans, never objects or within-modality patches/targets."""
    original = batch["input_ids"]
    if original.device.type != "cpu":
        raise ValueError("Echoing requires CPU batches before device transfer")
    seq_len = original.shape[1]
    total = original.numel()
    ids = torch.empty_like(original, pin_memory=original.is_pinned())
    ids.copy_(original)
    by_begin = {begin: (placeholder, end) for begin, placeholder, end in token_ids.values()}
    if len(by_begin) != len(set(token_ids.values())):
        raise ValueError("Conflicting delimiter block for begin token")
    active_names = [
        name for name in token_ids
        if (vals := batch.get(f"{name}_values")) is None or vals.shape[0] > 0
    ]
    owner = torch.full((total,), -1, dtype=torch.int16)
    for idx, name in enumerate(active_names):
        positions = batch[f"{name}_indices"]
        if positions.numel():
            if int(positions.min()) < 0 or int(positions.max()) >= total:
                raise ValueError("Echo batch requires one contiguous span per modality per object")
            if seq_len > 0 and bool((positions % seq_len == 0).any()):
                raise ValueError(
                    f"modality {name!r} token at sequence position 0 has no preceding token"
                )
            if (owner[positions] != -1).any():
                raise ValueError("Echo batch requires one contiguous span per modality per object")
            owner[positions] = idx
            if int((owner == idx).sum()) != positions.numel():
                raise ValueError("Echo batch requires one contiguous span per modality per object")
    owner_rows = owner.view(original.shape).tolist()
    echoed = {**batch, "input_ids": ids}
    new_indices: dict[str, list[int]] = {name: [] for name in token_ids}
    for row_index, (row, owner_row) in enumerate(zip(original.tolist(), owner_rows, strict=True)):
        row_offset = row_index * seq_len
        cursor = 0
        while cursor < len(row) and row[cursor] != PAD_ID:
            if row[cursor] != BOS_ID:
                raise ValueError("Echo batch must contain whole packed objects")
            start = cursor = cursor + 1
            spans = {}
            while cursor < len(row) and row[cursor] not in (BOS_ID, PAD_ID):
                if row[cursor] not in by_begin:
                    raise ValueError("Invalid modality delimiter in echo batch")
                placeholder, end_id = by_begin[row[cursor]]
                end = row.index(end_id, cursor + 1)
                idx = owner_row[cursor + 1] if end > cursor + 1 else -1
                if idx < 0 or any(
                    tok != placeholder or own != idx
                    for tok, own in zip(row[cursor + 1 : end], owner_row[cursor + 1 : end], strict=True)
                ):
                    raise ValueError("Echo batch requires one contiguous span per modality per object")
                name = active_names[idx]
                if token_ids[name][0] != row[cursor] or name in spans:
                    raise ValueError("Echo batch requires one contiguous span per modality per object")
                spans[name] = row[cursor : end + 1]
                cursor = end + 1
            original_order = list(spans)
            order = (
                span_order(sorted(spans), f"{identity}:{row_index}:{start}", seed)
                if len(spans) > 1
                else original_order
            )
            if order != original_order:
                ids[row_index, start:cursor] = torch.tensor(
                    [token for name in order for token in spans[name]], dtype=ids.dtype
                )
            write = start
            for name in order:
                span_len = len(spans[name])
                new_indices[name].extend(range(row_offset + write + 1, row_offset + write + span_len - 1))
                write += span_len
    for name in token_ids:
        src = batch[f"{name}_indices"]
        positions = new_indices[name]
        if len(positions) != src.numel():
            raise ValueError("Echo batch requires one contiguous span per modality per object")
        out = torch.empty((len(positions),), dtype=torch.long, pin_memory=src.is_pinned())
        if positions:
            out.copy_(torch.tensor(positions, dtype=torch.long))
        echoed[f"{name}_indices"] = out
    return echoed


def echo_draw(batches, config, *, echo_factor, seed):
    """Shuffle exactly N exposures per batch, retaining only this draw's payloads.

    Metadata is worker-to-main only: TelemetryLoader removes it before training.
    Freshness/index follow actual presentation order, not the shuffled tickets.
    """
    validate_echo_factor(echo_factor)
    registry = config.modality_registry()
    token_ids = {name: registry.get_config(name).token_ids for name in registry.names()}
    in_worker = echo_factor > 1 and torch.utils.data.get_worker_info() is not None
    order = list(range(len(batches))) * echo_factor
    if echo_factor > 1:
        random.Random(seed).shuffle(order)
    uses = [0] * len(batches)
    for batch_index in order:
        index = uses[batch_index]
        uses[batch_index] += 1
        batch = batches[batch_index]
        if index:
            delivered = reshuffle_spans(batch, token_ids, identity=f"{batch_index}:{index}", seed=seed)
        else:
            if in_worker:
                # Move storages to shared memory before Queue._feed swaps data_ptr_ and
                # frees heap buffers while a prefetched replay reads batch masks/ids.
                for value in batch.values():
                    if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                        value.share_memory_()
            delivered = dict(batch)
        delivered[ECHO_METADATA] = (index, echo_factor)
        yield delivered
