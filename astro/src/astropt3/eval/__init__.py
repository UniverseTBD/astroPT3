"""Model-side evaluation functions over provided records/objects/batches.

Source-backed collection (val-loss batch streams, probe/scalar collectors,
sample sweeps and their CLIs) is deferred by ADR 0015 until an LSDB-backed
evaluation seam reconnects here.
"""


def move_batch(batch: dict, device) -> dict:
    """Move a packed HF batch to ``device`` without changing tensor dtypes."""
    return {
        k: {kk: vv.to(device) for kk, vv in v.items()} if isinstance(v, dict) else v.to(device)
        for k, v in batch.items()
    }
