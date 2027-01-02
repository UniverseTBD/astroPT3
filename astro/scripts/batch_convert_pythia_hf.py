#!/usr/bin/env python3
"""Batch-convert Pythia-schedule Nanotron checkpoints in a run directory to HF format.

Reuses a single ``ParallelContext``, Nanotron model, and HF model across all steps,
handles single-file and sharded safetensors outputs, writes each step atomically via
temp-dir rename, and skips already-converted steps.

Usage::

    torchrun --nproc_per_node=1 astro/scripts/batch_convert_pythia_hf.py \
        --ckpt-root /path/to/nanotron_ckpts \
        --out-dir /path/to/hf_ckpts
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SCRIPTS_DIR.parents[1] / "nanotron/tools/astropt3"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from prune_checkpoints import completed_steps, read_latest_step  # noqa: E402


def discover_steps(ckpt_root: Path, *, keep_full: int = 0) -> list[int]:
    """Return sorted completed Nanotron checkpoint steps in ``ckpt_root``.

    Ignores steps ``> latest.txt`` when ``latest.txt`` is present. When ``keep_full > 0``,
    excludes the newest ``keep_full`` completed steps (and ``latest`` itself).
    """
    if keep_full < 0:
        raise ValueError("keep_full must be >= 0")
    latest = read_latest_step(ckpt_root)
    steps = completed_steps(ckpt_root, latest if latest is not None else sys.maxsize)
    if keep_full > 0:
        if len(steps) <= keep_full:
            return []
        protected = set(steps[-keep_full:])
        if latest is not None:
            protected.add(latest)
        steps = [s for s in steps if s not in protected]
    return steps


def hf_checkpoint_files(step_dir: Path) -> list[Path] | None:
    """Return ordered HF checkpoint files for ``step_dir``, or None if incomplete."""
    config_path = step_dir / "config.json"
    if not config_path.is_file():
        return None
    single = step_dir / "model.safetensors"
    if single.is_file():
        return [config_path, single]
    index_path = step_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return None
    try:
        weight_map = json.loads(index_path.read_text()).get("weight_map")
    except (OSError, ValueError):
        return None
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    shard_paths = [step_dir / shard for shard in sorted({str(v) for v in weight_map.values()})]
    if not all(p.is_file() for p in shard_paths):
        return None
    return [config_path, index_path, *shard_paths]


def select_pending_steps(steps: list[int], out_dir: Path, *, limit: int | None = None) -> list[int]:
    """Return unconverted steps in ascending order, optionally capped at ``limit``."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1")
    pending = [
        step
        for step in steps
        if hf_checkpoint_files(out_dir / f"step{step}") is None
        and not (out_dir / f".uploaded_step{step}").is_file()
    ]
    return pending[:limit] if limit is not None else pending


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-root", type=Path, required=True, help="Nanotron checkpoints root directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for converted HF step dirs")
    parser.add_argument(
        "--keep-full",
        type=int,
        default=0,
        help="Skip newest N completed steps (e.g. 2 for mid-run offload; default 0 converts all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max pending checkpoints to convert in this invocation (>=1; useful on tight scratch)",
    )
    args = parser.parse_args(argv)
    if args.keep_full < 0:
        parser.error("--keep-full must be >= 0")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")

    steps = discover_steps(args.ckpt_root, keep_full=args.keep_full)
    if not steps:
        raise SystemExit(f"No eligible Nanotron checkpoints found under {args.ckpt_root}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_pending = select_pending_steps(steps, args.out_dir)
    pending = all_pending[: args.limit]
    skipped = len(steps) - len(all_pending)
    print(
        f"Discovered {len(steps)} checkpoints ({steps[0]} .. {steps[-1]}) in {args.ckpt_root} "
        f"(converting={len(pending)}/{len(all_pending)} pending, skipped={skipped})",
        flush=True,
    )
    if not pending:
        return 0

    import torch

    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    from convert_nanotron_to_hf import convert_nt_to_hf, get_hf_config  # noqa: E402
    from convert_weights import make_parallel_config  # noqa: E402
    from nanotron.config import AstroPT3Config as NanotronAstroPT3Config  # noqa: E402
    from nanotron.models import build_model, init_on_device_and_dtype  # noqa: E402
    from nanotron.models.astropt3 import AstroPT3ForTraining  # noqa: E402
    from nanotron.parallel import ParallelContext  # noqa: E402
    from nanotron.serialize import load_weights  # noqa: E402
    from nanotron.trainer import mark_tied_parameters  # noqa: E402

    from astropt3 import AstroPT3Model  # noqa: E402

    with open(args.ckpt_root / str(pending[0]) / "model_config.json") as f:
        model_config = NanotronAstroPT3Config(**json.load(f))

    parallel_config = make_parallel_config(dp=1, pp=1, tp=1)
    parallel_context = ParallelContext(data_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=1)
    try:
        device = torch.device("cuda")
        nanotron_model = build_model(
            model_builder=lambda: AstroPT3ForTraining(
                config=model_config,
                parallel_context=parallel_context,
                parallel_config=parallel_config,
                random_states=None,
            ),
            parallel_context=parallel_context,
            dtype=torch.bfloat16,
            device=device,
        )
        mark_tied_parameters(model=nanotron_model, parallel_context=parallel_context)
        with init_on_device_and_dtype(device, torch.bfloat16):
            hf_model = AstroPT3Model._from_config(get_hf_config(model_config))

        t_start = time.perf_counter()
        for idx, step in enumerate(pending, 1):
            step_dir = args.out_dir / f"step{step}"
            tmp_dir = args.out_dir / f".tmp_step{step}.{os.getpid()}"
            t0 = time.perf_counter()
            load_weights(model=nanotron_model, parallel_context=parallel_context, root_folder=args.ckpt_root / str(step))
            convert_nt_to_hf(nanotron_model, hf_model, model_config)
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            hf_model.save_pretrained(tmp_dir)
            if step_dir.exists():
                shutil.rmtree(step_dir)
            os.rename(tmp_dir, step_dir)
            if idx <= 5 or idx % 10 == 0 or idx == len(pending):
                print(
                    f"[{idx:3d}/{len(pending)}] step{step} converted in {time.perf_counter() - t0:.2f}s "
                    f"(elapsed {time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )
        print(
            f"DONE: converted={len(pending)} skipped={skipped} total={len(steps)} "
            f"elapsed={time.perf_counter() - t_start:.1f}s -> {args.out_dir}",
            flush=True,
        )
    finally:
        parallel_context.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
