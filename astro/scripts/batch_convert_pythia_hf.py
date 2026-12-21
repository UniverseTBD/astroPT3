#!/usr/bin/env python3
"""Batch-convert Pythia-schedule Nanotron checkpoints in a run directory to HF format.

Reuses a single ``ParallelContext``, Nanotron model, and HF model across all steps,
handles both single-file (``model.safetensors``) and sharded
(``model-*.safetensors`` + ``model.safetensors.index.json``) HF outputs, writes each
step atomically via temp-dir rename, and skips already-converted steps.

Usage (under ``torchrun --nproc_per_node=1`` on an idle GPU)::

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

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "nanotron/tools/astropt3"


def read_latest_step(ckpt_root: Path) -> int | None:
    """Return the latest committed step from ``latest.txt``, or None if absent/unreadable."""
    latest_file = ckpt_root / "latest.txt"
    if not latest_file.is_file():
        return None
    try:
        step = int(latest_file.read_text().strip())
    except (OSError, ValueError):
        return None
    return step if step > 0 else None


def discover_steps(
    ckpt_root: Path,
    *,
    respect_latest: bool = True,
    keep_full: int = 0,
) -> list[int]:
    """Return sorted completed Nanotron checkpoint steps in ``ckpt_root``.

    When ``respect_latest`` is True and ``latest.txt`` exists, ignores steps ``> latest``
    (in-progress saves). When ``keep_full > 0``, excludes the newest ``keep_full``
    completed steps (and ``latest`` itself).
    """
    if keep_full < 0:
        raise ValueError("keep_full must be >= 0")
    if not ckpt_root.is_dir():
        return []

    latest_step = read_latest_step(ckpt_root) if respect_latest else None
    steps: list[int] = []
    for entry in ckpt_root.iterdir():
        if not entry.is_dir() or not entry.name.isdigit():
            continue
        step = int(entry.name)
        if entry.name != str(step):
            continue
        if latest_step is not None and step > latest_step:
            continue
        if (entry / "model").is_dir() and (entry / "model_config.json").is_file():
            steps.append(step)
    steps.sort()

    if keep_full > 0:
        if len(steps) <= keep_full:
            return []
        protected = set(steps[-keep_full:])
        if latest_step is not None:
            protected.add(latest_step)
        steps = [s for s in steps if s not in protected]
    return steps


def is_converted_hf_dir(step_dir: Path) -> bool:
    """Return True if ``step_dir`` contains a complete single-file or sharded HF checkpoint."""
    if not (step_dir / "config.json").is_file():
        return False
    if (step_dir / "model.safetensors").is_file():
        return True
    index_path = step_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return False
    try:
        index = json.loads(index_path.read_text())
    except (OSError, ValueError):
        return False
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return False
    shards = {str(v) for v in weight_map.values()}
    return all((step_dir / shard).is_file() for shard in shards)


def select_pending_steps(steps: list[int], out_dir: Path, *, limit: int | None = None) -> list[int]:
    """Return unconverted steps in ascending order, optionally capped at ``limit``."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1")
    pending = [step for step in steps if not is_converted_hf_dir(out_dir / f"step{step}")]
    return pending[:limit] if limit is not None else pending


def write_steps_manifest(out_dir: Path, source_ckpt_root: Path) -> Path:
    """Atomically write ``steps_manifest.json`` listing all complete converted steps in ``out_dir``."""
    present: list[int] = []
    if out_dir.is_dir():
        for entry in out_dir.iterdir():
            if entry.is_dir() and entry.name.startswith("step") and entry.name[4:].isdigit():
                if is_converted_hf_dir(entry):
                    present.append(int(entry.name[4:]))
    present.sort()
    manifest = {
        "source_ckpt_root": str(source_ckpt_root),
        "num_steps": len(present),
        "steps": present,
        "subdirs": [f"step{s}" for s in present],
    }
    manifest_path = out_dir / "steps_manifest.json"
    tmp_path = out_dir / f".steps_manifest.json.tmp.{os.getpid()}"
    tmp_path.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp_path.replace(manifest_path)
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-root", type=Path, required=True, help="Nanotron checkpoints root directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for converted HF step dirs")
    parser.add_argument("--expected-final-step", type=int, default=None, help="Fail if this step is missing")
    parser.add_argument(
        "--keep-full",
        type=int,
        default=0,
        help="Skip the newest N completed steps (e.g. 2 for mid-run periodic archival; default 0 converts all)",
    )
    parser.add_argument(
        "--ignore-latest",
        action="store_true",
        help="Do not cap discovered steps at latest.txt",
    )
    parser.add_argument(
        "--max-shard-size",
        default="5GB",
        help="Passed to save_pretrained(max_shard_size=...) (default: 5GB)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max pending checkpoints to convert in this invocation (>=1; useful for chunking on tight scratch)",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")

    steps = discover_steps(args.ckpt_root, respect_latest=not args.ignore_latest, keep_full=args.keep_full)
    if not steps:
        raise SystemExit(f"No eligible Nanotron checkpoints found under {args.ckpt_root}")
    if args.expected_final_step is not None and args.expected_final_step not in steps:
        raise SystemExit(
            f"Expected final step {args.expected_final_step} missing (max found: {steps[-1]})"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_pending = select_pending_steps(steps, args.out_dir)
    pending = select_pending_steps(steps, args.out_dir, limit=args.limit)
    skipped = len(steps) - len(all_pending)
    print(
        f"Discovered {len(steps)} checkpoints ({steps[0]} .. {steps[-1]}) in {args.ckpt_root} "
        f"(converting={len(pending)}/{len(all_pending)} pending, skipped={skipped})",
        flush=True,
    )

    if not pending:
        write_steps_manifest(args.out_dir, args.ckpt_root)
        print(f"DONE: converted=0 skipped={skipped} total={len(steps)} -> {args.out_dir}", flush=True)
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

    first_ckpt = args.ckpt_root / str(pending[0])
    with open(first_ckpt / "model_config.json") as f:
        model_config = NanotronAstroPT3Config(**json.load(f))

    parallel_config = make_parallel_config(dp=1, pp=1, tp=1)
    parallel_context = ParallelContext(
        data_parallel_size=1,
        pipeline_parallel_size=1,
        tensor_parallel_size=1,
    )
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
        converted = 0
        for idx, step in enumerate(pending, 1):
            step_dir = args.out_dir / f"step{step}"
            t0 = time.perf_counter()
            ckpt_path = args.ckpt_root / str(step)
            load_weights(model=nanotron_model, parallel_context=parallel_context, root_folder=ckpt_path)
            convert_nt_to_hf(nanotron_model, hf_model, model_config)

            tmp_dir = args.out_dir / f".tmp_step{step}.{os.getpid()}"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            hf_model.save_pretrained(tmp_dir, max_shard_size=args.max_shard_size)
            if step_dir.exists():
                shutil.rmtree(step_dir)
            os.rename(tmp_dir, step_dir)
            converted += 1
            dt = time.perf_counter() - t0
            if converted <= 5 or converted % 10 == 0 or idx == len(pending):
                print(
                    f"[{idx:3d}/{len(pending)}] step{step} converted in {dt:.2f}s "
                    f"(elapsed {time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

        write_steps_manifest(args.out_dir, args.ckpt_root)
        print(
            f"DONE: converted={converted} skipped={skipped} total={len(steps)} "
            f"elapsed={time.perf_counter() - t_start:.1f}s -> {args.out_dir}",
            flush=True,
        )
    finally:
        parallel_context.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
