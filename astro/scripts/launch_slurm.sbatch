#!/bin/bash
# Multi-node N-modal training from an AstroPT3 YAML recipe.
#
# Usage, from the REPO ROOT (paths in the configs are cwd-relative):
#
#   sbatch --nodes=4  astro/scripts/launch_slurm.sbatch astro/configs/nanotron/astropt3-85m.yaml
#   sbatch --nodes=4  astro/scripts/launch_slurm.sbatch astro/configs/nanotron/astropt3-190m.yaml
#   sbatch --nodes=8  astro/scripts/launch_slurm.sbatch astro/configs/nanotron/astropt3-1b.yaml
#
# Node counts per size (recipe table in EXPERIMENTS.md Part I / docs/training.md, 8 GPUs/node):
#   15M: 1   |   85M/190M/450M: 4   |   1B/2.7B: 8   |   7B: 16   |   12B: 32
# The config's parallelism must satisfy dp*tp == nodes*gpus_per_node; to run on fewer
# GPUs scale `parallelism.dp` down and `batch_accumulation_per_replica` up.
#
# Optional overrides via `--export=ALL,...`:
#   DRY_RUN_STEPS=100     cap steps and redirect checkpoints to *-dryrun
#   CHECKPOINTS_ROOT=...  store checkpoints under <root>/<run> instead of YAML path
#   AUTO_RESUME=0         disable auto-resume from <checkpoints_path>/latest.txt
#
# PLAYBOOK RULE — dry-run before committing node-hours: submit the same
# config with `--export=ALL,DRY_RUN_STEPS=100` first and check
# tokens_per_sec_per_gpu, model_tflops_per_gpu (target ~30-45% MFU) and the
# peak-memory lines; profile via the yaml's `profiler` section if needed.
#
# Environment: $ASTROPT3_ENV must point at the GPU venv (flash-attn +
# editable nanotron/ + editable astro/ + torchdata; recipe in
# docs/training.md §1). Defaults to ../astroPTv3_gpuenv beside the repo.
#
#SBATCH --job-name=astropt3
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

CONFIG=${1:?usage: sbatch launch_slurm.sbatch <astro/configs/nanotron/*.yaml>}
ASTROPT3_ENV=${ASTROPT3_ENV:-${SLURM_SUBMIT_DIR:-$PWD}/../astroPTv3_gpuenv}
GPUS_PER_NODE=${SLURM_GPUS_PER_NODE:-8}
AUTO_RESUME=${AUTO_RESUME:-1}

source "$ASTROPT3_ENV/bin/activate"

# rendezvous on the first allocated node; port derived from the job id so
# concurrent jobs on a shared node never collide
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

export CUDA_DEVICE_MAX_CONNECTIONS=1   # required by nanotron's comm overlap
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE  # catalog streams require Hub access
export WANDB_MODE=${WANDB_MODE:-online}
export ASTROPT3_TELEMETRY_DIR=${ASTROPT3_TELEMETRY_DIR:-../astroPTv3_telemetry/${SLURM_JOB_ID:-$$}}
# Node-local Triton/Inductor caches prevent multi-node NFS ESTALE races.
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${TMPDIR:-/tmp}/triton_cache_${SLURM_JOB_ID:-$$}}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${TMPDIR:-/tmp}/inductor_cache_${SLURM_JOB_ID:-$$}}

# Materialize an effective YAML on shared storage when dry-running, redirecting
# checkpoints, or auto-resuming from <checkpoints_path>/latest.txt.
if [[ -n "${DRY_RUN_STEPS:-}" || -n "${CHECKPOINTS_ROOT:-}" || "$AUTO_RESUME" == "1" ]]; then
    EFFECTIVE_CONFIG="$ASTROPT3_TELEMETRY_DIR/effective-config.yaml"
    set +e
    python - "$CONFIG" "$EFFECTIVE_CONFIG" "${DRY_RUN_STEPS:-}" "${CHECKPOINTS_ROOT:-}" "$AUTO_RESUME" <<'EOF'
import shutil
import sys
from pathlib import Path
import yaml

cfg_path, out_path, dry_steps, ckpt_root, auto_resume = sys.argv[1:6]
cfg = yaml.safe_load(open(cfg_path))
changed = False

if ckpt_root:
    cfg["checkpoints"]["checkpoints_path"] = str(Path(ckpt_root) / cfg["general"]["run"])
    changed = True

if dry_steps:
    cfg["tokens"]["train_steps"] = int(dry_steps)
    cfg["checkpoints"]["checkpoints_path"] += "-dryrun"
    cfg["checkpoints"]["resume_checkpoint_path"] = None
    cfg["general"]["run"] += "-dryrun"
    changed = True
    print(f"DRY RUN: {dry_steps} steps, checkpoints redirected to *-dryrun")
elif auto_resume == "1":
    ckpt_dir = Path(cfg["checkpoints"]["checkpoints_path"])
    latest_file = ckpt_dir / "latest.txt"
    if latest_file.is_file():
        latest_text = latest_file.read_text().strip()
        if latest_text:
            latest_step = int(latest_text)
            train_steps = int(cfg["tokens"]["train_steps"])
            if latest_step >= train_steps:
                print(f"ALREADY COMPLETE: latest step {latest_step} >= train_steps {train_steps}")
                sys.exit(42)
            # Clean up partial checkpoint dirs (> latest.txt) left by a mid-save kill.
            for entry in ckpt_dir.iterdir():
                if entry.is_dir() and entry.name.isdigit() and int(entry.name) > latest_step:
                    print(f"CLEANUP: removing partial checkpoint dir {entry} (> latest.txt={latest_step})")
                    shutil.rmtree(entry)
            cfg["checkpoints"]["resume_checkpoint_path"] = str(ckpt_dir)
            changed = True
            print(f"AUTO-RESUME: resuming from {ckpt_dir} (latest step {latest_step})")

if changed:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, out.open("w"), sort_keys=False)
    sys.exit(43)
EOF
    PY_RC=$?
    set -e
    if [[ "$PY_RC" -eq 42 ]]; then
        exit 0
    elif [[ "$PY_RC" -eq 43 ]]; then
        CONFIG=$EFFECTIVE_CONFIG
    elif [[ "$PY_RC" -ne 0 ]]; then
        exit "$PY_RC"
    fi
fi

echo "config=$CONFIG nodes=$SLURM_NNODES gpus/node=$GPUS_PER_NODE rdzv=$MASTER_ADDR:$MASTER_PORT"

# python -m preserves --system-site-packages venv overlays where bare torchrun would not.
srun --kill-on-bad-exit=1 python -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" \
    --nproc-per-node="$GPUS_PER_NODE" \
    --rdzv-backend=c10d \
    --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
    --rdzv-id="$SLURM_JOB_ID" \
    --max-restarts=0 \
    nanotron/run_train.py --config-file "$CONFIG"
