#!/bin/bash
# Multi-node AstroPT3 training on NCSA DeltaAI (4x GH200 120GB, 288 ARM cores).
#
# Usage, from the REPO ROOT (config paths are cwd-relative):
#   sbatch --nodes=2  astro/scripts/launch_deltaai.sbatch astro/configs/nanotron/astropt3-15m.yaml
#   sbatch --nodes=8  astro/scripts/launch_deltaai.sbatch astro/configs/nanotron/astropt3-85m.yaml
#   sbatch --nodes=16 astro/scripts/launch_deltaai.sbatch astro/configs/nanotron/astropt3-1b.yaml
#   sbatch --nodes=32 astro/scripts/launch_deltaai.sbatch astro/configs/nanotron/astropt3-7b.yaml
#
# Node counts on 4-GPU DeltaAI nodes (dp * tp == nodes * 4):
#   15M: 2   |   85M/190M/450M: 8   |   1B/2.7B: 16   |   7B: 32   |   12B: 64
#
# Overrides via --export=ALL,...:
#   DRY_RUN_STEPS=100     cap steps and redirect checkpoints to *-dryrun
#   CHECKPOINTS_ROOT=...  store checkpoints under <root>/<run> instead of YAML path
#   AUTO_RESUME=0         disable auto-resume from <checkpoints_path>/latest.txt
#   ASTROPT3_ENV=...      venv overlay (default: <repo>/.venv-train)
#
#SBATCH --job-name=astropt3
#SBATCH --account=bjsi-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

CONFIG=${1:?usage: sbatch --nodes=N launch_deltaai.sbatch <astro/configs/nanotron/*.yaml>}
REPO_ROOT=${SLURM_SUBMIT_DIR:-$PWD}
ASTROPT3_ENV=${ASTROPT3_ENV:-$REPO_ROOT/.venv-train}
GPUS_PER_NODE=${SLURM_GPUS_PER_NODE:-4}
DELTAAI_PYTORCH_MODULE=${DELTAAI_PYTORCH_MODULE:-python/miniforge3_pytorch/2.12.0}
AUTO_RESUME=${AUTO_RESUME:-1}

# Preserve default Cray PE + nccl-ofi-plugin (never run `module purge`).
if [[ -f /opt/cray/pe/lmod/lmod/init/bash && -z "${ASTROPT3_SKIP_MODULES:-}" ]]; then
    source /opt/cray/pe/lmod/lmod/init/bash
    module use /sw/user/modules/python
    module load "$DELTAAI_PYTORCH_MODULE"
fi
source "$ASTROPT3_ENV/bin/activate"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

export CUDA_DEVICE_MAX_CONNECTIONS=1
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
export WANDB_MODE=${WANDB_MODE:-online}
export ASTROPT3_TELEMETRY_DIR=${ASTROPT3_TELEMETRY_DIR:-../astroPTv3_telemetry/${SLURM_JOB_ID:-$$}}
if [[ -z "${GLOO_SOCKET_IFNAME:-}" ]] && command -v ip >/dev/null 2>&1 && ip -o link show hsn0 >/dev/null 2>&1; then
    export GLOO_SOCKET_IFNAME=hsn0
fi
# Node-local Triton/Inductor caches prevent multi-node NFS ESTALE races.
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${TMPDIR:-/tmp}/triton_cache_${SLURM_JOB_ID:-$$}}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${TMPDIR:-/tmp}/inductor_cache_${SLURM_JOB_ID:-$$}}

# Materialize an effective YAML on shared storage if dry-running, redirecting
# checkpoints, or auto-resuming from an existing latest.txt after requeue.
NEEDS_OVERRIDE=$(python - "$CONFIG" "${DRY_RUN_STEPS:-}" "${CHECKPOINTS_ROOT:-}" "$AUTO_RESUME" <<'EOF'
import os, sys
from pathlib import Path
import yaml

cfg_path, dry_steps, ckpt_root, auto_resume = sys.argv[1:5]
cfg = yaml.safe_load(open(cfg_path))
ckpt_dir = Path(ckpt_root) / cfg["general"]["run"] if ckpt_root else Path(cfg["checkpoints"]["checkpoints_path"])
will_resume = (not dry_steps) and auto_resume == "1" and (ckpt_dir / "latest.txt").is_file()
print("1" if (dry_steps or ckpt_root or will_resume) else "0")
EOF
)

if [[ "$NEEDS_OVERRIDE" == "1" ]]; then
    mkdir -p "$ASTROPT3_TELEMETRY_DIR"
    EFFECTIVE_CONFIG="$ASTROPT3_TELEMETRY_DIR/effective-config.yaml"
    python - "$CONFIG" "$EFFECTIVE_CONFIG" "${DRY_RUN_STEPS:-}" "${CHECKPOINTS_ROOT:-}" "$AUTO_RESUME" <<'EOF'
import sys
from pathlib import Path
import yaml

cfg_path, out_path, dry_steps, ckpt_root, auto_resume = sys.argv[1:6]
cfg = yaml.safe_load(open(cfg_path))
if ckpt_root:
    cfg["checkpoints"]["checkpoints_path"] = str(Path(ckpt_root) / cfg["general"]["run"])
if dry_steps:
    cfg["tokens"]["train_steps"] = int(dry_steps)
    cfg["checkpoints"]["checkpoints_path"] += "-dryrun"
    cfg["checkpoints"]["resume_checkpoint_path"] = None
    cfg["general"]["run"] += "-dryrun"
elif auto_resume == "1":
    ckpt_dir = Path(cfg["checkpoints"]["checkpoints_path"])
    if (ckpt_dir / "latest.txt").is_file():
        cfg["checkpoints"]["resume_checkpoint_path"] = str(ckpt_dir)
yaml.safe_dump(cfg, open(out_path, "w"), sort_keys=False)
EOF
    CONFIG=$EFFECTIVE_CONFIG
fi

echo "config=$CONFIG nodes=$SLURM_NNODES gpus/node=$GPUS_PER_NODE rdzv=$MASTER_ADDR:$MASTER_PORT gloo=${GLOO_SOCKET_IFNAME:-auto}"

# python -m preserves --system-site-packages venv overlays where bare torchrun would not.
srun --kill-on-bad-exit=1 python -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" \
    --nproc-per-node="$GPUS_PER_NODE" \
    --rdzv-backend=c10d \
    --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
    --rdzv-id="$SLURM_JOB_ID" \
    --max-restarts=0 \
    nanotron/run_train.py --config-file "$CONFIG"
