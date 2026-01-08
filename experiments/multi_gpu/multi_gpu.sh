#!/usr/bin/env bash
# Multi-GPU training experiment
# Usage: ./multi_gpu.sh [additional hydra overrides...]

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${PROJECT_DIR}"

# Detect cluster
HOSTNAME=$(hostname)
case "$HOSTNAME" in
    hpcl*)    GPU_TYPE="h100"; PARTITION="p.hpcl94g" ;;
    *dais*|dnode*) GPU_TYPE="h200"; PARTITION="" ;;
    *raven*|r*) GPU_TYPE="a100"; PARTITION="" ;;
    *)        GPU_TYPE=""; PARTITION="" ;;
esac

# Configuration
NUM_GPUS=4
TIME="10-00:00:00"
NAME="4gpu_train"

# Build sbatch command
SBATCH_ARGS=(
    --job-name="anovo_${NAME}"
    --nodes=1
    --ntasks-per-node="${NUM_GPUS}"
    --cpus-per-gpu=12
    --mem-per-gpu=200G
    --time="${TIME}"
    --output="logs/slurm_logs/%j_%x.out"
    --error="logs/slurm_logs/%j_%x.err"
)
[[ -n "${GPU_TYPE}" ]] && SBATCH_ARGS+=(--gres="gpu:${GPU_TYPE}:${NUM_GPUS}")
[[ -n "${PARTITION}" ]] && SBATCH_ARGS+=(--partition="${PARTITION}")
[[ "${NUM_GPUS}" -gt 4 ]] && SBATCH_ARGS+=(--exclusive)

# Hydra overrides
HYDRA_ARGS=(
    "data=mpib_metaptcm_v07"
    "loaders.train.batch_size=120"
    "training.accumulate_grad_batches=4"
    "training.schedule_type=cosine"
    "training.validate_before_training=false"
    "training.max_epochs=10"
    "compute.devices=${NUM_GPUS}"
    "logs.wandb.name=${NAME}"
    "logs.comet.name=${NAME}"
)

mkdir -p logs/slurm_logs
echo "Submitting ${NAME}: ${NUM_GPUS} GPUs"
sbatch "${SBATCH_ARGS[@]}" scripts/train_slurm.sh "${HYDRA_ARGS[@]}" "$@"
