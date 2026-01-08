#!/usr/bin/env bash
# Script to submit multiple jobs with custom configurations
# Each experiment is defined as a function - all config_* functions are auto-discovered
# Usage: ./gpu_scaling_exp.sh [additional_args...]
# Example: ./gpu_scaling_exp.sh
# Example: ./gpu_scaling_exp.sh --config-path custom.yaml

set -euo pipefail

# All arguments are passed to BASE_SCRIPT
SCRIPT_ARGS=("$@")

# =============================================================================
# DEFAULTS (can be overridden per-experiment)
# =============================================================================
# Detect cluster and set defaults accordingly

HOSTNAME=$(hostname)
if [[ "$HOSTNAME" == hpcl* ]]; then
    # Biochemistry cluster
    DEFAULT_GPU_TYPE="h100"
    DEFAULT_PARTITION="p.hpcl94g"
elif [[ "$HOSTNAME" == *dais* ]] || [[ "$HOSTNAME" == dnode* ]]; then
    # DAIS cluster
    DEFAULT_GPU_TYPE="h200"
    DEFAULT_PARTITION=""
elif [[ "$HOSTNAME" == *raven* ]] || [[ "$HOSTNAME" == r* ]]; then
    # Raven cluster
    DEFAULT_GPU_TYPE="a100"
    DEFAULT_PARTITION=""
else
    # Unknown cluster - use safe defaults
    DEFAULT_GPU_TYPE=""
    DEFAULT_PARTITION=""
fi

DEFAULT_N_NODES=1
DEFAULT_CPUS_PER_GPU=12
DEFAULT_MEM_PER_GPU="200G"
DEFAULT_TIME="1-00:00:00"

# Base script template
BASE_SCRIPT="scripts/training_functions.sh"
PROJECT_DIR="$(pwd)"

# =============================================================================
# EXPERIMENT CONFIGURATIONS
# Define each experiment as a function. All config_* functions are auto-discovered.
# Each function sets:
#     - NAME (required) - experiment name for job naming
#     - NUM_GPUS (required) - total GPUs requested from Slurm (also sets ntasks-per-node)
#     - HYDRA_OVERRIDES (array, optional)
#     - PARTITION, N_NODES, GPU_TYPE, CPUS_PER_GPU, MEM_PER_GPU, TIME (optional, uses defaults)
#
# SLURM-managed DDP: ntasks-per-node=NUM_GPUS, devices=1 per task
# world_size = NUM_GPUS (SLURM coordinates processes via srun)
# =============================================================================

# Shared data config to ensure identical datasets across GPU scaling tests
# Using a fixed number of files with deterministic seed for reproducibility
DATA_LIMIT_FILES=3

# -----------------------------------------------------------------------------
# 1 GPU: 1 task, 1 device
# world_size=1, effective_batch=1024 (128*8*1)
# -----------------------------------------------------------------------------
config_1g() {
    NAME="1g"
    NUM_GPUS=1
    TIME="0-01:00:00"
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "data.limit_loaded_files=${DATA_LIMIT_FILES}"
        "model=test"
        "loaders.train.batch_size=128"
        "training.accumulate_grad_batches=8"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=2"
        "compute.devices=${NUM_GPUS}"
        "debug.enable=true"
        "+debug.limit_val_batches=0"
        "logs.wandb.name=gpu_scaling_1g"
        "logs.comet.name=gpu_scaling_1g"
        "training.warmup_iters=500"
        "training.seed.random_seed=3407"
    )
}

# -----------------------------------------------------------------------------
# 2 GPU: 2 tasks (srun), devices=2 - SLURM-managed DDP
# world_size=2, effective_batch=1024 (128*4*2)
# Lightning SLURMEnvironment requires devices == ntasks-per-node
# -----------------------------------------------------------------------------
config_2g() {
    NAME="2g"
    NUM_GPUS=2
    TIME="0-01:00:00"
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "data.limit_loaded_files=${DATA_LIMIT_FILES}"
        "model=test"
        "loaders.train.batch_size=128"
        "training.accumulate_grad_batches=4"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=2"
        "compute.devices=${NUM_GPUS}"
        "debug.enable=true"
        "+debug.limit_val_batches=0"
        "logs.wandb.name=gpu_scaling_2g"
        "logs.comet.name=gpu_scaling_2g"
        "training.warmup_iters=500"
        "training.seed.random_seed=3407"
    )
}

# =============================================================================
# Auto-discover all config_* functions
# =============================================================================
EXPERIMENT_LIST=($(declare -F | awk '/config_/ {print $3}'))

# =============================================================================
# JOB SUBMISSION LOOP (no changes needed below)
# =============================================================================

for config_func in "${EXPERIMENT_LIST[@]}"; do
    # Reset to defaults before loading config
    NAME=""
    NUM_GPUS=""
    HYDRA_OVERRIDES=()
    PARTITION="${DEFAULT_PARTITION}"
    N_NODES="${DEFAULT_N_NODES}"
    GPU_TYPE="${DEFAULT_GPU_TYPE}"
    CPUS_PER_GPU="${DEFAULT_CPUS_PER_GPU}"
    MEM_PER_GPU="${DEFAULT_MEM_PER_GPU}"
    TIME="${DEFAULT_TIME}"

    # Load experiment config
    "${config_func}"

    # Validate required fields
    if [[ -z "${NAME}" ]]; then
        echo "Error: NAME not set in ${config_func}"
        exit 1
    fi
    if [[ -z "${NUM_GPUS}" ]]; then
        echo "Error: NUM_GPUS not set in ${config_func}"
        exit 1
    fi

    echo "Submitting job: ${NAME}"
    echo "  GPUs: ${NUM_GPUS}, Tasks: ${NUM_GPUS} (SLURM-managed DDP via srun)"
    echo "  Hydra: ${HYDRA_OVERRIDES[*]:-none}"

    # Build sbatch args - add --exclusive BEFORE --gres for >4 GPUs
    SBATCH_ARGS=(
        --job-name="anovo_${NAME}"
        --nodes="${N_NODES}"
        --chdir="${PROJECT_DIR}"
        --export="ALL,ALPHANOVO_PROJECT_DIR=${PROJECT_DIR}"
        --output="${PROJECT_DIR}/logs/slurm_logs/%j_%x.out"
        --error="${PROJECT_DIR}/logs/slurm_logs/%j_%x.err"
    )
    # Add partition if specified
    if [[ -n "${PARTITION}" ]]; then
        SBATCH_ARGS+=(--partition="${PARTITION}")
    fi
    if [[ "${NUM_GPUS}" -gt 4 ]]; then
        SBATCH_ARGS+=(--exclusive)
    fi
    SBATCH_ARGS+=(
        --gres="gpu:${GPU_TYPE}:${NUM_GPUS}"
        --ntasks-per-node="${NUM_GPUS}"
        --cpus-per-gpu="${CPUS_PER_GPU}"
        --mem-per-gpu="${MEM_PER_GPU}"
        --time="${TIME}"
        --parsable
    )

    # Submit job
    JOB_ID=$(sbatch "${SBATCH_ARGS[@]}" "${BASE_SCRIPT}" "${HYDRA_OVERRIDES[@]}" "${SCRIPT_ARGS[@]}")

    echo "  Submitted as job ID: ${JOB_ID}"
    echo ""
done

echo "All jobs submitted!"
