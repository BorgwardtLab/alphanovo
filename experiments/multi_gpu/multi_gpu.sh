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
BASE_SCRIPT="scripts/training_run_dais.sh"
PROJECT_DIR="$(pwd)"

# =============================================================================
# EXPERIMENT CONFIGURATIONS
# Define each experiment as a function. All config_* functions are auto-discovered.
# Each function sets:
#     - NAME (required) - experiment name for job naming
#     - NUM_GPUS (required) - total GPUs requested from Slurm
#     - NUM_TASKS (optional) - Slurm tasks, defaults to NUM_GPUS
#     - DEVICES_PER_TASK (optional) - Lightning devices per task, defaults to 1
#     - HYDRA_OVERRIDES (array, optional)
#     - PARTITION, N_NODES, GPU_TYPE, CPUS_PER_GPU, MEM_PER_GPU, TIME (optional, uses defaults)
#
# world_size = NUM_TASKS * DEVICES_PER_TASK
# =============================================================================

# -----------------------------------------------------------------------------
# 4 GPU: 4 tasks, 1 device each (RECOMMENDED for srun)
# world_size=2, effective_batch=1024 (128*4*2)
# -----------------------------------------------------------------------------
config_4g_4t1d() {
    NAME="4g_4task"
    NUM_GPUS=4
    NUM_TASKS=4
    DEVICES_PER_TASK=1
    TIME="10-00:00:00"
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "loaders.train.batch_size=80"
        "training.accumulate_grad_batches=6"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
        "compute.devices=${DEVICES_PER_TASK}"
        "logs.wandb.name=gpu_4g_4t1d"
        "logs.comet.name=gpu_4g_4t1d"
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
    NUM_TASKS=""
    DEVICES_PER_TASK=""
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

    # Default NUM_TASKS to NUM_GPUS if not set
    NUM_TASKS="${NUM_TASKS:-${NUM_GPUS}}"
    DEVICES_PER_TASK="${DEVICES_PER_TASK:-1}"

    # Calculate expected world_size for logging
    EXPECTED_WORLD_SIZE=$((NUM_TASKS * DEVICES_PER_TASK))

    echo "Submitting job: ${NAME}"
    echo "  GPUs: ${NUM_GPUS}, Tasks: ${NUM_TASKS}, Devices/task: ${DEVICES_PER_TASK}"
    echo "  Expected world_size: ${EXPECTED_WORLD_SIZE}"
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
        --ntasks-per-node="${NUM_TASKS}"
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
