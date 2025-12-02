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
DEFAULT_GPU_TYPE="h200"
DEFAULT_CPUS_PER_GPU=12
DEFAULT_MEM_PER_GPU="243G"
DEFAULT_TIME="1-00:00:00"

# Base script template
BASE_SCRIPT="scripts/training_run_dais.sh"

# =============================================================================
# EXPERIMENT CONFIGURATIONS
# Define each experiment as a function. All config_* functions are auto-discovered.
# Each function sets:
#     - NAME (required) - experiment name for job naming
#     - NUM_GPUS (required)
#     - HYDRA_OVERRIDES (array, optional)
#     - GPU_TYPE, CPUS_PER_GPU, MEM_PER_GPU, TIME (optional, uses defaults)
# =============================================================================

# Experiment 1: 8 GPUs, 5e-4 LR, 1 grad acc, sum DDP, no avg grad acc
config_8g_lr5e4_sumddp() {
    NAME="8g_lr5e4_sumddp"
    NUM_GPUS=8
    HYDRA_OVERRIDES=(
        "training.learning_rate=5e-4"
        "training.accumulate_grad_batches=1"
        "training.gradient_reduction=sum"
        "training.average_accumulated_gradients=false"
    )
}


# Experiment 3: 1 GPU, 5e-4 LR, 8 grad acc, avg DDP, no avg grad acc
config_1g_lr5e4_ga8_avgddp() {
    NAME="1g_lr5e4_ga8_avgddp"
    NUM_GPUS=1
    HYDRA_OVERRIDES=(
        "training.learning_rate=5e-4"
        "training.accumulate_grad_batches=8"
        "training.gradient_reduction=average"
        "training.average_accumulated_gradients=false"
    )
}

# Experiment 6: 8 GPUs, no gradient clipping
config_8g_noclip() {
    NAME="8g_noclip"
    NUM_GPUS=8
    HYDRA_OVERRIDES=(
        "training.gradient_clip_val=null"
    )
}

# Experiment 7: 8 GPUs, gradient clipping at 5
config_8g_clip5() {
    NAME="8g_clip5"
    NUM_GPUS=8
    HYDRA_OVERRIDES=(
        "training.gradient_clip_val=5"
    )
}

# Experiment 8: 8 GPUs, gradient clipping at 5
config_8g_clip5() {
    NAME="8g_clip5"
    NUM_GPUS=8
    HYDRA_OVERRIDES=(
        "training.gradient_clip_val=5"
        "training.gradient_reduction=average"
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
    echo "  GPUs: ${NUM_GPUS} (${GPU_TYPE})"
    echo "  Hydra: ${HYDRA_OVERRIDES[*]:-none}"

    # Build sbatch args - add --exclusive BEFORE --gres for >4 GPUs
    SBATCH_ARGS=(
        --job-name="anovo_${NAME}"
    )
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
