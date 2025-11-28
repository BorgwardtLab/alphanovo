#!/usr/bin/env bash
# Script to submit multiple jobs with different GPU counts, gradient accumulation, and clipping settings
# Usage: ./submit_multiple_configs_and_harware.sh <experiment_name>
# Example: ./submit_multiple_configs_and_harware.sh grad_acc_vs_gpu

set -euo pipefail

# Check for experiment name argument
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <experiment_name>"
    echo "Example: $0 grad_acc_vs_gpu"
    exit 1
fi

EXPERIMENT_NAME="$1"

# Define configurations: "num_gpus:grad_acc:clip_val"
# clip_val: 1.0 = enabled, null = disabled
declare -A CONFIGS=(
    ["8gpu_2acc_clip"]="8:4:3.0"
    ["8gpu_8acc_clip"]="8:2:3.0"
    # ["8gpu_8acc_clip"]="8:8:3.0"
    # ["1gpu_8acc_clip"]="1:8:3.0"
    # # Gradient clipping enabled (1.0)
    # ["1gpu_1acc_clip"]="1:1:1.0"
    # ["8gpu_1acc_clip"]="8:1:1.0"
    # ["8gpu_8acc_clip"]="8:8:1.0"
    # ["1gpu_8acc_clip"]="1:8:1.0"
    # # Gradient clipping disabled (null)
    # ["1gpu_1acc_noclip"]="1:1:null"
    # ["8gpu_1acc_noclip"]="8:1:null"
    # ["8gpu_8acc_noclip"]="8:8:null"
    # ["1gpu_8acc_noclip"]="1:8:null"
)

# Hardware settings
GPU_TYPE="h200"
CPUS_PER_GPU=12
MEM_PER_GPU="243G"

# Base script template
BASE_SCRIPT="experiments/reducers/training_run_dais.sh"

# Submit each configuration
for config_name in "${!CONFIGS[@]}"; do
    IFS=':' read -r num_gpus grad_acc clip_val <<< "${CONFIGS[$config_name]}"

    echo "Submitting job: ${config_name}"
    echo "  GPUs: ${num_gpus}, Grad Acc: ${grad_acc}, Clip: ${clip_val}"

    # Build sbatch args - add --exclusive BEFORE --gres for >4 GPUs
    SBATCH_ARGS=(
        --job-name="anovo_${config_name}"
    )
    if [[ "${num_gpus}" -gt 4 ]]; then
        SBATCH_ARGS+=(--exclusive)
    fi
    SBATCH_ARGS+=(
        --gres="gpu:${GPU_TYPE}:${num_gpus}"
        --cpus-per-gpu="${CPUS_PER_GPU}"
        --mem-per-gpu="${MEM_PER_GPU}"
        --export="ALL,EXPERIMENT_NAME=${EXPERIMENT_NAME},CONFIG_NAME=${config_name},GRAD_ACC=${grad_acc},CLIP_VAL=${clip_val}"
        --parsable
    )

    # Submit with overridden SBATCH directives
    JOB_ID=$(sbatch "${SBATCH_ARGS[@]}" "${BASE_SCRIPT}")

    echo "  Submitted as job ID: ${JOB_ID}"
    echo ""
done

echo "All jobs submitted!"
