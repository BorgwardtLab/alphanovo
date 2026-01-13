#!/usr/bin/env bash
# Scheduler tests: Verify training behavior is consistent across GPU/node configurations
# Tests that multi-GPU and multi-node setups produce equivalent results
#
# Usage: ./scheduler_tests.sh [additional_args...]
#
# Features:
#   - Automatic requeueing on preemption/timeout
#   - Checkpoint resumption from last.ckpt
#   - Persistent wandb/comet experiment IDs across restarts

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${PROJECT_DIR}"

# Source reusable training functions
source "${PROJECT_DIR}/scripts/training_functions.sh"

# Detect cluster
HOSTNAME=$(hostname)
case "$HOSTNAME" in
    hpcl*)        DEFAULT_GPU_TYPE="h100"; DEFAULT_PARTITION="p.hpcl94g" ;;
    *dais*|dnode*) DEFAULT_GPU_TYPE="h200"; DEFAULT_PARTITION="" ;;
    *raven*|r*)   DEFAULT_GPU_TYPE="a100"; DEFAULT_PARTITION="" ;;
    *)            DEFAULT_GPU_TYPE=""; DEFAULT_PARTITION="" ;;
esac

# =============================================================================
# SHARED TEST CONFIGURATION
# =============================================================================
# Fixed data config to ensure identical datasets across all GPU scaling tests
# Using deterministic seed and limited files for reproducibility
DATA_LIMIT_FILES=3
RANDOM_SEED=3407
WARMUP_ITERS=500
MAX_EPOCHS=2

# Base effective batch size: 1024 = batch_size * accumulate * world_size
# Each config maintains this invariant to ensure comparable training dynamics

# =============================================================================
# EXPERIMENT CONFIGURATIONS
# Nodes have 8 GPUs each - configs designed to test single-node vs multi-node
# =============================================================================

# -----------------------------------------------------------------------------
# 1 GPU baseline: Reference for all comparisons
# world_size=1, effective_batch=1024 (128*8*1)
# -----------------------------------------------------------------------------
config_1gpu_baseline() {
    NAME="scheduler_1gpu_baseline"
    NUM_GPUS=1
    NUM_NODES=1
    TIME="0-01:00:00"
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "data.limit_loaded_files=${DATA_LIMIT_FILES}"
        "model=test"
        "loaders.train.batch_size=128"
        "training.accumulate_grad_batches=8"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=${MAX_EPOCHS}"
        "debug.enable=true"
        "+debug.limit_val_batches=0"
        "training.warmup_iters=${WARMUP_ITERS}"
        "training.seed.random_seed=${RANDOM_SEED}"
    )
}

# -----------------------------------------------------------------------------
# 2 GPU single node: Test DDP on single node
# world_size=2, effective_batch=1024 (128*4*2)
# -----------------------------------------------------------------------------
config_2gpu_1node() {
    NAME="scheduler_2gpu_1node"
    NUM_GPUS=2
    NUM_NODES=1
    TIME="0-01:00:00"
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "data.limit_loaded_files=${DATA_LIMIT_FILES}"
        "model=test"
        "loaders.train.batch_size=128"
        "training.accumulate_grad_batches=4"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=${MAX_EPOCHS}"
        "debug.enable=true"
        "+debug.limit_val_batches=0"
        "training.warmup_iters=${WARMUP_ITERS}"
        "training.seed.random_seed=${RANDOM_SEED}"
    )
}

# -----------------------------------------------------------------------------
# 4 GPU single node: Test DDP scaling on single node
# world_size=4, effective_batch=1024 (128*2*4)
# -----------------------------------------------------------------------------
config_4gpu_1node() {
    NAME="scheduler_4gpu_1node"
    NUM_GPUS=4
    NUM_NODES=1
    TIME="0-01:00:00"
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "data.limit_loaded_files=${DATA_LIMIT_FILES}"
        "model=test"
        "loaders.train.batch_size=128"
        "training.accumulate_grad_batches=2"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=${MAX_EPOCHS}"
        "debug.enable=true"
        "+debug.limit_val_batches=0"
        "training.warmup_iters=${WARMUP_ITERS}"
        "training.seed.random_seed=${RANDOM_SEED}"
    )
}

# -----------------------------------------------------------------------------
# 8 GPU single node: Full single-node baseline
# world_size=8, effective_batch=1024 (128*1*8)
# -----------------------------------------------------------------------------
config_8gpu_1node() {
    NAME="scheduler_8gpu_1node"
    NUM_GPUS=8
    NUM_NODES=1
    TIME="0-01:00:00"
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "data.limit_loaded_files=${DATA_LIMIT_FILES}"
        "model=test"
        "loaders.train.batch_size=128"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=${MAX_EPOCHS}"
        "debug.enable=true"
        "+debug.limit_val_batches=0"
        "training.warmup_iters=${WARMUP_ITERS}"
        "training.seed.random_seed=${RANDOM_SEED}"
    )
}

# -----------------------------------------------------------------------------
# 16 GPU multi-node: 8 GPUs per node x 2 nodes (full capacity)
# Tests full multi-node scaling with all GPUs
# world_size=16, effective_batch=2048 (128*1*16) - doubled for scaling test
# -----------------------------------------------------------------------------
config_16gpu_2node() {
    NAME="scheduler_16gpu_2node"
    NUM_GPUS=8  # GPUs per node (full node)
    NUM_NODES=2
    TIME="0-01:00:00"
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "data.limit_loaded_files=${DATA_LIMIT_FILES}"
        "model=test"
        "loaders.train.batch_size=128"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=${MAX_EPOCHS}"
        "debug.enable=true"
        "+debug.limit_val_batches=0"
        "training.warmup_iters=${WARMUP_ITERS}"
        "training.seed.random_seed=${RANDOM_SEED}"
    )
}

# =============================================================================
# MAIN LOOP
# =============================================================================

# Auto-discover config functions
EXPERIMENT_LIST=($(declare -F | awk '/config_/ {print $3}'))

# Pass additional args to all experiments
SCRIPT_ARGS=("$@")

for config_func in "${EXPERIMENT_LIST[@]}"; do
    (
        # Reset defaults
        NAME=""
        NUM_GPUS=1
        NUM_NODES=1
        TIME="0-01:00:00"
        HYDRA_OVERRIDES=()
        GPU_TYPE="${DEFAULT_GPU_TYPE}"
        PARTITION="${DEFAULT_PARTITION}"

        # Load config
        "${config_func}"

        if [[ -z "${NAME}" ]]; then
            echo "Error: NAME not set in ${config_func}"
            exit 1
        fi

        # Calculate total world size
        WORLD_SIZE=$((NUM_GPUS * NUM_NODES))

        # Setup experiment state (ID, directories, etc.)
        setup_experiment "${NAME}"

        echo "----------------------------------------------------------------"
        echo "Submitting: ${NAME}"
        echo "  GPUs per node: ${NUM_GPUS}"
        echo "  Nodes: ${NUM_NODES}"
        echo "  World size: ${WORLD_SIZE}"
        echo "  GPU type: ${GPU_TYPE}"
        echo "  Experiment ID: ${EXPERIMENT_ID}"
        echo "----------------------------------------------------------------"

        # Build sbatch command
        SBATCH_ARGS=(
            --job-name="anovo_${NAME}"
            --nodes="${NUM_NODES}"
            --ntasks-per-node="${NUM_GPUS}"
            --cpus-per-gpu=10
            --mem-per-gpu=125G
            --time="${TIME}"
            --output="logs/slurm_logs/%j_%x.out"
            --error="logs/slurm_logs/%j_%x.err"
            # Requeueing support
            $(get_requeue_sbatch_args)
        )
        [[ -n "${GPU_TYPE}" ]] && SBATCH_ARGS+=(--gres="gpu:${GPU_TYPE}:${NUM_GPUS}")
        [[ -n "${PARTITION}" ]] && SBATCH_ARGS+=(--partition="${PARTITION}")
        [[ "${NUM_GPUS}" -gt 4 ]] && SBATCH_ARGS+=(--exclusive)

        # Build Hydra args
        HYDRA_ARGS=(
            "${HYDRA_OVERRIDES[@]}"
            "compute.devices=${NUM_GPUS}"
            "compute.num_nodes=${NUM_NODES}"
            # Experiment tracking and checkpoint resumption
            $(get_experiment_hydra_args "${NAME}")
        )

        sbatch "${SBATCH_ARGS[@]}" scripts/train_slurm.sh "${HYDRA_ARGS[@]}" "${SCRIPT_ARGS[@]}"

        print_resume_instructions "$0"
        echo ""
    )
done

echo "All scheduler tests submitted."
echo ""
echo "Test configurations:"
echo "  Single-node scaling: 1, 2, 4, 8 GPUs"
echo "  Multi-node: 16 GPUs (8 per node x 2 nodes)"
