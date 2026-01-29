#!/usr/bin/env bash
# Reusable functions for training scripts with requeueing support
#
# Usage: source this file in your training scripts
#   source "$(dirname "$0")/../scripts/training_functions.sh"
#
# Functions provided:
#   find_latest_checkpoint <dir>      - Find the latest checkpoint file
#   setup_experiment <name>           - Setup experiment directory and state
#   get_requeue_sbatch_args           - Get SLURM args for requeueing support
#   get_experiment_hydra_args <name>  - Get hydra args for tracking and resumption
#   print_resume_instructions         - Print how to manually resume the experiment
#   submit_experiments [args...]      - Main loop for submitting SLURM experiments

set -euo pipefail

# Project directory (can be overridden before sourcing)
: "${PROJECT_DIR:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Find latest checkpoint for resumption
# Usage: CKPT=$(find_latest_checkpoint "/path/to/checkpoints")
find_latest_checkpoint() {
    local ckpt_dir="$1"

    # Prefer last.ckpt (saved by ModelCheckpoint)
    if [[ -f "${ckpt_dir}/last.ckpt" ]]; then
        echo "${ckpt_dir}/last.ckpt"
        return
    fi

    # Check for Lightning's HPC checkpoint (saved by SLURMEnvironment on preemption)
    local latest
    latest=$(find "${ckpt_dir}" -name "hpc_ckpt_*.ckpt" -type f 2>/dev/null | sort -r | head -n1)
    if [[ -n "${latest}" ]]; then
        echo "${latest}"
        return
    fi

    # Fall back to legacy preemption checkpoint
    latest=$(find "${ckpt_dir}" -name "preempt-*.ckpt" -type f 2>/dev/null | sort -r | head -n1)
    if [[ -n "${latest}" ]]; then
        echo "${latest}"
        return
    fi

    # Fall back to most recent model checkpoint
    latest=$(find "${ckpt_dir}" -name "model-*.ckpt" -type f 2>/dev/null | sort -r | head -n1)
    if [[ -n "${latest}" ]]; then
        echo "${latest}"
    fi
}

# Setup experiment directory and persistent state
# Sets: EXPERIMENT_ID, EXPERIMENT_DIR, CHECKPOINT_DIR, WANDB_RUN_ID, COMET_EXPERIMENT_KEY, RESUME_CKPT
# Usage: setup_experiment "my_experiment_name"
setup_experiment() {
    local name="${1:-experiment}"

    # Use existing EXPERIMENT_ID if resuming, otherwise generate new one
    EXPERIMENT_ID="${EXPERIMENT_ID:-$(date +%Y%m%d_%H%M%S)_${name}}"
    EXPERIMENT_DIR="${PROJECT_DIR}/logs/experiments/${EXPERIMENT_ID}"
    CHECKPOINT_DIR="${EXPERIMENT_DIR}/checkpoints"
    local state_file="${EXPERIMENT_DIR}/.experiment_state"

    # Create directories
    mkdir -p "${CHECKPOINT_DIR}"
    mkdir -p "${PROJECT_DIR}/logs/slurm_logs"

    # Load or create experiment state
    if [[ -f "${state_file}" ]]; then
        echo "Resuming experiment: ${EXPERIMENT_ID}"
        # shellcheck source=/dev/null
        source "${state_file}"
    else
        echo "Starting new experiment: ${EXPERIMENT_ID}"
        # Generate persistent IDs for experiment tracking
        WANDB_RUN_ID="$(uuidgen 2>/dev/null || cat /proc/sys/kernel/random/uuid)"
        # Comet requires alphanumeric keys, 32-50 chars (no hyphens like UUID)
        COMET_EXPERIMENT_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(16))' 2>/dev/null || head -c 16 /dev/urandom | xxd -p | tr -d '\n')"
        # Save state for future restarts
        cat > "${state_file}" << EOF
WANDB_RUN_ID="${WANDB_RUN_ID}"
COMET_EXPERIMENT_KEY="${COMET_EXPERIMENT_KEY}"
EOF
    fi

    # Find latest checkpoint
    RESUME_CKPT=$(find_latest_checkpoint "${CHECKPOINT_DIR}")
    if [[ -n "${RESUME_CKPT}" ]]; then
        echo "Will resume from checkpoint: ${RESUME_CKPT}"
    fi

    # Export for use in child processes
    export EXPERIMENT_ID EXPERIMENT_DIR CHECKPOINT_DIR WANDB_RUN_ID COMET_EXPERIMENT_KEY RESUME_CKPT
}

# Get common SLURM args for requeueing support
# Usage: SBATCH_ARGS+=($(get_requeue_sbatch_args))
get_requeue_sbatch_args() {
    if [[ "${DISABLE_REQUEUE:-0}" -eq 1 ]]; then
        echo "--no-requeue"
        echo "--open-mode=append"
        return
    fi
    echo "--requeue"
    echo "--signal=SIGUSR1@120"
    echo "--open-mode=append"
}

# Get hydra args for experiment tracking
# Note: Checkpoint resumption is handled at runtime by train_slurm.sh using CHECKPOINT_DIR
# Usage: HYDRA_ARGS+=($(get_experiment_hydra_args "run_name"))
get_experiment_hydra_args() {
    local name="${1:-experiment}"

    echo "logs.path=${EXPERIMENT_DIR}"
    echo "logs.prefix=${EXPERIMENT_DIR}"
    echo "logs.wandb.name=${name}"
    echo "logs.wandb.id=${WANDB_RUN_ID}"
    echo "logs.wandb.resume=allow"
    echo "logs.comet.name=${name}"
    echo "logs.comet.experiment_key=${COMET_EXPERIMENT_KEY}"
    # Note: training.resume_from_checkpoint is NOT set here.
    # It is determined at job runtime by train_slurm.sh, which checks
    # CHECKPOINT_DIR for the latest checkpoint. This ensures correct
    # resumption after job requeueing/crashes.
}

# Print resume instructions
print_resume_instructions() {
    local script="${1:-$0}"
    echo ""
    echo "To manually resume this experiment later:"
    echo "  EXPERIMENT_ID=${EXPERIMENT_ID} ${script}"
}

# =============================================================================
# EXPERIMENT SUBMISSION LOOP
# =============================================================================
# Main loop for submitting SLURM experiments
#
# Required variables (must be set before calling):
#   DEFAULT_GPU_TYPE    - GPU type for this cluster (e.g., "h100", "h200")
#   DEFAULT_PARTITION   - SLURM partition (can be empty)
#
# Optional variables:
#   DEBUG               - Set to 1 to enable debug mode (default: 0)
#   EXPERIMENT          - Run only this experiment (e.g., "baseline")
#   MEM_PER_GPU         - Memory per GPU (default: "243G", "32G" in debug)
#   CPUS_PER_GPU        - CPUs per GPU (default: 12, 4 in debug)
#
# Optional functions (define before calling if needed):
#   apply_debug_overrides() - Called when DEBUG=1 to modify experiment settings
#
# Usage:
#   # Define config_* functions, then:
#   submit_experiments "$@"
#
# =============================================================================

# Build and run the experiment submission loop
# Arguments: All remaining args are passed to the training script
submit_experiments() {
    local script_args=("$@")

    # Auto-discover config functions
    local all_experiments
    all_experiments=($(declare -F | awk '/config_/ {print $3}'))

    # Handle single experiment selection
    local experiment_list=()
    local experiment_filter="${EXPERIMENT:-}"

    if [[ -n "${experiment_filter}" ]]; then
        # Validate experiment name
        local matched=""
        for exp in "${all_experiments[@]}"; do
            if [[ "${exp}" == "config_${experiment_filter}" || "${exp}" == "${experiment_filter}" ]]; then
                matched="${exp}"
                break
            fi
        done
        if [[ -z "${matched}" ]]; then
            echo "Error: Unknown experiment '${experiment_filter}'"
            echo "Available experiments:"
            for exp in "${all_experiments[@]}"; do
                echo "  - ${exp#config_}"
            done
            exit 1
        fi
        experiment_list=("${matched}")
        echo "Running single experiment: ${matched}"
    else
        experiment_list=("${all_experiments[@]}")
    fi

    # Get the calling script path for resume instructions
    local calling_script="${BASH_SOURCE[1]:-$0}"

    # Submit each experiment
    for config_func in "${experiment_list[@]}"; do
        (
            # Reset defaults
            NAME=""
            NUM_GPUS=8
            NUM_NODES=1
            TIME="23:50:00"
            HYDRA_OVERRIDES=()
            GPU_TYPE="${DEFAULT_GPU_TYPE}"
            PARTITION="${DEFAULT_PARTITION}"

            # Load config
            "${config_func}"

            if [[ -z "${NAME}" ]]; then
                echo "Error: NAME not set in ${config_func}"
                exit 1
            fi

            # Apply debug overrides if DEBUG=1 and function exists
            if [[ "${DEBUG:-0}" -eq 1 ]] && declare -F apply_debug_overrides > /dev/null; then
                apply_debug_overrides
            fi

            # Setup experiment state (ID, directories, etc.)
            setup_experiment "${NAME}"

            echo "----------------------------------------------------------------"
            echo "Submitting: ${NAME}"
            echo "  GPUs: ${NUM_GPUS} per node, Nodes: ${NUM_NODES}"
            echo "  GPU type: ${GPU_TYPE}"
            echo "  Experiment ID: ${EXPERIMENT_ID}"
            echo "  Checkpoint dir: ${CHECKPOINT_DIR}"
            [[ -n "${RESUME_CKPT}" ]] && echo "  Resume from: ${RESUME_CKPT}"
            echo "----------------------------------------------------------------"

            # Set resource limits (can be overridden by caller or debug mode)
            local mem_per_gpu="${MEM_PER_GPU:-243G}"
            local cpus_per_gpu="${CPUS_PER_GPU:-12}"

            # Reduce resources in debug mode
            if [[ "${DEBUG:-0}" -eq 1 ]]; then
                mem_per_gpu="${MEM_PER_GPU:-32G}"
                cpus_per_gpu="${CPUS_PER_GPU:-4}"
            fi

            # Build sbatch command
            SBATCH_ARGS=(
                --job-name="anovo_${NAME}"
                --nodes="${NUM_NODES}"
                --ntasks-per-node="${NUM_GPUS}"
                --cpus-per-gpu="${cpus_per_gpu}"
                --mem-per-gpu="${mem_per_gpu}"
                --time="${TIME}"
                --output="logs/slurm_logs/%j_%x.out"
                --error="logs/slurm_logs/%j_%x.err"
                --export="ALL,CHECKPOINT_DIR=${CHECKPOINT_DIR}"
                $(get_requeue_sbatch_args)
            )
            [[ -n "${GPU_TYPE}" ]] && SBATCH_ARGS+=(--gres="gpu:${GPU_TYPE}:${NUM_GPUS}")
            [[ -n "${PARTITION}" ]] && SBATCH_ARGS+=(--partition="${PARTITION}")
            [[ "${NUM_GPUS}" -gt 4 && "${DEBUG:-0}" -ne 1 ]] && SBATCH_ARGS+=(--exclusive)

            # Build Hydra args
            HYDRA_ARGS=(
                "${HYDRA_OVERRIDES[@]}"
                "compute.devices=${NUM_GPUS}"
                "compute.num_nodes=${NUM_NODES}"
                $(get_experiment_hydra_args "${NAME}")
            )

            sbatch "${SBATCH_ARGS[@]}" scripts/train_slurm.sh "${HYDRA_ARGS[@]}" "${script_args[@]}"

            print_resume_instructions "${calling_script}"
            echo ""
        )
    done

    echo "All experiments submitted."
}
