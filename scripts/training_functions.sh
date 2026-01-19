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

set -euo pipefail

# Project directory (can be overridden before sourcing)
: "${PROJECT_DIR:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Find latest checkpoint for resumption
# Usage: CKPT=$(find_latest_checkpoint "/path/to/checkpoints")
find_latest_checkpoint() {
    local ckpt_dir="$1"

    # Prefer last.ckpt (saved by SaveOnPreemption or ModelCheckpoint)
    if [[ -f "${ckpt_dir}/last.ckpt" ]]; then
        echo "${ckpt_dir}/last.ckpt"
        return
    fi

    # Fall back to most recent preemption checkpoint
    local latest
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
