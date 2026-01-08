#!/usr/bin/env bash
# Shared functions for training scripts
# This script provides common functionality for SLURM-based training runs

# =========================================================================
# Setup and initialization
# =========================================================================

# Initialize training run
# Sets up directories, activates virtual environment, and prepares checkpoint handling
# Arguments:
#   $1: PROJECT_DIR - Path to the project directory
#   $2: LOG_BASE_DIR - Base directory for logs
# Sets: RUN_DIR, CKPT_DIR, RESUME array
setup_training_run() {
    local PROJECT_DIR="$1"
    local LOG_BASE_DIR="$2"

    cd "${PROJECT_DIR}"
    source .venv/bin/activate

    RUN_DIR="${LOG_BASE_DIR}/${USER}/${SLURM_JOB_NAME}/${SLURM_JOB_ID}"
    CKPT_DIR="${RUN_DIR}/checkpoints"
    mkdir -p "${CKPT_DIR}"

    # auto-pick latest last*.ckpt if present
    local CKPT=$(ls -1t "${CKPT_DIR}"/last*.ckpt 2>/dev/null | head -n1 || true)
    RESUME=()
    if [ -n "${CKPT}" ]; then
        RESUME=(training.resume_from_checkpoint="${CKPT}")
        echo "Resuming from checkpoint: ${CKPT}"
    fi
}

# =========================================================================
# Error handling
# =========================================================================

# Error handler: requeue if checkpoint exists, otherwise fail
# This function should be called with: trap error_handler ERR
error_handler() {
    local exit_code=$?
    echo ""
    echo "========================================="
    echo "ERROR DETECTED"
    echo "========================================="
    echo "Training failed with exit code ${exit_code} at $(date)"
    echo "Restart count: ${SLURM_RESTART_COUNT:-0}"
    echo "Node: ${SLURMD_NODENAME:-unknown}"

    if [ -n "${CKPT_DIR}" ] && [ -d "${CKPT_DIR}" ]; then
        echo "Checkpoint directory exists: ${CKPT_DIR}"
    fi

    # Check if any checkpoint was created
    if ls "${CKPT_DIR}"/last*.ckpt 1> /dev/null 2>&1; then
        echo "Checkpoint found - attempting to requeue and retry"
        echo "This could be a transient hardware error or OOM issue"
        echo "========================================="
        scontrol requeue "${SLURM_JOB_ID}"
    else
        echo "No checkpoint found - failing without requeue"
        echo "This is likely a configuration error, not a hardware issue"
        echo "========================================="
        exit "${exit_code}"
    fi
}

# =========================================================================
# Timer-based requeue
# =========================================================================

# Start background timer to requeue job before time limit
# Arguments:
#   $1: WORK_TIME - Time in seconds before requeue (default: 23.5 hours)
# Sets: TIMER_PID
start_requeue_timer() {
    local WORK_TIME="${1:-$((23 * 3600 + 30 * 60))}"  # Default: 23.5 hours

    echo "Starting background timer to requeue at ${WORK_TIME}s (23.5 hours)"
    (
        sleep $WORK_TIME
        echo ""
        echo ">>> Timer reached ${WORK_TIME}s - triggering automatic requeue at $(date)"
        echo ">>> Requeueing job ${SLURM_JOB_ID} to continue training"
        scontrol requeue "${SLURM_JOB_ID}"
    ) &
    TIMER_PID=$!
}

# Stop the requeue timer
stop_requeue_timer() {
    kill $TIMER_PID 2>/dev/null || true
}

# =========================================================================
# Permissions
# =========================================================================

# Set ACL permissions for users and groups
# Uses USERS and GROUPS variables from the calling script's scope
set_run_permissions() {
    # Set ACL permissions for each user
    if [ -n "${USERS:-}" ] && [ ${#USERS[@]} -gt 0 ]; then
        for user in "${USERS[@]}"; do
            setfacl -R -m u:${user}:rwx "${RUN_DIR}"
        done
    fi

    # Set ACL permissions for each group (if provided)
    if [ -n "${GROUPS:-}" ] && [ ${#GROUPS[@]} -gt 0 ]; then
        for group in "${GROUPS[@]}"; do
            setfacl -R -m g:${group}:rwx "${RUN_DIR}"
        done
    fi
}

# =========================================================================
# Job startup logging
# =========================================================================

# Print job startup information
log_job_start() {
    echo "========================================="
    echo "Job started at: $(date)"
    echo "Job ID: ${SLURM_JOB_ID}"
    echo "Restart count: ${SLURM_RESTART_COUNT:-0}"
    echo "Time limit: 24 hours"
    echo "========================================="
}

# Check maximum requeues and exit if exceeded
# Arguments:
#   $1: MAX_REQUEUES - Maximum number of requeues allowed (default: 50)
check_max_requeues() {
    local MAX_REQUEUES="${1:-50}"
    local CURRENT_RESTART=${SLURM_RESTART_COUNT:-0}

    if [ "$CURRENT_RESTART" -ge "$MAX_REQUEUES" ]; then
        echo "ERROR: Reached maximum requeues ($MAX_REQUEUES)"
        echo "This likely indicates a persistent hardware or configuration issue"
        exit 1
    fi
}

# =========================================================================
# Training execution
# =========================================================================

# Run training with provided arguments
# Arguments:
#   All remaining arguments are passed to the training script
run_training() {
    # Run training with all provided arguments
    # Use --mem=0 to tell srun not to allocate memory (already allocated by sbatch)
    # This prevents conflicts with SLURM_MEM_PER_GPU, SLURM_MEM_PER_CPU, etc.
    srun --mem=0 python scripts/train.py "$@"

    # If training completes naturally, kill the timer
    stop_requeue_timer
    echo "Training completed successfully at $(date)"
}

# =========================================================================
# Main execution block
# Only execute if script is run directly (not sourced)
# =========================================================================

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    set -euo pipefail

    # Get project directory from environment or use current directory
    PROJECT_DIR="${ALPHANOVO_PROJECT_DIR:-$(pwd)}"
    LOG_BASE_DIR="${PROJECT_DIR}/logs"

    # Setup training run
    setup_training_run "${PROJECT_DIR}" "${LOG_BASE_DIR}"

    # Log job start
    log_job_start

    # Check maximum requeues
    check_max_requeues

    # Set up error handler
    trap error_handler ERR

    # Start requeue timer (optional, for long jobs - uncomment if needed)
    # start_requeue_timer

    # Set permissions if USERS or GROUPS are defined
    set_run_permissions

    # Combine RESUME array with passed arguments and run training
    run_training "${RESUME[@]}" "$@"
fi
