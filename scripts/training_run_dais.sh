#!/usr/bin/env bash
#SBATCH --job-name=anovo
#SBATCH --cpus-per-gpu=12
#SBATCH --mem-per-gpu=243G
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:h200:8
#SBATCH --nodes=1
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/dais/fs/scratch/%u/alphanovo/runs/%u/%x/%j/slurm-%j.out
#SBATCH --error=/dais/fs/scratch/%u/alphanovo/runs/%u/%x/%j/slurm-%j.err

# =========================================================================
# CONFIGURATION: Change these paths to relocate your run
# =========================================================================
LOG_BASE_DIR="/dais/fs/scratch/phih/alphanovo/runs"
case "${USER}" in
    phih)
        PROJECT_DIR="/u/phih/Documents/Git/alphanovo"
        ;;
    mleb)
        PROJECT_DIR="/dais/u/mleb/alphanovo-main"
        ;;
    *)
        echo "Unknown user '${USER}'. Please add your PROJECT_DIR to the script."
        exit 1
        ;;
esac
# Define the list of users who should have access
USERS=("phih" "mleb")
# =========================================================================

# =========================================================================
# Helper functions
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

# Initialize training run
# Sets up directories, activates virtual environment, and prepares checkpoint handling
# Sets: RUN_DIR, CKPT_DIR, RESUME array
setup_training_run() {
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

# Set ACL permissions for users and groups
# Uses USERS and GROUPS variables from the script's scope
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

# Run training with provided arguments
# Arguments:
#   All remaining arguments are passed to the training script
run_training() {
    # Run training with all provided arguments
    srun python scripts/train.py "$@"

    # If training completes naturally, kill the timer
    stop_requeue_timer
    echo "Training completed successfully at $(date)"
}

# =========================================================================
# Main execution
# =========================================================================

# Initialize job
log_job_start
check_max_requeues 50

set -euo pipefail

# Setup training run
setup_training_run

# Setup error handling
trap error_handler ERR

# Start timer-based requeue
start_requeue_timer

# Set ACL permissions
set_run_permissions

# Build extra args for logging
EXTRA_ARGS=()

# Build run name for logging: experiment_name/config_name/job_id
RUN_NAME="${SLURM_JOB_NAME}"
if [[ -n "${EXPERIMENT_NAME:-}" ]]; then
    RUN_NAME="${EXPERIMENT_NAME}/${RUN_NAME}"
fi
RUN_NAME="${RUN_NAME}/${SLURM_JOB_ID}"

# WandB and Comet naming
EXTRA_ARGS+=("logs.wandb.name=${RUN_NAME}")
EXTRA_ARGS+=("logs.comet.name=${RUN_NAME}")

# Use SLURM_JOB_ID as Comet experiment key to resume same experiment on requeue
EXTRA_ARGS+=("logs.comet.experiment_key=${SLURM_JOB_ID}")

# Run training with specific configuration
run_training \
  data=dais_metaptcm \
  data.limit_loaded_files=10 \
  loaders=h200 \
  logs.path="${RUN_DIR}" \
  training.validate_before_training=false \
  training.checkpoint.model_save_folder_path="${CKPT_DIR}" \
  "${RESUME[@]}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
