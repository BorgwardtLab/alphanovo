#!/usr/bin/env bash
#SBATCH --job-name=anovo
#SBATCH --cpus-per-gpu=12
#SBATCH --mem-per-gpu=243G
#SBATCH --gres=gpu:h200:1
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

# Source shared functions
# Use SLURM_SUBMIT_DIR since BASH_SOURCE points to SLURM's temp copy
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "${PROJECT_ROOT}/scripts/training_helpers.sh"

# Initialize job
log_job_start
check_max_requeues 50

set -euo pipefail

# Setup training run
setup_training_run "${PROJECT_DIR}" "${LOG_BASE_DIR}"

# Setup error handling
trap error_handler ERR

# Start timer-based requeue
start_requeue_timer

# Set ACL permissions
set_run_permissions

# Build extra args from environment variables
EXTRA_ARGS=()

# Gradient accumulation
if [[ -n "${GRAD_ACC:-}" ]]; then
    EXTRA_ARGS+=("training.accumulate_grad_batches=${GRAD_ACC}")
fi

# Gradient clipping
if [[ -n "${CLIP_VAL:-}" ]]; then
    EXTRA_ARGS+=("training.gradient_clip_val=${CLIP_VAL}")
fi

# Build run name for logging: experiment_name/config_name/job_id
RUN_NAME="${SLURM_JOB_NAME}"
if [[ -n "${EXPERIMENT_NAME:-}" ]]; then
    RUN_NAME="${EXPERIMENT_NAME}/${RUN_NAME}"
fi
RUN_NAME="${RUN_NAME}/${SLURM_JOB_ID}"

# WandB and Comet naming
EXTRA_ARGS+=("logs.wandb.name=${RUN_NAME}")
EXTRA_ARGS+=("logs.comet.name=${RUN_NAME}")

# Run training with specific configuration
run_training \
  data=dais_metaptcm \
  loaders=h200 \
  logs.path="${RUN_DIR}" \
  training.validate_before_training=false \
  training.checkpoint.model_save_folder_path="${CKPT_DIR}" \
  "${RESUME[@]}" \
  "${EXTRA_ARGS[@]}"
