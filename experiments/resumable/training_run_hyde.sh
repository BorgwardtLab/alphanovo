#!/usr/bin/env bash
#SBATCH --job-name=anovo
#SBATCH --cpus-per-gpu=12
#SBATCH --mem-per-gpu=243G
#SBATCH --partition=p.hpcl94g,p.hpcl91
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/runs/%u/%x/%j/slurm-%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/runs/%u/%x/%j/slurm-%j.err

# =========================================================================
# CONFIGURATION: Change these paths to relocate your run
# =========================================================================
LOG_BASE_DIR="/fs/pool/pool-mann-borgwardt/alphanovo/runs"
case "${USER}" in
    hartout)
        PROJECT_DIR="/fs/pool/pool-hartout/Documents/Git/alphanovo"
        ;;
    lebedev)
        PROJECT_DIR="/fs/pool/pool-lebedev/Documents/Git/alphanovo"
        ;;
    *)
        echo "Unknown user '${USER}'. Please add your PROJECT_DIR to the script."
        exit 1
        ;;
esac
# Define the list of users who should have access
USERS=("hartout" "lebedev")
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

# Run training with specific configuration
run_training \
  data=mpib_metaptcm \
  loaders=h200 \
  logs.path="${RUN_DIR}" \
  training.validate_before_training=false \
  data.limit_loaded_files=5 \
  training.max_epochs=2 \
  training.checkpoint.model_save_folder_path="${CKPT_DIR}" \
  logs.wandb.enable=false \
  "${RESUME[@]}"
