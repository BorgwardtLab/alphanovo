#!/usr/bin/env bash
#SBATCH --job-name=anovo
#SBATCH --cpus-per-gpu=12
#SBATCH --mem-per-gpu=243G
#SBATCH --gres=gpu:h100:2
#SBATCH --time=10-00:00:00
#SBATCH --partition=p.hpcl94g,p.hpcl91
#SBATCH --requeue
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/logs/%u/%x/%j/slurm-%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/logs/%u/%x/%j/slurm-%j.err

# =========================================================================
# CONFIGURATION: Change these paths to relocate your run
# =========================================================================
PROJECT_DIR="/fs/pool/pool-hartout/Documents/Git/alphanovo"
LOG_BASE_DIR="/fs/pool/pool-mann-borgwardt/alphanovo/logs"
# Define the list of users who should have access
USERS=("hartout" "lebedev")
GROUPS=("b_borgwardt" "b_mann")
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
  logs.path="${RUN_DIR}" \
  training.validate_before_training=false \
  training.checkpoint.model_save_folder_path="${CKPT_DIR}" \
  "${RESUME[@]}"
