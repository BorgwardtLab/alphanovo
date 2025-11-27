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

echo "========================================="
echo "Job started at: $(date)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Restart count: ${SLURM_RESTART_COUNT:-0}"
echo "Time limit: 24 hours"
echo "========================================="

# Safety: Limit maximum requeues to prevent infinite loops from persistent errors
MAX_REQUEUES=50
CURRENT_RESTART=${SLURM_RESTART_COUNT:-0}
if [ "$CURRENT_RESTART" -ge "$MAX_REQUEUES" ]; then
    echo "ERROR: Reached maximum requeues ($MAX_REQUEUES)"
    echo "This likely indicates a persistent hardware or configuration issue"
    exit 1
fi

set -euo pipefail
cd "${PROJECT_DIR}"
source .venv/bin/activate

RUN_DIR="${LOG_BASE_DIR}/${USER}/${SLURM_JOB_NAME}/${SLURM_JOB_ID}"
CKPT_DIR="${RUN_DIR}/checkpoints"
mkdir -p "${CKPT_DIR}"

# auto-pick latest last*.ckpt if present
CKPT=$(ls -1t "${CKPT_DIR}"/last*.ckpt 2>/dev/null | head -n1 || true)
RESUME=()
if [ -n "${CKPT}" ]; then
    RESUME=(training.resume_from_checkpoint="${CKPT}")
    echo "Resuming from checkpoint: ${CKPT}"
fi

# Error handler: requeue if checkpoint exists, otherwise fail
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
trap error_handler ERR

# Timer-based requeue: requeue after 23.5 hours (84600 seconds)
# This gives 30 minutes buffer before 24-hour limit
WORK_TIME=$((23 * 3600 + 30 * 60))

echo "Starting background timer to requeue at ${WORK_TIME}s (23.5 hours)"
(
    sleep $WORK_TIME
    echo ""
    echo ">>> Timer reached ${WORK_TIME}s - triggering automatic requeue at $(date)"
    echo ">>> Requeueing job ${SLURM_JOB_ID} to continue training"
    scontrol requeue "${SLURM_JOB_ID}"
) &
TIMER_PID=$!

# Set ACL permissions for each user
for user in "${USERS[@]}"; do
    setfacl -R -m u:${user}:rwx "${RUN_DIR}"
done
# Run training
srun python scripts/train.py \
  data=dais_metaptcm \
  loaders=h200 \
  logs.path="${RUN_DIR}" \
  training.validate_before_training=false \
  data.limit_loaded_files=30 \
  training.checkpoint.model_save_folder_path="${CKPT_DIR}" \
  logs.wandb.id="${SLURM_JOB_NAME}-${SLURM_JOB_ID}" \
  logs.wandb.name="${SLURM_JOB_NAME}-${SLURM_JOB_ID}" \
  logs.comet.name="${SLURM_JOB_NAME}-${SLURM_JOB_ID}" \
  logs.comet.experiment_key="${SLURM_JOB_NAME}-${SLURM_JOB_ID}" \
  "${RESUME[@]}"

# If training completes naturally, kill the timer
kill $TIMER_PID 2>/dev/null || true

echo "Training completed successfully at $(date)"
