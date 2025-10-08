#!/usr/bin/env bash
#SBATCH --job-name=res_test
#SBATCH --cpus-per-task=12
#SBATCH --mem=240G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=0:03:00
#SBATCH --requeue
#SBATCH --output=/dais/fs/scratch/%u/alphanovo/runs/%u/%x/%j/slurm-%j.out
#SBATCH --error=/dais/fs/scratch/%u/alphanovo/runs/%u/%x/%j/slurm-%j.err

echo "========================================="
echo "Job started at: $(date)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Restart count: ${SLURM_RESTART_COUNT:-0}"
echo "Time limit: 3 minutes"
echo "========================================="

# Safety: Limit maximum requeues to prevent infinite loops from persistent errors
MAX_REQUEUES=10
CURRENT_RESTART=${SLURM_RESTART_COUNT:-0}
if [ "$CURRENT_RESTART" -ge "$MAX_REQUEUES" ]; then
    echo "ERROR: Reached maximum requeues ($MAX_REQUEUES)"
    echo "This likely indicates a persistent hardware or configuration issue"
    exit 1
fi

set -euo pipefail
cd /u/phih/Documents/Git/alphanovo
source .venv/bin/activate

RUN_DIR=/dais/fs/scratch/phih/alphanovo/runs/${USER}/${SLURM_JOB_NAME}/${SLURM_JOB_ID}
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
    
    # Log last few lines of stderr if available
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

# Timer-based requeue for testing: requeue after 2 minutes (120 seconds)
# This gives 1 minute buffer before 3-minute limit
WORK_TIME=$((2 * 60))  # 2 minutes = 120 seconds

echo "Starting background timer to requeue at ${WORK_TIME}s (2 minutes)"
(
    sleep $WORK_TIME
    echo ""
    echo ">>> Timer reached ${WORK_TIME}s - triggering automatic requeue at $(date)"
    echo ">>> Requeueing job ${SLURM_JOB_ID} to continue training"
    scontrol requeue "${SLURM_JOB_ID}"
) &
TIMER_PID=$!

# Run training
srun python scripts/train.py \
    data=dais_metaptcm \
    data.limit_loaded_files=10 \
    debug=debug \
    training.validate_before_training=false \
    training.val_check_interval=0.5 training.checkpoint.every_n_train_steps=5 \
    logs.path="${RUN_DIR}" \
    training.checkpoint.model_save_folder_path="${CKPT_DIR}" \
    "${RESUME[@]}"

# If training completes naturally, kill the timer
kill $TIMER_PID 2>/dev/null || true
wait $TIMER_PID 2>/dev/null || true

echo "Training completed successfully at $(date)"
