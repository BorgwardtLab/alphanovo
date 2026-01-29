#!/usr/bin/env bash
# SLURM training wrapper with crash recovery.
#
# Usage:
#   sbatch [sbatch-options] scripts/train_slurm.sh [hydra-overrides...]
#
# Examples:
#   # 4-GPU training on H100s
#   sbatch --gres=gpu:h100:4 --ntasks=4 scripts/train_slurm.sh data=mydata
#
#   # Override training params
#   sbatch --gres=gpu:2 --ntasks=2 scripts/train_slurm.sh training.max_epochs=50 loaders=l40
#
# Environment Variables:
#   MAX_REQUEUES      Max automatic requeue attempts on failure (default: 3)
#   DISABLE_REQUEUE   Set to 1 to disable automatic requeueing
#
# Features:
#   - Auto-resumes from latest checkpoint (handled by Python, see controller.py)
#   - Requeues job on crash (NCCL timeouts, OOM, etc.) up to MAX_REQUEUES times
#   - Logs saved to logs/${USER}/${SLURM_JOB_NAME}/${SLURM_JOB_ID}/
#
# Checkpoint Resumption:
#   Python auto-discovers checkpoints in the checkpoint directory. Control via:
#   - training.resume_from_checkpoint=null    Auto-discover (default)
#   - training.resume_from_checkpoint=auto    Auto-discover (explicit)
#   - training.resume_from_checkpoint=/path   Use specific checkpoint
#   - training.resume_from_checkpoint=none    Don't resume, start fresh
#
# Hydra config groups (see config/ for options):
#   data=<name>       Dataset config (e.g., raven_metaptcm, mpib_massivekb_full)
#   model=<name>      Model architecture (alphanovo, casanovo, llama, gpt2)
#   loaders=<name>    DataLoader settings per GPU type (h100, h200, l40)
#   compute=<name>    Compute backend settings

set -euo pipefail

SHARE_WITH_USERS="phih mleb"
MAX_REQUEUES="${MAX_REQUEUES:-3}"
DISABLE_REQUEUE="${DISABLE_REQUEUE:-0}"

# Note: SIGUSR1 handling for preemption is done by Lightning's SLURMEnvironment(auto_requeue=True)
# which saves hpc_ckpt_*.ckpt and calls scontrol requeue automatically. No bash trap needed.

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

echo "========================================="
echo "Job: ${SLURM_JOB_NAME:-train} (ID: ${SLURM_JOB_ID})"
echo "Node: ${SLURMD_NODENAME:-local}, GPUs: ${SLURM_GPUS_ON_NODE:-1}"
echo "Started: $(date)"
echo "========================================="

# Setup run directory for logs and requeue state
RUN_DIR="${PROJECT_DIR}/logs/${USER}/${SLURM_JOB_NAME:-train}/${SLURM_JOB_ID}"
mkdir -p "${RUN_DIR}"
REQUEUE_COUNT_FILE="${RUN_DIR}/.requeue_count"

ATTEMPT=0
if [[ -f "${REQUEUE_COUNT_FILE}" ]]; then
    ATTEMPT="$(cat "${REQUEUE_COUNT_FILE}" 2>/dev/null || echo 0)"
    ATTEMPT="${ATTEMPT:-0}"
fi
LOG_DIR="${RUN_DIR}/slurm_logs"
mkdir -p "${LOG_DIR}"
STDOUT_LOG="${LOG_DIR}/slurm.${SLURM_JOB_ID}.attempt${ATTEMPT}.out"
STDERR_LOG="${LOG_DIR}/slurm.${SLURM_JOB_ID}.attempt${ATTEMPT}.err"
exec > >(tee -a "${STDOUT_LOG}") 2> >(tee -a "${STDERR_LOG}" >&2)

# Set ACL permissions (best-effort)
for user in ${SHARE_WITH_USERS}; do
    setfacl -R -m "u:${user}:rwx" "${RUN_DIR}" 2>/dev/null || true
done

# Run training - checkpoint discovery is handled by Python
set +e
srun --mem=0 python scripts/train.py "$@" &
wait $!
RC=$?
set -e

if [[ "${RC}" -ne 0 ]]; then
    if [[ "${DISABLE_REQUEUE}" -eq 1 ]]; then
        echo "Training failed with exit code ${RC}. Requeueing disabled."
        exit "${RC}"
    fi

    # Requeue on crash (NCCL timeouts, OOM, etc.) up to MAX_REQUEUES times
    COUNT=0
    if [[ -f "${REQUEUE_COUNT_FILE}" ]]; then
        COUNT="$(cat "${REQUEUE_COUNT_FILE}" 2>/dev/null || echo 0)"
    fi
    COUNT="${COUNT:-0}"

    if [[ "${COUNT}" -lt "${MAX_REQUEUES}" ]]; then
        NEXT_COUNT=$((COUNT + 1))
        echo "${NEXT_COUNT}" > "${REQUEUE_COUNT_FILE}"
        echo "Training failed with exit code ${RC}. Requeueing job ${SLURM_JOB_ID} (${NEXT_COUNT}/${MAX_REQUEUES})..."
        if command -v scontrol >/dev/null 2>&1; then
            scontrol requeue "${SLURM_JOB_ID}" || true
            exit 0
        else
            echo "Warning: scontrol not found; cannot requeue automatically."
        fi
    else
        echo "Training failed with exit code ${RC}. Max requeues reached (${MAX_REQUEUES}); not requeueing."
    fi

    exit "${RC}"
fi

echo "Completed: $(date)"
