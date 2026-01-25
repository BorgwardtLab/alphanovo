#!/usr/bin/env bash
# SLURM training wrapper with auto-resume and crash recovery.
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
#   CHECKPOINT_DIR    Override checkpoint directory (for persistent experiments across requeues)
#
# Features:
#   - Auto-resumes from latest checkpoint in CHECKPOINT_DIR (if set) or ${RUN_DIR}/checkpoints/
#   - Requeues job on crash (NCCL timeouts, OOM, etc.) up to MAX_REQUEUES times
#   - Logs saved to logs/${USER}/${SLURM_JOB_NAME}/${SLURM_JOB_ID}/
#
# Hydra config groups (see config/ for options):
#   data=<name>       Dataset config (e.g., raven_metaptcm, mpib_massivekb_full)
#   model=<name>      Model architecture (alphanovo, casanovo, llama, gpt2)
#   loaders=<name>    DataLoader settings per GPU type (h100, h200, l40)
#   compute=<name>    Compute backend settings

set -euo pipefail

# Users to share run directory with
SHARE_WITH_USERS="phih mleb"
MAX_REQUEUES="${MAX_REQUEUES:-3}"
DISABLE_REQUEUE="${DISABLE_REQUEUE:-0}"

# Handle SIGUSR1 sent by SLURM before time limit (--signal=SIGUSR1@120)
# Must call scontrol requeue while job is still running, before timeout kills it.
trap '[[ "${DISABLE_REQUEUE}" -ne 1 ]] && scontrol requeue "${SLURM_JOB_ID}" 2>/dev/null; wait; exit 0' SIGUSR1

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

# Source training functions for find_latest_checkpoint
source "${PROJECT_DIR}/scripts/training_functions.sh"

echo "========================================="
echo "Job: ${SLURM_JOB_NAME:-train} (ID: ${SLURM_JOB_ID})"
echo "Node: ${SLURMD_NODENAME:-local}, GPUs: ${SLURM_GPUS_ON_NODE:-1}"
echo "Started: $(date)"
echo "========================================="

# Setup run directory and checkpoint path
# CHECKPOINT_DIR can be passed from experiment scripts for
# persistent checkpoint location across job requeues. Falls back to job-specific dir.
RUN_DIR="${PROJECT_DIR}/logs/${USER}/${SLURM_JOB_NAME:-train}/${SLURM_JOB_ID}"
if [[ -n "${CHECKPOINT_DIR:-}" ]]; then
    CKPT_DIR="${CHECKPOINT_DIR}"
    echo "Using experiment checkpoint directory: ${CKPT_DIR}"
else
    CKPT_DIR="${RUN_DIR}/checkpoints"
fi
mkdir -p "${CKPT_DIR}"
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

# Set ACL permissions (best-effort, don't fail if ACLs unsupported or user doesn't exist)
for user in ${SHARE_WITH_USERS}; do
    setfacl -R -m "u:${user}:rwx" "${RUN_DIR}" 2>/dev/null || true
done

# Find latest checkpoint for auto-resume
# Uses find_latest_checkpoint from training_functions.sh which checks:
# 1. last.ckpt (preferred - saved by SaveOnPreemption or ModelCheckpoint)
# 2. preempt-*.ckpt (preemption checkpoints)
# 3. model-*.ckpt (regular model checkpoints)
RESUME_ARGS=()
CKPT=$(find_latest_checkpoint "${CKPT_DIR}")
if [[ -n "${CKPT}" ]]; then
    echo "Resuming from: ${CKPT}"
    RESUME_ARGS+=("training.resume_from_checkpoint=${CKPT}")
else
    echo "No checkpoint found in ${CKPT_DIR}, starting fresh"
fi

# Run training in background so trap can handle SIGUSR1
set +e
srun --mem=0 python scripts/train.py "${RESUME_ARGS[@]}" "$@" &
wait $!
RC=$?
set -e

if [[ "${RC}" -ne 0 ]]; then
    if [[ "${DISABLE_REQUEUE}" -eq 1 ]]; then
        echo "Training failed with exit code ${RC}. Requeueing disabled."
        exit "${RC}"
    fi
    # "Requeue" is not automatic on crashes (e.g. NCCL timeouts). To make restarts robust,
    # we explicitly requeue the job a limited number of times. Experiment state and
    # checkpoints are already persisted under RUN_DIR.
    #
    # Note: We only run this once from the batch script (not per-rank). This is safe
    # even though `srun` ran multiple tasks.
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
            # Exit cleanly: job has been requeued, and we don't want a FAILED state.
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
