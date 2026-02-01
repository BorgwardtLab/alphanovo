#!/usr/bin/env bash
# SLURM training wrapper.
#
# Usage:
#   sbatch [sbatch-options] scripts/train_slurm.sh [hydra-overrides...]
#
# Examples:
#   sbatch --gres=gpu:h100:4 --ntasks=4 scripts/train_slurm.sh data=mydata
#   sbatch --gres=gpu:2 --ntasks=2 scripts/train_slurm.sh training.max_epochs=50
#
# Signal Handling:
#   - SIGUSR1 (preemption): Lightning saves checkpoint + requeues automatically
#   - SIGTERM (hardware failure): Translated to SIGUSR1 by this script
#
# Checkpoint Resumption:
#   Python auto-discovers checkpoints. Control via training.resume_from_checkpoint:
#   - null/auto: Auto-discover latest checkpoint
#   - /path:     Use specific checkpoint
#   - none:      Start fresh

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

echo "========================================="
echo "Job: ${SLURM_JOB_NAME:-train} (ID: ${SLURM_JOB_ID:-local})"
echo "Node: ${SLURMD_NODENAME:-local}, GPUs: ${SLURM_GPUS_ON_NODE:-1}"
echo "Started: $(date)"
echo "========================================="

# Run training
set +e
srun --mem=0 --cpu-bind=none python scripts/train.py "$@" &
SRUN_PID=$!

# Translate SIGTERM (hardware failure) to SIGUSR1 for Lightning's graceful shutdown
trap 'echo "SIGTERM received, forwarding as SIGUSR1..."; kill -USR1 "${SRUN_PID}" 2>/dev/null; sleep 30; exit 0' TERM

wait "${SRUN_PID}"
RC=$?
trap - TERM
set -e

if [[ "${RC}" -ne 0 ]]; then
    echo "Training exited with code ${RC}"
fi

echo "Completed: $(date)"
exit "${RC}"
