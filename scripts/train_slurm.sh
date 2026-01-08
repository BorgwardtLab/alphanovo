#!/usr/bin/env bash
# Simple SLURM training script
# Usage: sbatch [sbatch-options] scripts/train_slurm.sh [hydra-overrides...]
#
# Example:
#   sbatch --gres=gpu:h100:4 --ntasks=4 scripts/train_slurm.sh data=mydata training.max_epochs=10

set -euo pipefail

# Users to share run directory with
SHARE_WITH_USERS="phih mleb"

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
source .venv/bin/activate

echo "========================================="
echo "Job: ${SLURM_JOB_NAME:-train} (ID: ${SLURM_JOB_ID})"
echo "Node: ${SLURMD_NODENAME:-local}, GPUs: ${SLURM_GPUS_ON_NODE:-1}"
echo "Started: $(date)"
echo "========================================="

# Setup run directory and checkpoint path
RUN_DIR="${PROJECT_DIR}/logs/${USER}/${SLURM_JOB_NAME:-train}/${SLURM_JOB_ID}"
CKPT_DIR="${RUN_DIR}/checkpoints"
mkdir -p "${CKPT_DIR}"

# Set ACL permissions (best-effort, don't fail if ACLs unsupported or user doesn't exist)
for user in ${SHARE_WITH_USERS}; do
    setfacl -R -m "u:${user}:rwx" "${RUN_DIR}" 2>/dev/null || true
done

# Find latest checkpoint for auto-resume
RESUME_ARG=""
CKPT=$(ls -1t "${CKPT_DIR}"/last*.ckpt 2>/dev/null | head -n1 || true)
if [[ -n "${CKPT}" ]]; then
    echo "Resuming from: ${CKPT}"
    RESUME_ARG="training.resume_from_checkpoint=${CKPT}"
fi

# Run training
srun --mem=0 python scripts/train.py ${RESUME_ARG} "$@"

echo "Completed: $(date)"
