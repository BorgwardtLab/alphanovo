#!/bin/bash
# =============================================================================
# AlphaNovo Synthetic Training on MareNostrum 5
# =============================================================================
#
# Single-node training on 4x H100 64GB GPUs using Singularity container.
#
# Usage:
#   sbatch experiments/synthetic/train_mn5.sh
#   sbatch experiments/synthetic/train_mn5.sh training.max_epochs=50
#
# Resume from checkpoint:
#   sbatch experiments/synthetic/train_mn5.sh \
#     training.resume_from_checkpoint=/gpfs/projects/ehpc608/checkpoints/<job_id>/last.ckpt
#
# =============================================================================
#SBATCH --job-name=alphanovo_synthetic
#SBATCH --account=ehpc608
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --gpus=4
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/mn5/train_%j.out
#SBATCH --error=logs/mn5/train_%j.err

set -euo pipefail

# === Configuration ===
PROJECT_DIR="/gpfs/projects/ehpc608/alphanovo"
CONTAINER="/gpfs/projects/ehpc608/containers/alphanovo.sif"
DATA_PREFIX="/gpfs/projects/ehpc608/metaptcm"
CHECKPOINT_DIR="/gpfs/projects/ehpc608/checkpoints/${SLURM_JOB_ID}"
LOG_DIR="${PROJECT_DIR}/logs/mn5"

# === Pre-flight checks ===
echo "============================================"
echo "Job ${SLURM_JOB_ID} started on $(hostname) at $(date)"
echo "Nodes: ${SLURM_JOB_NODELIST}"
echo "GPUs: ${SLURM_GPUS:-unknown}"
echo "Container: ${CONTAINER}"
echo "Checkpoint dir: ${CHECKPOINT_DIR}"
echo "============================================"

if [[ ! -f "${CONTAINER}" ]]; then
    echo "ERROR: Container not found at ${CONTAINER}"
    exit 1
fi

if [[ ! -d "${DATA_PREFIX}/metaptcm_synthetic/training" ]]; then
    echo "ERROR: Training data not found at ${DATA_PREFIX}/metaptcm_synthetic/training"
    exit 1
fi

# Create output directories
mkdir -p "${LOG_DIR}"
mkdir -p "${CHECKPOINT_DIR}"

# === Load modules ===
module load singularity

# === NCCL configuration for InfiniBand ===
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0

# === Run training ===
srun singularity exec \
    --nv \
    --bind /gpfs:/gpfs \
    --bind "${PROJECT_DIR}:/opt/alphanovo" \
    --pwd /opt/alphanovo \
    --env WANDB_API_KEY="${WANDB_API_KEY:-}" \
    --env WANDB_MODE="${WANDB_MODE:-offline}" \
    --env NCCL_DEBUG="${NCCL_DEBUG}" \
    --env NCCL_IB_DISABLE="${NCCL_IB_DISABLE}" \
    "${CONTAINER}" \
    python scripts/train.py \
        +synthetic=synthetic_mn5 \
        training.checkpoint.model_save_folder_path="${CHECKPOINT_DIR}" \
        logs.prefix="${LOG_DIR}" \
        "$@"

echo "Job ${SLURM_JOB_ID} finished at $(date)"
