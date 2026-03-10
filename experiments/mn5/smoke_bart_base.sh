#!/bin/bash
# =============================================================================
# Smoke test for BART-base: 1 node, 4 GPUs, ~5 min
# =============================================================================
#SBATCH --job-name=smoke_bart
#SBATCH --account=ehpc608
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:4
#SBATCH --time=00:20:00
#SBATCH --output=logs/mn5/smoke_bart_%j.out
#SBATCH --error=logs/mn5/smoke_bart_%j.err

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
CONTAINER="/gpfs/projects/ehpc608/containers/python-3.12.sif"
VENV_DIR="/gpfs/projects/ehpc608/${USER}/alphanovo_venv"
LOG_DIR="/gpfs/projects/ehpc608/${USER}/logs/mn5"
CHECKPOINT_DIR="${LOG_DIR}/${SLURM_JOB_ID}/checkpoints"

echo "Smoke test ${SLURM_JOB_ID} started on $(hostname) at $(date)"

mkdir -p "${LOG_DIR}"
mkdir -p "${CHECKPOINT_DIR}"

module load singularity/3.11.5

export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0

srun singularity exec \
    --nv \
    --bind /gpfs:/gpfs \
    --pwd "${PROJECT_DIR}" \
    --env SINGULARITY_TMPDIR="/tmp/${USER}_singularity" \
    --env TMPDIR="/tmp/${USER}_singularity" \
    --env WANDB_MODE=disabled \
    --env NCCL_DEBUG="${NCCL_DEBUG}" \
    --env NCCL_IB_DISABLE="${NCCL_IB_DISABLE}" \
    "${CONTAINER}" \
    bash -c "
        mkdir -p /tmp/${USER}_singularity
        source ${VENV_DIR}/bin/activate
        python scripts/train.py \
            +mn5=bart_base \
            compute.num_nodes=1 \
            data.limit_loaded_files=5 \
            training.max_epochs=1 \
            training.max_steps=20 \
            training.warmup_iters=5 \
            training.checkpoint.model_save_folder_path=${CHECKPOINT_DIR} \
            logs.prefix=${LOG_DIR} \
            logs.wandb.name=smoke_test \
            logs.stonks.enable=false
    "

echo "Smoke test ${SLURM_JOB_ID} finished at $(date)"
