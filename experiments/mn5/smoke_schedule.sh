#!/bin/bash
# =============================================================================
# Smoke test: verify step-based and epoch-based training modes
# =============================================================================
#
# Runs two short training runs on 1 node / 2 GPUs:
#   1. max_epochs=-1, max_steps=20  (step-based)
#   2. max_epochs=1,  max_steps=-1  (epoch-based)
#
# Usage:
#   sbatch experiments/mn5/smoke_schedule.sh
#
# =============================================================================
#SBATCH --job-name=smoke_sched
#SBATCH --account=ehpc608
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:2
#SBATCH --time=00:30:00
#SBATCH --output=logs/mn5/smoke_sched_%j.out
#SBATCH --error=logs/mn5/smoke_sched_%j.err

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
CONTAINER="/gpfs/projects/ehpc608/containers/python-3.12.sif"
VENV_DIR="/gpfs/projects/ehpc608/${USER}/alphanovo_venv"
LOG_DIR="/gpfs/projects/ehpc608/${USER}/logs/mn5"
CHECKPOINT_DIR="${LOG_DIR}/${SLURM_JOB_ID}/checkpoints"

module load singularity/3.11.5

mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}"

echo "============================================"
echo "Smoke schedule test ${SLURM_JOB_ID} on $(hostname) at $(date)"
echo "============================================"

run_training() {
    local label="$1"
    shift
    echo ""
    echo ">>> Test: ${label}"
    echo ">>> Args: $*"
    echo ""
    srun singularity exec \
        --nv \
        --bind /gpfs:/gpfs \
        --pwd "${PROJECT_DIR}" \
        --env SINGULARITY_TMPDIR="/tmp/${USER}_singularity" \
        --env TMPDIR="/tmp/${USER}_singularity" \
        --env WANDB_MODE=offline \
        --env NCCL_DEBUG=WARN \
        "${CONTAINER}" \
        bash -c "
            mkdir -p /tmp/${USER}_singularity
            source ${VENV_DIR}/bin/activate
            python scripts/train.py \
                +mn5=bart_base \
                compute.devices=2 \
                compute.num_nodes=1 \
                training.checkpoint.model_save_folder_path=${CHECKPOINT_DIR}/${label} \
                logs.prefix=${LOG_DIR} \
                logs.wandb.enable=false \
                logs.stonks.enable=true \
                debug.enable=true \
                debug.limit_val_batches=5 \
                training.validate_before_training=false \
                \$*
        "
    echo ">>> ${label}: PASSED"
}

# Test 1: step-based (max_epochs=-1, max_steps=20)
run_training "step_based" \
    training.max_epochs=-1 \
    training.max_steps=20 \
    training.warmup_iters=5

# Test 2: epoch-based (max_epochs=1, max_steps=-1)
run_training "epoch_based" \
    training.max_epochs=1 \
    training.max_steps=-1 \
    training.warmup_iters=5 \
    debug.limit_train_batches=20

# Test 3: validate_before_training (matches real bart_base run)
run_training "validate_before" \
    training.max_epochs=-1 \
    training.max_steps=50 \
    training.warmup_iters=5 \
    training.validate_before_training=true \
    debug.limit_train_batches=50 \
    logs.wandb.enable=true

echo ""
echo "============================================"
echo "All schedule smoke tests PASSED at $(date)"
echo "============================================"
