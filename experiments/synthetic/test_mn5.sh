#!/bin/bash
# =============================================================================
# AlphaNovo Smoke Test on MareNostrum 5
# =============================================================================
#
# Quick validation on acc_debug QoS (2h max, 1 job) to verify:
#   1. GPU detection inside Singularity container
#   2. Network access (wandb reachable?)
#   3. All Python imports work
#   4. Data files accessible
#   5. Training runs for 10 batches without errors
#
# Prerequisites:
#   module load singularity/3.11.5
#   ./containers/setup_mn5.sh
#
# Usage:
#   sbatch experiments/synthetic/test_mn5.sh
#
# =============================================================================
#SBATCH --job-name=alphanovo_test
#SBATCH --account=ehpc608
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:4
#SBATCH --time=01:00:00
#SBATCH --output=logs/mn5/test_%j.out
#SBATCH --error=logs/mn5/test_%j.err

set -euo pipefail

# SLURM copies the script to a temp dir, so use the submission directory
PROJECT_DIR="${SLURM_SUBMIT_DIR}"
CONTAINER="/gpfs/projects/ehpc608/containers/python-3.12.sif"
VENV_DIR="/gpfs/projects/ehpc608/alphanovo_venv"

mkdir -p "${PROJECT_DIR}/logs/mn5"

if [[ ! -f "${CONTAINER}" ]]; then
    echo "ERROR: Container not found at ${CONTAINER}"
    echo "Run: module load singularity/3.11.5 && ./containers/setup_mn5.sh"
    exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
    echo "ERROR: Venv not found at ${VENV_DIR}"
    echo "Run: module load singularity/3.11.5 && ./containers/setup_mn5.sh"
    exit 1
fi

module load singularity/3.11.5

# Singularity needs a writable temp directory for session mounts
export SINGULARITY_TMPDIR="/tmp/${USER}_singularity"
export TMPDIR="${SINGULARITY_TMPDIR}"
mkdir -p "${SINGULARITY_TMPDIR}"

# Helper to run a single diagnostic command (no srun — avoids 4x duplicate output)
run_check() {
    singularity exec \
        --nv \
        --bind /gpfs:/gpfs \
        --pwd "${PROJECT_DIR}" \
        "${CONTAINER}" \
        bash -c "source ${VENV_DIR}/bin/activate && $1"
}

# ---- Step 1: Environment ----
echo "=== Environment ==="
echo "Host: $(hostname)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
echo "Date: $(date)"
echo ""

# ---- Step 2: GPU Verification ----
echo "=== GPU Verification ==="
run_check "python -c \"
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA version: {torch.version.cuda}')
print(f'GPU count: {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)} ({props.total_memory / 1e9:.1f} GB)')
print(f'NCCL available: {torch.distributed.is_nccl_available()}')
\""
echo ""

# ---- Step 3: Network Verification ----
echo "=== Network Access ==="
run_check "python -c \"
import urllib.request
try:
    urllib.request.urlopen('https://api.wandb.ai/healthz', timeout=5)
    print('wandb API: REACHABLE')
except Exception as e:
    print(f'wandb API: UNREACHABLE ({e})')
    print('Use WANDB_MODE=offline for training jobs')
\""
echo ""

# ---- Step 4: Import Verification ----
echo "=== Import Verification ==="
run_check "python -c \"
import alphanovo
import lightning
import hydra
import submitit
import wandb
import comet_ml
print('All imports OK')
\""
echo ""

# ---- Step 5: Data Access ----
echo "=== Data Access ==="
run_check "python -c \"
from pathlib import Path
train_dir = Path('/gpfs/projects/ehpc608/metaptcm/metaptcm_synthetic/training')
val_file = Path('/gpfs/projects/ehpc608/metaptcm/metaptcm_synthetic/filtered_validation/validation.hdf')
train_files = sorted(train_dir.glob('*.hdf'))
print(f'Training files: {len(train_files)}')
for f in train_files[:5]:
    print(f'  {f.name} ({f.stat().st_size / 1e9:.2f} GB)')
if len(train_files) > 5:
    print(f'  ... and {len(train_files) - 5} more')
print(f'Validation file: {val_file.name} ({val_file.stat().st_size / 1e9:.2f} GB)' if val_file.exists() else 'Validation file: NOT FOUND')
\""
echo ""

# ---- Step 6: Smoke Test (1 epoch, 10 batches) ----
echo "=== Smoke Test: 1 Epoch, 10 Batches ==="
srun singularity exec \
    --nv \
    --bind /gpfs:/gpfs \
    --pwd "${PROJECT_DIR}" \
    --env WANDB_MODE=offline \
    "${CONTAINER}" \
    bash -c "
        source ${VENV_DIR}/bin/activate
        python scripts/train.py \
            +synthetic=synthetic_mn5 \
            training.max_epochs=1 \
            debug.limit_train_batches=10 \
            debug.limit_val_batches=5 \
            training.validate_before_training=false \
            logs.wandb.enable=false \
            logs.comet.enable=false \
            $*
    "

echo ""
echo "=== All tests passed ==="
echo ""
echo "You can now submit production jobs with:"
echo "  sbatch experiments/synthetic/train_mn5.sh"
