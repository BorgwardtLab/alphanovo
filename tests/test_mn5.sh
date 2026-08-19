#!/bin/bash
# =============================================================================
# Run test suite on MareNostrum 5 via Singularity
# =============================================================================
#
# Uses the same container and venv as the training scripts.
# Requests 2 GPUs on a single node for multi-GPU test coverage.
#
# Prerequisites:
#   module load singularity/3.11.5
#   ./containers/setup_mn5.sh
#
# Usage:
#   sbatch tests/test_mn5.sh
#
# =============================================================================
#SBATCH --job-name=alphanovo_test
#SBATCH --account=ehpc608
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00
#SBATCH --output=logs/mn5/test_%j.out
#SBATCH --error=logs/mn5/test_%j.err

set -euo pipefail

# === Configuration ===
PROJECT_DIR="${SLURM_SUBMIT_DIR}"
CONTAINER="/gpfs/projects/ehpc608/containers/python-3.12.sif"
VENV_DIR="/gpfs/projects/ehpc608/${USER}/alphanovo_venv"

# === Pre-flight checks ===
echo "============================================"
echo "Job ${SLURM_JOB_ID} started on $(hostname) at $(date)"
echo "Container: ${CONTAINER}"
echo "Venv: ${VENV_DIR}"
echo "============================================"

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

mkdir -p logs/mn5

# === Download checkpoints (login nodes have internet, compute nodes may not) ===
CHECKPOINT_PATH_TINY="${PROJECT_DIR}/tests/test_data/tiny_alphanovo.ckpt"
if [[ ! -f "${CHECKPOINT_PATH_TINY}" ]]; then
    echo "Tiny checkpoint not found. Downloading..."
    mkdir -p "${PROJECT_DIR}/tests/test_data"
    curl -L -o "${CHECKPOINT_PATH_TINY}" 'https://datashare.biochem.mpg.de/s/XTHqMJwkm7QknbR/download'
    echo "Download complete."
else
    echo "Tiny checkpoint already exists. Skipping download."
fi

# === Load modules ===
module load singularity/3.11.5

# === Run tests inside container ===
singularity exec \
    --nv \
    --bind /gpfs:/gpfs \
    --pwd "${PROJECT_DIR}" \
    --env SINGULARITY_TMPDIR="/tmp/${USER}_singularity" \
    --env TMPDIR="/tmp/${USER}_singularity" \
    --env CUBLAS_WORKSPACE_CONFIG=":4096:8" \
    --env PYTHONHASHSEED="42" \
    --env DDP_TIMEOUT_SECONDS="300" \
    "${CONTAINER}" \
    bash -c "
        set -euo pipefail
        mkdir -p /tmp/${USER}_singularity

        # Clear SLURM variables so Lightning doesn't auto-detect DDP.
        # TODO: Replace with proper teardown_distributed() logic once #221
        # and #213 are merged, so tests can run under SLURM without this
        # workaround.
        unset SLURM_NTASKS
        unset SLURM_PROCID
        unset SLURM_LOCALID
        unset SLURM_NODEID
        unset SLURM_JOB_ID
        unset SLURM_STEP_ID

        source ${VENV_DIR}/bin/activate

        echo \$PWD
        hostname; date
        echo \"CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-unset}\"

        # Two lanes: the parallel bulk, then the DDP tests serially. Lightning's DDP
        # launcher re-executes this argv for rank 1, so it must not carry \`-n\`.
        PYTHONUNBUFFERED=1 python -m pytest --durations=25 ./tests/ ./alphanovo/
        PYTHONUNBUFFERED=1 python -m pytest --durations=25 -n 0 -m ddp ./tests/
    "

echo "Job finished at $(date)"
