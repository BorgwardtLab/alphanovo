#!/bin/bash
# =============================================================================
# Set up AlphaNovo container + venv on MareNostrum 5
# =============================================================================
#
# This script:
#   1. Pulls a minimal Python 3.12 container (~150 MB vs ~15 GB for NGC)
#   2. Creates a virtual environment on GPFS using the container's Python
#   3. Installs all AlphaNovo dependencies (incl. PyTorch + CUDA) into the venv
#
# PyTorch pip wheels bundle their own CUDA runtime libraries, so the NGC
# container's CUDA toolkit is unnecessary. The host NVIDIA driver is accessed
# at runtime via `singularity exec --nv`.
#
# No Docker or root/fakeroot needed - runs entirely on the login node.
#
# Usage:
#   module load singularity/3.11.5
#   ./containers/setup_mn5.sh
#
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Where to store container and venv
CONTAINER_DIR="/gpfs/projects/ehpc608/containers"
CONTAINER="${CONTAINER_DIR}/python-3.12.sif"
VENV_DIR="/gpfs/projects/ehpc608/${USER}/alphanovo_venv"
UV_DIR="/gpfs/projects/ehpc608/${USER}/uv"

echo "=== AlphaNovo MN5 Setup ==="
echo "Project:   ${PROJECT_DIR}"
echo "Container: ${CONTAINER}"
echo "Venv:      ${VENV_DIR}"
echo ""

# Check singularity is available
if ! command -v singularity &>/dev/null; then
    echo "ERROR: singularity not found. Run: module load singularity/3.11.5"
    exit 1
fi

# Singularity needs a writable temp directory for session mounts.
# The default /scratch/tmp/singularity may be owned by another user.
export SINGULARITY_TMPDIR="/scratch/tmp/${USER}_singularity"
export TMPDIR="${SINGULARITY_TMPDIR}"
mkdir -p "${SINGULARITY_TMPDIR}"
mkdir -p "${CONTAINER_DIR}"

# ---- Step 1: Pull Python 3.12 container (full, with git/curl) ----
if [[ -f "${CONTAINER}" ]]; then
    echo "=== Container already exists, skipping pull ==="
else
    echo "=== Pulling Python 3.12 container (~350 MB) ==="
    # Use the full image (not slim) so git, curl, etc. are available inside
    singularity pull "${CONTAINER}" docker://python:3.12
fi

echo ""

# ---- Step 2: Create venv with container's Python ----
if [[ -d "${VENV_DIR}" ]]; then
    echo "=== Venv already exists at ${VENV_DIR}, skipping creation ==="
    echo "    To rebuild: rm -rf ${VENV_DIR} && re-run this script"
else
    echo "=== Creating venv at ${VENV_DIR} ==="
    singularity exec --bind /gpfs:/gpfs "${CONTAINER}" python -m venv "${VENV_DIR}"
fi

echo ""

# ---- Step 3: Install dependencies into the venv ----
# The venv's python symlinks to /usr/local/bin/python (inside the container),
# so we must run the install inside the container. We bind-mount the host's
# uv (static binary) and git into the container.
echo "=== Installing AlphaNovo dependencies ==="
echo "    This installs PyTorch 2.10.x with bundled CUDA 12.6 runtime."
echo "    May take 5-10 minutes..."

# Install uv into a shared directory on GPFS
if [[ ! -f "${UV_DIR}/uv" ]]; then
    echo "    Installing uv..."
    mkdir -p "${UV_DIR}"
    singularity exec \
        --bind /gpfs:/gpfs \
        "${CONTAINER}" \
        bash -c "curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=${UV_DIR} sh"
fi

singularity exec \
    --bind /gpfs:/gpfs \
    --bind "${PROJECT_DIR}:${PROJECT_DIR}" \
    --pwd "${PROJECT_DIR}" \
    "${CONTAINER}" \
    bash -c "
        export PATH=${UV_DIR}:\$PATH
        export VIRTUAL_ENV=${VENV_DIR}
        uv sync --no-cache --active --extra dev
    "

echo ""

# ---- Step 4: Verify installation ----
echo "=== Verifying installation ==="
singularity exec \
    --bind /gpfs:/gpfs \
    --bind "${PROJECT_DIR}:${PROJECT_DIR}" \
    "${CONTAINER}" \
    bash -c "
        source ${VENV_DIR}/bin/activate
        python -c '
import torch
import lightning
import alphanovo
print(f\"PyTorch:   {torch.__version__}\")
print(f\"Lightning: {lightning.__version__}\")
print(f\"CUDA:      {torch.version.cuda}\")
print(f\"AlphaNovo: OK\")
'
    "

echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Run smoke test:  sbatch experiments/mn5/train_multinode.sh +mn5=smoke"
echo "  2. Run training:    sbatch experiments/mn5/train_multinode.sh +mn5=multinode"
