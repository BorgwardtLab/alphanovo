#!/bin/bash
# =============================================================================
# Build AlphaNovo Singularity container from Dockerfile
# =============================================================================
#
# This script builds a Docker image and converts it to a Singularity .sif file.
# Run on a machine with both Docker and Singularity installed (e.g., MPIB
# workstation), NOT on MN5 login nodes.
#
# Usage:
#   ./containers/build_sif.sh
#
# After building, transfer to MareNostrum 5:
#   rsync -avP containers/alphanovo.sif mn5:/gpfs/projects/ehpc608/containers/
#
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_NAME="alphanovo:latest"
SIF_PATH="${SCRIPT_DIR}/alphanovo.sif"

cd "${PROJECT_DIR}"

echo "=== Building Docker image ==="
docker build -t "${IMAGE_NAME}" -f containers/Dockerfile .

echo "=== Converting to Singularity .sif ==="
singularity build "${SIF_PATH}" "docker-daemon://${IMAGE_NAME}"

echo "=== Done ==="
echo "Container: ${SIF_PATH}"
echo ""
echo "Transfer to MN5:"
echo "  rsync -avP ${SIF_PATH} mn5:/gpfs/projects/ehpc608/containers/"
