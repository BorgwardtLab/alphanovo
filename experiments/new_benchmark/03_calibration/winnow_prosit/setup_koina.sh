#!/bin/bash
# Setup local Koina server using Apptainer/Singularity
#
# This script pulls the Koina container and converts it to SIF format.
# Run once before submitting jobs.

set -e

KOINA_DIR="${KOINA_DIR:-/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/shared/koina_server}"
KOINA_IMAGE="${KOINA_DIR}/koina.sif"

echo "=== Setting up local Koina server ==="
echo "Directory: ${KOINA_DIR}"

# Create directory
mkdir -p "${KOINA_DIR}"
cd "${KOINA_DIR}"

# Set cache directories to avoid filling up home
export APPTAINER_CACHEDIR="${KOINA_DIR}/cache"
export APPTAINER_TMPDIR="${KOINA_DIR}/tmp"
mkdir -p "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}"

if [ -f "${KOINA_IMAGE}" ]; then
    echo "Koina image already exists: ${KOINA_IMAGE}"
    echo "Delete it to re-pull: rm ${KOINA_IMAGE}"
else
    echo "Pulling Koina Docker image (this may take 10-15 minutes)..."
    apptainer pull "${KOINA_IMAGE}" docker://ghcr.io/wilhelm-lab/koina:latest
fi

echo ""
echo "=== Setup complete ==="
echo "Image: ${KOINA_IMAGE}"
echo ""
echo "To run the server on a GPU node, submit:"
echo "  sbatch submit_koina_server.sh"
