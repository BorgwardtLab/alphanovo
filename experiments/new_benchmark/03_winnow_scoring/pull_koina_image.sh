#!/bin/bash
#SBATCH --job-name=pull_koina
#SBATCH --partition=p.hpcl8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/koina_server/logs/pull_koina_%j.out
#SBATCH --error=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/koina_server/logs/pull_koina_%j.err

set -e

KOINA_DIR="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/koina_server"
KOINA_IMAGE="${KOINA_DIR}/koina.sif"

echo "=== Pulling Koina Container ==="
echo "Date: $(date)"

cd "${KOINA_DIR}"

export APPTAINER_CACHEDIR="${KOINA_DIR}/cache"
export APPTAINER_TMPDIR="${KOINA_DIR}/tmp"
mkdir -p "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}"

if [ -f "${KOINA_IMAGE}" ]; then
    echo "Image already exists"
    ls -lh "${KOINA_IMAGE}"
else
    echo "Pulling ghcr.io/wilhelm-lab/koina:latest..."
    apptainer pull "${KOINA_IMAGE}" docker://ghcr.io/wilhelm-lab/koina:latest
fi

echo "=== Complete ==="
ls -lh "${KOINA_IMAGE}"
