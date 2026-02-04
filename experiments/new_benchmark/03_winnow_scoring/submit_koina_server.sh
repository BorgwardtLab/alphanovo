#!/bin/bash
#SBATCH --job-name=koina_server
#SBATCH --partition=p.hpcl8
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/koina_server/logs/server_%j.out
#SBATCH --error=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/koina_server/logs/server_%j.err

set -e
KOINA_DIR="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/koina_server"
KOINA_IMAGE="${KOINA_DIR}/koina.sif"
SERVER_INFO="${KOINA_DIR}/server_info.txt"
MODEL_REPO="${KOINA_DIR}/repo"
MODEL_CACHE="${KOINA_DIR}/model_cache"

echo "=== Koina Server ===" && echo "Host: $(hostname), Job: ${SLURM_JOB_ID}"
mkdir -p "${MODEL_REPO}" "${MODEL_CACHE}"
rm -f "${MODEL_REPO}"/* 2>/dev/null || true

echo "KOINA_HOST=$(hostname)" > "${SERVER_INFO}"
echo "KOINA_PORT=8503" >> "${SERVER_INFO}"
echo "KOINA_URL=http://$(hostname):8503/v2/models" >> "${SERVER_INFO}"
cat "${SERVER_INFO}" && echo "Starting..."

# Load HCD models for comparison
export APPTAINERENV_MODEL_PATTERN="Prosit_2020_intensity_HCD"
apptainer run --nv --writable-tmpfs --bind "${MODEL_CACHE}:/root/.cache" --bind "${MODEL_REPO}:/models/repo" "${KOINA_IMAGE}"
