#!/bin/bash
#SBATCH --job-name=koina_server
#SBATCH --partition=p.hpcl8
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/shared/koina_server/logs/server_%j.out
#SBATCH --error=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/shared/koina_server/logs/server_%j.err

set -e
KOINA_DIR="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/shared/koina_server"
KOINA_IMAGE="${KOINA_DIR}/koina_sandbox"
SERVER_INFO="${KOINA_DIR}/server_info.txt"
MODEL_REPO="${KOINA_DIR}/repo"
MODEL_CACHE="${KOINA_DIR}/model_cache"
KOINA_TMP="${KOINA_DIR}/tmp"
OVERLAY="${KOINA_DIR}/overlay.img"

# Redirect Apptainer temp to GPFS (avoids /tmp exhaustion on compute nodes)
export APPTAINER_TMPDIR="${KOINA_TMP}"
export TMPDIR="${KOINA_TMP}"

echo "=== Koina Server ===" && echo "Host: $(hostname), Job: ${SLURM_JOB_ID}"
mkdir -p "${MODEL_REPO}" "${MODEL_CACHE}" "${KOINA_TMP}"
rm -f "${MODEL_REPO}"/* 2>/dev/null || true

echo "KOINA_HOST=$(hostname)" > "${SERVER_INFO}"
echo "KOINA_PORT=8503" >> "${SERVER_INFO}"
echo "KOINA_URL=http://$(hostname):8503/v2/models" >> "${SERVER_INFO}"
cat "${SERVER_INFO}" && echo "Starting..."

# Load HCD models for MS2 scoring and Prosit_2019_irt for iRT predictions
# MODEL_PATTERN uses glob syntax (not regex): Prosit_20??_i* matches both
# Prosit_2020_intensity_HCD and Prosit_2019_irt (plus their dependencies)
# Use writable sandbox on GPFS to avoid /tmp and tmpfs overlay exhaustion.
# The container's start.py downloads models into /models/<model>/1/ via symlinks
# in /models/repo/, so the entire /models tree must be writable on disk.
apptainer run --nv --writable \
    --env MODEL_PATTERN="Prosit_20??_i*" \
    --bind "${MODEL_CACHE}:/root/.cache" \
    "${KOINA_IMAGE}"
