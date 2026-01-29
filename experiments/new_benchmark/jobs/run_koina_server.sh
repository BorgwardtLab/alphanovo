#!/bin/bash
#SBATCH --job-name=koina_server
#SBATCH --output=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/logs/koina_server_%j.out
#SBATCH --error=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/logs/koina_server_%j.err
#SBATCH --partition=p.hpcl94g
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00

# Run Koina server using Apptainer
# This script starts a local Koina instance for Prosit predictions
# Only loads the models needed for Winnow: Prosit_2020_intensity_HCD and Prosit_2019_irt
# Models are pre-downloaded to sandbox/models directory for persistence

PROSIT_DIR="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/prosit"
KOINA_SIF="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/prosit/koina.sif"
MODELS_DIR="$PROSIT_DIR/koina_sandbox/models"

mkdir -p "$PROSIT_DIR/logs"

echo "Starting Koina server on $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "GPU: $CUDA_VISIBLE_DEVICES"

# Get the node's hostname for client connection
NODE_HOSTNAME=$(hostname -f)
echo "Connect to Koina at: grpc://${NODE_HOSTNAME}:8500"
echo "REST API at: http://${NODE_HOSTNAME}:8501"

# Write connection info to a file for other jobs to use
echo "${NODE_HOSTNAME}" > "$PROSIT_DIR/koina_host.txt"
echo "8500" > "$PROSIT_DIR/koina_port.txt"

# Run the Koina container
# --nv enables NVIDIA GPU support
# --writable-tmpfs allows writes to container filesystem (for repo symlinks)
# --bind mounts the pre-downloaded models directory
# MODEL_PATTERN uses glob pattern to select needed models:
#   Prosit_20??_i* matches both Prosit_2020_intensity_HCD and Prosit_2019_irt
apptainer run --nv \
    --writable-tmpfs \
    --bind "$MODELS_DIR:/models" \
    --env MODEL_PATTERN="Prosit_20??_i*" \
    "$KOINA_SIF"
