#!/bin/bash -l
#SBATCH --job-name="tests"
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00
#SBATCH --mem-per-gpu=10G
#SBATCH --output logs/slurm_logs/%x_%j.log

# Reproducibility settings for multi-GPU determinism
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=42

echo $PWD
hostname; date
echo $CUDA_VISIBLE_DEVICES
source .venv/bin/activate

# Download checkpoint if it doesn't exist
CHECKPOINT_PATH="tests/test_data/alphanovo_checkpoint.ckpt"
CHECKPOINT_PATH_TINY="tests/test_data/tiny_alphanovo.ckpt"
if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "Checkpoint file not found. Downloading..."
    mkdir -p tests/test_data
    curl -L -o "$CHECKPOINT_PATH" "https://datashare.biochem.mpg.de/s/DzFAqqCo28q5k9D/download"
    curl -L -o "$CHECKPOINT_PATH_TINY" "https://datashare.biochem.mpg.de/s/XTHqMJwkm7QknbR/download"
    echo "Download complete."
else
    echo "Checkpoint file already exists. Skipping download."
fi

srun pytest -sv --no-skip ./tests/
