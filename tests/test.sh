#!/bin/bash -l
#SBATCH --job-name="tests"
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:h200:2
#SBATCH --time=01:00:00
#SBATCH --mem-per-gpu=243G
#SBATCH --output logs/slurm_logs/%x_%j.log

# Reproducibility settings for multi-GPU determinism
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=42

echo $PWD
hostname; date
echo $CUDA_VISIBLE_DEVICES
source .venv/bin/activate
srun pytest -sv --no-skip ./tests/
