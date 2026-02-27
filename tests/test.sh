#!/bin/bash -l
#SBATCH --job-name="tests"
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00
#SBATCH --mem=20G
#SBATCH --output logs/slurm_logs/%j_%x.out
#SBATCH --error logs/slurm_logs/%j_%x.err

# Reproducibility settings for multi-GPU determinism
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=42

# Fail faster on distributed deadlocks/timeouts (seconds). The training code and
# some distributed tests read this env var and set the process-group timeout.
export DDP_TIMEOUT_SECONDS=30

unset SLURM_NTASKS
unset SLURM_PROCID
unset SLURM_LOCALID
unset SLURM_NODEID
unset SLURM_JOB_ID
unset SLURM_STEP_ID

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

# --run-integration enables SLURM signal handling tests that spawn subprocesses
PYTHONUNBUFFERED=1 pytest -sv --capture=no --durations=0 --run-integration ./tests/
