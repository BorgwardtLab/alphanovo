#!/bin/bash -l
#SBATCH --job-name="tests"
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00
#SBATCH --mem=48G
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

CHECKPOINT_PATH_TINY="tests/test_data/tiny_alphanovo.ckpt"
if [ ! -f "$CHECKPOINT_PATH_TINY" ]; then
    echo "Tiny checkpoint not found. Downloading..."
    mkdir -p tests/test_data
    curl -L -o "$CHECKPOINT_PATH_TINY" "https://datashare.biochem.mpg.de/s/XTHqMJwkm7QknbR/download"
    echo "Download complete."
else
    echo "Tiny checkpoint already exists. Skipping download."
fi

# The suite runs in two lanes because Lightning's DDP tests are incompatible with
# xdist: their launcher starts rank 1 by re-executing this process's argv, so under
# `-n` each child would spawn its own worker farm.
#
# Lane 1 is everything else, parallel (worker count and distribution mode come from
# pyproject.toml). `./alphanovo/` is passed explicitly so the docstring examples run
# here too -- naming paths on the command line overrides `testpaths`, which is why
# they were previously never exercised on the cluster.
status=0
PYTHONUNBUFFERED=1 pytest --durations=25 ./tests/ ./alphanovo/ || status=$?

# Lane 2 is the DDP tests alone, serial. The rank-1 child re-executes this narrow
# command, so it only collects these tests rather than the whole suite.
echo "=== DDP lane (serial) ==="
PYTHONUNBUFFERED=1 pytest --durations=25 -n 0 -m ddp ./tests/ || status=$?

exit "$status"
