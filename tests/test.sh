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
# Portable across SLURM clusters: the directives above describe the job shape only. No
# partition, account or QoS is named, because those are what differ per site -- pass them as
# sbatch flags (`SBATCH_ARGS` in the Makefile), which override any `#SBATCH` line here.
# Sizing is a default, not a requirement: the GPU tests gate on device count and skip
# themselves, so a site that grants fewer GPUs still gets a valid, narrower run.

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
# Explicit, not discovered: a wrong interpreter here silently tests the wrong environment.
VENV_DIR="${VENV_DIR:-.venv}"
if [ ! -f "$VENV_DIR/bin/activate" ]; then
    echo "No virtualenv at $VENV_DIR. Run 'uv sync --extra dev', or set VENV_DIR to one." >&2
    exit 1
fi
source "$VENV_DIR/bin/activate"

CHECKPOINT_PATH_TINY="tests/test_data/tiny_alphanovo.ckpt"
if [ ! -f "$CHECKPOINT_PATH_TINY" ]; then
    echo "Tiny checkpoint not found. Downloading..."
    mkdir -p tests/test_data
    curl -L -o "$CHECKPOINT_PATH_TINY" "https://datashare.biochem.mpg.de/s/XTHqMJwkm7QknbR/download"
    echo "Download complete."
else
    echo "Tiny checkpoint already exists. Skipping download."
fi

# Two lanes: the parallel bulk, then the `ddp`-marked tests serially, because their
# launcher re-executes this argv and so cannot carry `-n` (see integration/test_alphanovo.py).
# The xdist flags are passed here rather than inherited from `addopts`, which carries no
# parallelism so that focused runs stay single-process.
# Paths are named explicitly to override `testpaths` and pick up the doctests, which were
# therefore never exercised on the cluster before.
status=0
PYTHONUNBUFFERED=1 pytest --durations=25 -n auto --maxprocesses 8 --dist loadfile ./tests/ ./alphanovo/ || status=$?

echo "=== DDP lane (serial) ==="
PYTHONUNBUFFERED=1 pytest --durations=25 -n 0 -m ddp ./tests/ || status=$?

exit "$status"
