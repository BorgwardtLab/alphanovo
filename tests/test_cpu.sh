#!/bin/bash -l
#SBATCH --job-name="tests-cpu"
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --mem=48G
#SBATCH --output logs/slurm_logs/%j_%x.out
#SBATCH --error logs/slurm_logs/%j_%x.err

# CPU-only test run. GPU-marked tests skip themselves via their `torch.cuda.is_available()`
# guards; use `tests/test.sh` (2 GPUs) when distributed behaviour is what needs proving.
# Partition choice follows the cluster CoC: CPU-only work never runs on a GPU partition.

set -euo pipefail

export PYTHONHASHSEED=42
export PYTHONUNBUFFERED=1
# Each xdist worker imports torch, which otherwise grabs every core for its own thread pool
# and oversubscribes the node once multiplied by the worker count.
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

echo "$PWD"
hostname

# Tests that assert on SLURM auto-detection must not see this job's own environment.
# `tests/test.sh` clears the same set for the same reason.
unset SLURM_NTASKS
unset SLURM_PROCID
unset SLURM_LOCALID
unset SLURM_NODEID
unset SLURM_JOB_ID
unset SLURM_STEP_ID
date
source .venv/bin/activate

WORKERS="${PYTEST_WORKERS:-12}"
echo "running with ${WORKERS} xdist workers"

# `--dist=loadfile` keeps a module's tests on one worker, so per-file fixtures are built once
# instead of once per worker. `--durations` surfaces what to attack next.
pytest -q -n "${WORKERS}" --dist=loadfile --durations=25 "${@:-./tests/}"
