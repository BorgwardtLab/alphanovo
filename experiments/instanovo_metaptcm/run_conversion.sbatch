#!/bin/bash
#SBATCH --job-name=instanovo-convert
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:20:00

set -euo pipefail
source_dir=${1:?frozen source directory required}
environment_dir=${2:?environment directory required}
output_dir=${3:?converted data directory required}
data_root=${4:?MetaPTCM source root required}
cd "$source_dir"
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
workers=$("$environment_dir/bin/python" -c 'import os; print(min(37, len(os.sched_getaffinity(0))))')
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.local_only \
    "$source_dir/experiments/instanovo_metaptcm/convert_data.py" \
    --source-root "$data_root" --output-dir "$output_dir" \
    --source-split train_peptdeep_bootstrap_5 \
    --shard-count 32 --rows-per-shard 8192 \
    --validation-rows-per-shard 1024 --workers "$workers" --seed 42
