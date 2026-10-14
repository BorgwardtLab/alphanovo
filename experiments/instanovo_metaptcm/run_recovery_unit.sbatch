#!/bin/bash
#SBATCH --job-name=instanovo-recovery-unit
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00

set -euo pipefail
source_dir=${1:?frozen package snapshot root required}
environment_dir=${2:?environment directory required}
cd "$source_dir"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify
"$environment_dir/bin/python" -m pytest -q -o addopts='' \
    experiments/instanovo_metaptcm/tests \
    tests/unit/test_instanovo_metaptcm_conversion.py
