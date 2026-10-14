#!/bin/bash
#SBATCH --job-name=instanovo-recovery-cpu
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00

set -euo pipefail
source_dir=${1:?frozen package snapshot root required}
environment_dir=${2:?environment directory required}
data_root=${3:?read-only MetaPTCM source required}
output_dir=${4:?fresh recovery verification output required}
cd "$source_dir"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify
"$environment_dir/bin/python" -m pytest -q -o addopts='' \
    experiments/instanovo_metaptcm/tests \
    tests/unit/test_instanovo_metaptcm_conversion.py
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.verify_conversion_recovery \
    --source-root "$data_root" --output-dir "$output_dir" --workers 8
