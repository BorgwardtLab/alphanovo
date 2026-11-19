#!/usr/bin/env bash
#SBATCH --job-name=plasma_airr_matching
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --threads-per-core=2
#SBATCH --mem=64G
#SBATCH --time=06:00:00

set -euo pipefail

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ARROW_NUM_THREADS=1
uv run --no-sync python experiments/plasma/scripts/05_ig_annotation/match_and_number_airr.py match \
    --config-path "$1" --workers "${SLURM_CPUS_PER_TASK:?SLURM_CPUS_PER_TASK is required}"
