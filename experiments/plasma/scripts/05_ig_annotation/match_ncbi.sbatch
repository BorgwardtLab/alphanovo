#!/usr/bin/env bash
#SBATCH --job-name=plasma-ncbi-coverage
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=output/ncbi_coverage/logs/match-%j.log

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2

uv run --no-sync python experiments/plasma/scripts/05_ig_annotation/match_ncbi.py \
    --output-dir output/ncbi_coverage \
    --workers "$SLURM_CPUS_PER_TASK" \
    --chunk-size 10000
