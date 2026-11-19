#!/usr/bin/env bash
#SBATCH --job-name=plasma_peptide_projections
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --threads-per-core=2
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail

CONFIG=$1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ARROW_NUM_THREADS=1
uv run --no-sync python experiments/plasma/scripts/04_peptide_provenance/assign_canonical.py \
    --config-path "$CONFIG" --workers "${SLURM_CPUS_PER_TASK:?SLURM_CPUS_PER_TASK is required}"
