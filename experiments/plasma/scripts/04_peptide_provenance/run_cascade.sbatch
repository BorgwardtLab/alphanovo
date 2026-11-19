#!/usr/bin/env bash
#SBATCH --job-name=plasma_provenance_cascade
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --threads-per-core=2
#SBATCH --mem=96G
#SBATCH --time=12:00:00

set -euo pipefail

CONFIG=$1
SCRATCH_DIR=$(uv run --no-sync python -c \
    'import sys; from omegaconf import OmegaConf; print(OmegaConf.load(sys.argv[1]).provenance.scratch_dir)' "$CONFIG")
mkdir -p "$SCRATCH_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ARROW_NUM_THREADS=1
uv run --no-sync python experiments/plasma/scripts/04_peptide_provenance/run_cascade.py --config-path "$CONFIG"
