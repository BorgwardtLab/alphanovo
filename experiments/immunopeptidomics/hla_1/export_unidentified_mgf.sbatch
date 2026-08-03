#!/bin/bash
#SBATCH --job-name=unidmgf
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=1-31%8
#SBATCH --output=logs/unidmgf_%A_%a.out

# One MGF of unidentified spectra per searched raw file, for external de novo inference.
#   sbatch experiments/immunopeptidomics/hla_1/export_unidentified_mgf.sbatch
set -euo pipefail

BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
RAWBASE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$BENCH/gt_rawbases.txt")
echo "task ${SLURM_ARRAY_TASK_ID}: ${RAWBASE}"
uv run python -m experiments.immunopeptidomics.hla_1.export_unidentified_mgf --hdf "$BENCH/hdf/$RAWBASE.hdf"
