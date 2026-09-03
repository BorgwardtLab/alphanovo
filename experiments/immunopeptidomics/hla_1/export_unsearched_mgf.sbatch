#!/bin/bash
#SBATCH --job-name=unsrchmgf
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=1-20%8
#SBATCH --output=logs/unsrchmgf_%A_%a.out

# MGFs for the 20 raw files that were never searched (CD165 loading series, UWB1289 ctrl/IFN-gamma, JY LC1).
# AlphaNovo was run on all 51 HDFs; the external models only ever saw the 31 searched ones, so their input
# coverage is 30% short of ours. These have no ground truth at all, hence ALL spectra are exported (no
# complement to take) and hence they can never enter a recall, precision or beyond-the-search number.
#
#   sbatch experiments/immunopeptidomics/hla_1/export_unsearched_mgf.sbatch
set -euo pipefail

BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
RAWBASE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$BENCH/unsearched_rawbases.txt")
echo "task ${SLURM_ARRAY_TASK_ID}: ${RAWBASE}"
# No third argument => hdf_to_mgf exports every spectrum.
uv run python experiments/immunopeptidomics/shared/hdf_to_mgf.py \
    "$BENCH/hdf/$RAWBASE.hdf" "$BENCH/mgf_unsearched/$RAWBASE.mgf"
