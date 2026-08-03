#!/bin/bash
#SBATCH --job-name=gtb1
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=1-35%8
#SBATCH --output=logs/gtb1_%A_%a.out
set -euo pipefail
ALLELE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" experiments/immunopeptidomics/hla_1/alleles_pxd6939_hla1.txt)
OUT_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/gt_allele_binders
uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders build \
    --allele "$ALLELE" --out-dir "$OUT_DIR"
