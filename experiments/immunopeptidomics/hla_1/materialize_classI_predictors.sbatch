#!/bin/bash
#SBATCH --job-name=cls1mat
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=1-11%11
#SBATCH --output=logs/cls1mat_%A_%a.out

# Class-I NetMHCpan materialization, one array task per sample (chunk-parallel across cores).
#   sbatch experiments/immunopeptidomics/hla_1/materialize_classI_predictors.sbatch
set -euo pipefail

SAMPLE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" experiments/immunopeptidomics/hla_1/samples_pxd6939_hla1.txt)
OUT_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/classI_pred
echo "task ${SLURM_ARRAY_TASK_ID}: sample ${SAMPLE}"

uv run python -m experiments.immunopeptidomics.hla_1.materialize_classI_predictors build \
    --sample "$SAMPLE" --out-dir "$OUT_DIR" --jobs "${SLURM_CPUS_PER_TASK}" --chunk-size 5000
