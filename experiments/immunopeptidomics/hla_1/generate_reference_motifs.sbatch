#!/bin/bash
#SBATCH --job-name=refmotif
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --array=1-35%8
#SBATCH --output=logs/refmotif_%A_%a.out

# Regenerate class-I reference motifs (MHC Motif Viewer method) for the PXD006939
# alleles, one allele per array task. Requires the shared 1M peptide pool built by
# the `sample` step. Run from the repo root:
#   sbatch experiments/immunopeptidomics/hla_1/generate_reference_motifs.sbatch
set -euo pipefail

ALLELE_LIST=experiments/immunopeptidomics/hla_1/reference_alleles_pxd6939.txt
POOL=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/reference_motifs/pool_9mer.pep
OUT_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/reference_generated

ALLELE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$ALLELE_LIST")
echo "task ${SLURM_ARRAY_TASK_ID}: allele ${ALLELE}"

uv run python -m experiments.immunopeptidomics.hla_1.generate_reference_motifs build \
    --allele "$ALLELE" \
    --pool "$POOL" \
    --out-dir "$OUT_DIR" \
    --jobs "${SLURM_CPUS_PER_TASK}" \
    --chunk-size 50000
