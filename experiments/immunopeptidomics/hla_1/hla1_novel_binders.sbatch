#!/bin/bash
#SBATCH --job-name=nvb1
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --array=1-11%8
#SBATCH --output=logs/nvb1_%A_%a.out

# NetMHCpan-4.2 on the de novo peptides found beyond the search engine, one array task per sample.
#
# Sized from measured runtime, not guessed: at the alphanovo-only scale these tasks took 31-47s on 32 CPUs
# (job 5407025). Five staged models multiply the peptide count ~4.7x, so ~3min/task, and 30min is 10x
# headroom. Keep the walltime honest -- an over-requested limit is what stops SLURM backfilling this into
# idle CPUs, which costs hours of queue wait for a job that runs in minutes. %8 x 32 CPUs fits one node's
# idle capacity, so the whole array backfills in a single wave.
# Run the staging step first (it reads every model's prediction CSVs once):
#   uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_novel_binders stage
#   sbatch experiments/immunopeptidomics/hla_1/hla1_novel_binders.sbatch
#   uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_novel_binders merge
set -euo pipefail

SAMPLE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" experiments/immunopeptidomics/hla_1/samples_pxd6939_hla1.txt)
echo "task ${SLURM_ARRAY_TASK_ID}: sample ${SAMPLE}"
uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_novel_binders build \
    --sample "$SAMPLE" --jobs "${SLURM_CPUS_PER_TASK}" --chunk-size 5000
