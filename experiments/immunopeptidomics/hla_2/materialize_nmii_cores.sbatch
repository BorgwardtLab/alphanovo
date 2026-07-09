#!/bin/bash
#SBATCH --job-name=nmiicores
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --array=1-14%6
#SBATCH --output=logs/nmiicores_%A_%a.out

# Materialize NetMHCIIpan %Rank_EL + binding core per DRB1 allele for PXD006939,
# one allele per array task. Run from the repo root:
#   sbatch experiments/immunopeptidomics/hla_2/materialize_nmii_cores.sbatch
set -euo pipefail

export NETMHCIIPAN_HOME=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3
ALLELE_LIST=experiments/immunopeptidomics/hla_2/drb1_alleles_pxd6939.txt
OUT_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_bench/nmii_cores

ALLELE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$ALLELE_LIST")
echo "task ${SLURM_ARRAY_TASK_ID}: allele ${ALLELE}"

uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores build \
    --allele "$ALLELE" \
    --out-dir "$OUT_DIR" \
    --jobs "${SLURM_CPUS_PER_TASK}" \
    --chunk-size 2500
