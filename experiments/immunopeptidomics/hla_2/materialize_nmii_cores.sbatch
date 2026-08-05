#!/bin/bash
#SBATCH --job-name=nmiicores
#SBATCH --partition=p.hpcl93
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

# The last array task merges the per-allele parquets into the table the figures read. Without it the
# figures keep loading a stale aggregate and fail only on alleles added since it was written.
if [ "$SLURM_ARRAY_TASK_ID" -eq "$SLURM_ARRAY_TASK_MAX" ]; then
  uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores merge \
    --in-dir "$OUT_DIR" --out /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_bench/nmii_cores.parquet
fi
