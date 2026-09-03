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

# The merge deliberately does NOT run here. `SLURM_ARRAY_TASK_MAX` is the highest task id, not the last
# task to finish: under a `%cap` throttle a slow allele in an earlier task can still be running, and the
# aggregate would then be written from an incomplete directory. It also overwrites the table the figures
# read, so it must not race a render. Chain it instead:
#   jid=$(sbatch --parsable experiments/immunopeptidomics/hla_2/materialize_nmii_cores.sbatch)
#   sbatch --dependency=afterok:$jid experiments/immunopeptidomics/hla_2/robustness_classII_finalize.sbatch
