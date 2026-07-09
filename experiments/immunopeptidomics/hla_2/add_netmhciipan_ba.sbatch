#!/bin/bash
#SBATCH --job-name=nmiiba
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=1-14%6
#SBATCH --output=logs/nmiiba_%A_%a.out
set -euo pipefail
export NETMHCIIPAN_HOME=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3
ALLELE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" experiments/immunopeptidomics/hla_2/drb1_alleles_pxd6939.txt)
OUT_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_bench/nmii_ba
uv run python -m experiments.immunopeptidomics.hla_2.add_netmhciipan_ba build \
    --allele "$ALLELE" --out-dir "$OUT_DIR" --jobs "${SLURM_CPUS_PER_TASK}" --chunk-size 2500
