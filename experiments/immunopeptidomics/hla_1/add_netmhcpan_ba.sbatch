#!/bin/bash
#SBATCH --job-name=npba
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --array=1-11%11
#SBATCH --output=logs/npba_%A_%a.out
set -euo pipefail
SAMPLE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" experiments/immunopeptidomics/hla_1/samples_pxd6939_hla1.txt)
OUT_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/np_ba
uv run python -m experiments.immunopeptidomics.hla_1.add_netmhcpan_ba build \
    --sample "$SAMPLE" --out-dir "$OUT_DIR" --jobs "${SLURM_CPUS_PER_TASK}" --chunk-size 5000
