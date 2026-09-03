#!/bin/bash
#SBATCH --job-name=mnii
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=1-14%6
#SBATCH --output=logs/mnii_%A_%a.out

# MHCnuggets class-II ic50 per DRB1 allele, one array task per allele, over the peptides in
# nmii_cores.parquet. The isolated-env counterpart of add_netmhciipan_ba.sbatch; both feed
# assemble_classII.sbatch, which joins them onto the cores table. Run from the repo root:
#   pixi install --manifest-path experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml -e mhcnuggets
#   sbatch experiments/immunopeptidomics/hla_2/add_mhcnuggets_ii.sbatch
#
# The install MUST happen first and alone. `pixi run` provisions the environment on demand, so several
# array tasks starting into a cold env race each other extracting the same wheels into one shared
# .pixi/envs tree; that fails with "RECORD file doesn't match wheel contents" on libclang and takes down
# whichever tasks lost the race. Once the env exists, concurrent tasks are fine.
#
# Rerun this whenever nmii_cores.parquet gains models: the ic50 join is on (allele, peptide), so peptides
# a previous run never saw come out NaN and silently drop their model from the multi-predictor panel.
set -euo pipefail

ALLELE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" experiments/immunopeptidomics/hla_2/drb1_alleles_pxd6939.txt)
OUT_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_bench/mhcnuggets_ii
echo "task ${SLURM_ARRAY_TASK_ID}: allele ${ALLELE}"

"${PIXI:-$HOME/.pixi/bin/pixi}" run --manifest-path experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml \
    -e mhcnuggets python -m experiments.immunopeptidomics.hla_2.add_mhcnuggets_ii "$ALLELE" "$OUT_DIR"
