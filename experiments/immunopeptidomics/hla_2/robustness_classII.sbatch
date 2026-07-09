#!/bin/bash
#SBATCH --job-name=robust2
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/robust2_%j.out

# Class-II predictor-robustness figure. The MixMHC2pred %Rank column is already materialized
# (nmii_cores_mix.parquet); this just renders the figure. Run from the repo root:
#   sbatch experiments/immunopeptidomics/hla_2/robustness_classII.sbatch
set -euo pipefail

uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_predictor_robustness
