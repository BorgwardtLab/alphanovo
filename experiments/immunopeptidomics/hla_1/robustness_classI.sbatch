#!/bin/bash
#SBATCH --job-name=robust1
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/robust1_%j.out

# Class-I predictor robustness (PXD006939 HLA-I): materialize NetMHCpan-4.2 per-peptide ranks,
# add MHCflurry (isolated env), then render the robustness figure. Run from the repo root:
#   sbatch experiments/immunopeptidomics/hla_1/robustness_classI.sbatch
set -euo pipefail

IM=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics

uv run python -m experiments.immunopeptidomics.hla_1.materialize_classI_predictors
"${PIXI:-$HOME/.pixi/bin/pixi}" run --manifest-path experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml \
    -e mhcflurry python experiments/immunopeptidomics/hla_1/add_mhcflurry_ranks.py
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_robustness
