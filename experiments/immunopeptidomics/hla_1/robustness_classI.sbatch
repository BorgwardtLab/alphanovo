#!/bin/bash
#SBATCH --job-name=robust1
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/robust1_%j.out

# Class-I predictor robustness (PXD006939 HLA-I) end to end on ONE node: materialize NetMHCpan-4.2
# per-peptide ranks for every sample, merge, add MHCflurry (isolated env), then render the figure.
# Run from the repo root:
#   sbatch experiments/immunopeptidomics/hla_1/robustness_classI.sbatch
#
# For the fanned-out version -- one array task per sample, which is how the table is actually rebuilt --
# use materialize_classI_predictors.sbatch plus robustness_classI_finalize.sbatch.
set -euo pipefail

IM=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
SAMPLES=experiments/immunopeptidomics/hla_1/samples_pxd6939_hla1.txt

while read -r sample; do
  uv run python -m experiments.immunopeptidomics.hla_1.materialize_classI_predictors build \
      --sample "$sample" --out-dir "$IM/pxd6939_hla1_bench/classI_pred" \
      --jobs "${SLURM_CPUS_PER_TASK}" --chunk-size 5000
done < "$SAMPLES"
uv run python -m experiments.immunopeptidomics.hla_1.materialize_classI_predictors merge \
    --in-dir "$IM/pxd6939_hla1_bench/classI_pred"
"${PIXI:-$HOME/.pixi/bin/pixi}" run --manifest-path experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml \
    -e mhcflurry python experiments/immunopeptidomics/hla_1/add_mhcflurry_ranks.py
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_robustness
