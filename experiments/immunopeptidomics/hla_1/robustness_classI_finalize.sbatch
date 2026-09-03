#!/bin/bash
#SBATCH --job-name=cls1fin
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/cls1fin_%j.out

# Finalize class-I robustness after the per-sample array: merge, add MHCflurry, render the figure.
# Submit with a dependency on the materialization array:
#   sbatch --dependency=afterok:<ARRAY_JOBID> experiments/immunopeptidomics/hla_1/robustness_classI_finalize.sbatch
#
# Both data steps OVERWRITE tables that the figures read, so pass RENDER=0 (and depend on any in-flight
# render) when a render is already running against them; the panel picks the wider table up on its next
# render either way.
set -euo pipefail

IM=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics

uv run python -m experiments.immunopeptidomics.hla_1.materialize_classI_predictors merge \
    --in-dir "$IM/pxd6939_hla1_bench/classI_pred"
"${PIXI:-$HOME/.pixi/bin/pixi}" run --manifest-path experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml \
    -e mhcflurry python experiments/immunopeptidomics/hla_1/add_mhcflurry_ranks.py
if [ "${RENDER:-1}" = 1 ]; then
  uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_robustness
fi
