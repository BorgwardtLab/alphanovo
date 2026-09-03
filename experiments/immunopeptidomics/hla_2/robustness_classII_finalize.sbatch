#!/bin/bash
#SBATCH --job-name=cls2fin
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/cls2fin_%j.out

# Finalize class-II predictor robustness after the per-allele materialization array: merge the per-allele
# parquets into nmii_cores.parquet (the rank-ridgeline input), then add the independent MixMHC2pred %Rank
# column -> nmii_cores_mix.parquet (the robustness-panel input). The class-II counterpart of
# hla_1/robustness_classI_finalize.sbatch. Submit with a dependency on the array:
#   sbatch --dependency=afterok:<ARRAY_JOBID> experiments/immunopeptidomics/hla_2/robustness_classII_finalize.sbatch
#
# Both steps OVERWRITE tables that the figures read, so pass RENDER=0 (and depend on any in-flight
# render) when a render is already running against them; the panels pick the wider tables up on their
# next render either way.
set -euo pipefail

IM=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics

uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores merge \
    --in-dir "$IM/pxd6939_bench/nmii_cores" --out "$IM/pxd6939_bench/nmii_cores.parquet"
# add_mixmhc2_ranks exposes a single command, so typer flattens it -- there is no `run` subcommand to
# name. MixMHC2pred rescores every (peptide, allele) pair in the merged table, so this is the long step.
uv run python -m experiments.immunopeptidomics.hla_2.add_mixmhc2_ranks \
    --in "$IM/pxd6939_bench/nmii_cores.parquet" --out "$IM/pxd6939_bench/nmii_cores_mix.parquet"

if [ "${RENDER:-1}" = 1 ]; then
  uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_rank_ridgeline
  uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_predictor_robustness
fi
