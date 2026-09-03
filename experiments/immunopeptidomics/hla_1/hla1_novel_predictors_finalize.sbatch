#!/bin/bash
#SBATCH --job-name=nvpredfin
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/nvpredfin_%j.out

# The whole-table predictors (MHCflurry, peptdeep -- both allele-agnostic or internally per-sample, neither
# array-shaped) and the assemble step that joins all seven predictors onto the novel-peptide table.
#
#   sbatch --dependency=afterany:<nvpred array> experiments/immunopeptidomics/hla_1/hla1_novel_predictors_finalize.sbatch
set -euo pipefail

IMMUNO=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
BENCH=$IMMUNO/pxd6939_hla1_bench
BASE=$BENCH/novel_predictors.parquet
GT=$BENCH/pxd6939_hla1_gt.parquet
HLA1=experiments/immunopeptidomics/hla_1
PIXI="${PIXI:-$HOME/.pixi/bin/pixi}"
MANIFEST=experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml

echo "=== MHCflurry ==="
"$PIXI" run --manifest-path "$MANIFEST" -e mhcflurry python "$HLA1/add_mhcflurry_ranks.py" "$BASE" "$GT" "$BENCH/novel_mf.parquet"

echo "=== peptdeep ==="
"$PIXI" run --manifest-path "$MANIFEST" -e peptdeep python "$HLA1/add_peptdeep_hla.py" "$BASE" "$BENCH/novel_peptdeep_prob.parquet" cpu

echo "=== assemble ==="
uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_novel_binders assemble

echo "NOVEL PREDICTORS DONE $(date +%T)"
