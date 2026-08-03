#!/bin/bash
#SBATCH --job-name=nvpred
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=1-11%6
#SBATCH --output=logs/nvpred_%A_%a.out

# Score the beyond-the-search novel peptides with every class-I predictor except NetMHCpan-EL (which
# `hla1_novel_binders.sbatch` already did to build the base table). One array task per sample, because each
# predictor needs that sample's own genotype.
#
# BigMHC dominates the runtime (measured ~44 min for 63k peptides x 4 alleles on CPU); the rest are minutes.
# Deliberately CPU: BigMHC's `--device cuda` would work, but a GPU partition for a job this shape wastes an
# accelerator that inference wants.
#
#   sbatch experiments/immunopeptidomics/hla_1/hla1_novel_predictors.sbatch
#   sbatch --dependency=afterany:<jobid> experiments/immunopeptidomics/hla_1/hla1_novel_predictors_finalize.sbatch
set -euo pipefail

IMMUNO=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
BENCH=$IMMUNO/pxd6939_hla1_bench
BASE=$BENCH/novel_predictors.parquet
GT=$BENCH/pxd6939_hla1_gt.parquet
HLA1=experiments/immunopeptidomics/hla_1
PIXI="${PIXI:-$HOME/.pixi/bin/pixi}"
MANIFEST=experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml
SAMPLE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$HLA1/samples_pxd6939_hla1.txt")
echo "task ${SLURM_ARRAY_TASK_ID}: sample ${SAMPLE}"
[ -s "$BASE" ] || { echo "$BASE missing; run materialize_hla1_novel_binders stage/build/merge first" >&2; exit 1; }

echo "=== NetMHCpan-4.2 BA ==="
uv run python -m experiments.immunopeptidomics.hla_1.add_netmhcpan_ba build \
    --sample "$SAMPLE" --out-dir "$BENCH/novel_np_ba" --base "$BASE" --gt-parquet "$GT" \
    --jobs "${SLURM_CPUS_PER_TASK}" --chunk-size 5000

echo "=== MixMHCpred ==="
uv run python -m experiments.immunopeptidomics.hla_1.add_mixmhcpred build \
    --sample "$SAMPLE" --out-dir "$BENCH/novel_mixmhcpred" --base "$BASE" --gt-parquet "$GT"

echo "=== MHCnuggets ==="
"$PIXI" run --manifest-path "$MANIFEST" -e mhcnuggets python "$HLA1/add_mhcnuggets.py" "$SAMPLE" "$BENCH/novel_mhcnuggets" "$BASE" "$GT"

echo "=== BigMHC ==="
uv run python -m experiments.immunopeptidomics.hla_1.add_bigmhc build \
    --sample "$SAMPLE" --out-dir "$BENCH/novel_bigmhc" --base "$BASE" --gt-parquet "$GT" --device cpu

echo "task ${SLURM_ARRAY_TASK_ID} done $(date +%T)"
