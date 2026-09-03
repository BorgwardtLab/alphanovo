#!/bin/bash
#SBATCH -J xbind
#SBATCH -c 4
#SBATCH --mem 24G
#SBATCH -t 10:00:00
#SBATCH --array=1-12%6
# Per-model HLA-II binder validation for one benchmark: MixMHC2pred-2.0 + NetMHCIIpan-4.3 %rank on GT,
# de-novo-novel-confident and decoy peptides -> binder_<model>.csv. One array task per model.
#
# Driven by DATASET (a deleak.BENCHMARKS key) alone: the model list, ground truth, output directory and
# each model's predictions directory all come from the benchmark registry, so nothing here enumerates
# models. The four-model literal this replaced is why AdaNovo, ContraNovo, RefineNovo, pi-HelixNovo and
# pi-HelixNovo 2 had no %bind column on PXD006939-II. Submit via hla_2/run_binder.sh, which sizes the
# array from the same list. KIND=multi picks the multi-allelic (best-rank-over-genotype) scorer.
# Every requested array task recomputes and atomically replaces its binder table.
set -euo pipefail
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite}"
cd "$REPO"
export NETMHCIIPAN_HOME=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3
D=experiments/immunopeptidomics/hla_2
CAMPAIGN="experiments.immunopeptidomics.shared.campaign"
DATASET=${DATASET:?set DATASET to a deleak.BENCHMARKS key, e.g. hla2_pxd6939}
SCRIPT=binder_validation.py
[ "${KIND:-mono}" = multi ] && SCRIPT=pxd6939_binder.py

mapfile -t MODELS < <(uv run python -m "$CAMPAIGN" "$DATASET")
if [ "$SLURM_ARRAY_TASK_ID" -gt "${#MODELS[@]}" ]; then
  echo "task $SLURM_ARRAY_TASK_ID > ${#MODELS[@]} models with $DATASET predictions -- nothing to do"
  exit 0
fi
model=${MODELS[$((SLURM_ARRAY_TASK_ID - 1))]}
GT=$(uv run python -m "$CAMPAIGN" "$DATASET" --gt)
OUT_DIR=$(uv run python -m "$CAMPAIGN" "$DATASET" --out-dir)
PRED=$(uv run python -m "$CAMPAIGN" "$DATASET" "$model")
out=$OUT_DIR/binder_$model.csv
echo "=== binder $model ($SLURM_ARRAY_TASK_ID/${#MODELS[@]}, $SCRIPT) $(date +%T) on $(hostname) ==="
uv run python "$D/$SCRIPT" "$GT" "$PRED" "$out"
echo "=== done $model $(date +%T) ==="
