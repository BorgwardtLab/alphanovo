#!/bin/bash
#SBATCH -J hla1_binrec
#SBATCH -p p.hpcl94c
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 08:00:00
#SBATCH --array=1-12%6
#SBATCH -o logs/hla1_binrec_%A_%a.out
# NetMHCpan-4.2 per-model binder recovery for PXD006939 HLA-I: best %Rank_EL over each sample's
# HLA-A/B/C, written to binder_<model>.csv under the bench dir. One array task per model.
#
# The model list is DERIVED from the prediction directories that exist
# (binder_recovery_classI.py --models), never enumerated. This used to be a five-model literal inside
# finalize_pxd6939_hla1.sbatch, which is why the %bind column of make_pxd6939_hla1_figure blanked
# InstaNovo, AdaNovo, ContraNovo, RefineNovo, pi-HelixNovo and pi-HelixNovo 2. Size the array from the
# same source:
#
#   N=$(uv run python -m experiments.immunopeptidomics.shared.binder_recovery_classI --models | wc -l)
#   sbatch --array=1-$N%6 experiments/immunopeptidomics/hla_1/binder_recovery_classI.sbatch
#
# The 1-12 default is |MODEL_ORDER|; tasks past the end of the derived list exit cleanly. Every
# requested task recomputes and atomically replaces its binder table.
set -euo pipefail
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite}"
cd "$REPO"
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
MOD=experiments.immunopeptidomics.shared.binder_recovery_classI

mapfile -t MODELS < <(uv run python -m "$MOD" --models)
if [ "$SLURM_ARRAY_TASK_ID" -gt "${#MODELS[@]}" ]; then
  echo "task $SLURM_ARRAY_TASK_ID > ${#MODELS[@]} models with HLA-I predictions -- nothing to do"
  exit 0
fi
model=${MODELS[$((SLURM_ARRAY_TASK_ID - 1))]}
out=$BENCH/binder_$model.csv
echo "=== binder_recovery_classI $model ($SLURM_ARRAY_TASK_ID/${#MODELS[@]}) $(date +%T) on $(hostname) ==="
uv run python -m "$MOD" "$model" "$out"
echo "=== done $model $(date +%T) ==="
