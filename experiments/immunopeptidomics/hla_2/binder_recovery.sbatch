#!/bin/bash
#SBATCH -J hla2_binrec
#SBATCH -p p.hpcl94c
#SBATCH -c 12
#SBATCH --mem 32G
#SBATCH -t 08:00:00
#SBATCH --array=1-12%6
#SBATCH -o logs/hla2_binrec_%A_%a.out
# Per-allele NetMHCIIpan-4.3 binder production for each model's CAPTAn HLA-II predictions.
# One array task per model; the model list is DERIVED from the prediction directories that exist
#   N=$(NETMHCIIPAN_HOME=... uv run python -m experiments.immunopeptidomics.hla_2.binder_recovery --models | wc -l)
#   sbatch --array=1-$N%6 experiments/immunopeptidomics/hla_2/binder_recovery.sbatch
#
# The 1-12 default is |MODEL_ORDER|, the ceiling on how many models can ever exist; tasks past the end
# of the derived list exit cleanly rather than failing. Every requested task recomputes and atomically
# replaces its binder-recovery table.
set -euo pipefail
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite}"
cd "$REPO"
export NETMHCIIPAN_HOME=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3
export NMII_WORKERS=6
EXT=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/captan
MOD=experiments.immunopeptidomics.hla_2.binder_recovery

mapfile -t MODELS < <(uv run python -m "$MOD" --models)
if [ "$SLURM_ARRAY_TASK_ID" -gt "${#MODELS[@]}" ]; then
  echo "task $SLURM_ARRAY_TASK_ID > ${#MODELS[@]} models with CAPTAn predictions -- nothing to do"
  exit 0
fi
model=${MODELS[$((SLURM_ARRAY_TASK_ID - 1))]}
out=$EXT/binder_recovery_$model.csv
echo "=== binder_recovery $model ($SLURM_ARRAY_TASK_ID/${#MODELS[@]}) $(date +%T) on $(hostname) ==="
uv run python -m "$MOD" "$model" "$out"
echo "=== done $model $(date +%T) ==="
