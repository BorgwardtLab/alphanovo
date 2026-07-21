#!/usr/bin/bash
#SBATCH --job-name=tto-epoch-speclib
#SBATCH --partition=p.hpcl93
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/slurm/%j_speclib.out

set -euo pipefail
WORKTREE=${SLURM_SUBMIT_DIR:?}
DIA_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/dia_union_8condition
cd "$WORKTREE"
uv run --script scripts/dia_search/generate_speclib.py \
  --fasta "$DIA_ROOT/extended.fasta" \
  --output-dir "$DIA_ROOT" \
  --output-name speclib.tsv \
  --mode hla \
  --hla-threshold 0.9 \
  --missed-cleavages 1 \
  --var-mods "" \
  --max-var-mods 0 \
  --min-len 8 \
  --max-len 14 \
  --charge-min 1 \
  --charge-max 3
