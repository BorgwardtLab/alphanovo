#!/usr/bin/bash
#SBATCH --job-name=tto-full-screen
#SBATCH --partition=p.hpcl93
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --array=0-71%16
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%A_%a_screen.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_v1
CONDITIONS=(C12 C9 C8 D2)
CONFIG_COUNT=18
FOLD_INDEX=$((SLURM_ARRAY_TASK_ID / CONFIG_COUNT))
CONFIG_INDEX=$((SLURM_ARRAY_TASK_ID % CONFIG_COUNT))
HELD_OUT=${CONDITIONS[$FOLD_INDEX]}
cd "$WORKTREE"
uv run --no-sync python scripts/tto_batch.py full-finetune-config \
  --manifest "$BATCH_ROOT/manifest.yaml" \
  --held-out "$HELD_OUT" \
  --output-dir "$OUTPUT_ROOT" \
  --cache-dir "$BATCH_ROOT/tuning_v2/support_cache_t070_c5" \
  --config-index "$CONFIG_INDEX"
