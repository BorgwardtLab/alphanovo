#!/usr/bin/bash
#SBATCH --job-name=tto-fit-epochs
#SBATCH --partition=p.hpcl93
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --array=0-7%4
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/slurm/%A_%a_fit_epochs.out

set -euo pipefail
WORKTREE=${SLURM_SUBMIT_DIR:?}
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_epoch_scaling_v1
CONDITIONS=(C11 C12 D1 D2 C7 C8 C9 C10)
HELD_OUT=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}
cd "$WORKTREE"
uv run --no-sync python scripts/tto_batch.py fit-full-finetune-epochs \
  --manifest "$BATCH_ROOT/manifest.yaml" \
  --held-out "$HELD_OUT" \
  --output-dir "$OUTPUT_ROOT" \
  --cache-dir "$BATCH_ROOT/tuning_v2/support_cache_t070_c5"
