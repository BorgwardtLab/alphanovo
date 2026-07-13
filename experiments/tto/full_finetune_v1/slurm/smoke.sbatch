#!/usr/bin/bash
#SBATCH --job-name=tto-full-smoke
#SBATCH --partition=p.hpcl93
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%j_smoke.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_v1
cd "$WORKTREE"
uv run --no-sync python scripts/tto_batch.py full-finetune-smoke \
  --manifest "$BATCH_ROOT/manifest.yaml" \
  --held-out C12 \
  --output-dir "$OUTPUT_ROOT" \
  --cache-dir "$BATCH_ROOT/tuning_v2/support_cache_t070_c5"
