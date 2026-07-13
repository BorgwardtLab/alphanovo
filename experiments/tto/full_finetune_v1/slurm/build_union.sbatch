#!/usr/bin/bash
#SBATCH --job-name=tto-full-union
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%j_union.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_v1
DIA_ROOT=$OUTPUT_ROOT/dia_union
cd "$WORKTREE"
uv run --no-sync python scripts/tto_dia_union.py build-screen \
  --manifest "$BATCH_ROOT/manifest.yaml" \
  --sweep-root "$OUTPUT_ROOT" \
  --grid "$OUTPUT_ROOT/grid.csv" \
  --control-grid "$OUTPUT_ROOT/controls.csv" \
  --output-dir "$DIA_ROOT" \
  --condition C12 --condition C9 --condition C8 --condition D2
uv run --no-sync python scripts/tto_dia_union.py write-production-configs \
  --manifest "$BATCH_ROOT/manifest.yaml" \
  --output-dir "$DIA_ROOT" \
  --template-dir "$BATCH_ROOT/dia_union/configs"
