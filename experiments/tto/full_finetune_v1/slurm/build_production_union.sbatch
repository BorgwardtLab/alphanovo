#!/usr/bin/bash
#SBATCH --job-name=tto-full-prod-union
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%j_production_union.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_v1
DIA_ROOT=$OUTPUT_ROOT/production/dia_union
cd "$WORKTREE"
CONFIG_NAME=$(uv run --no-sync python -c 'import json,sys; value=json.load(open(sys.argv[1]))["selected"]; assert value; print(value)' "$OUTPUT_ROOT/dia_union/promotion.json")
uv run --no-sync python scripts/tto_dia_union.py build-full-finetune-production \
  --manifest "$BATCH_ROOT/manifest.yaml" \
  --vector-production-root "$BATCH_ROOT/production_3arm" \
  --full-production-root "$OUTPUT_ROOT/production" \
  --full-config-name "$CONFIG_NAME" \
  --output-dir "$DIA_ROOT"
uv run --no-sync python scripts/tto_dia_union.py write-production-configs \
  --manifest "$BATCH_ROOT/manifest.yaml" \
  --output-dir "$DIA_ROOT" \
  --template-dir "$BATCH_ROOT/dia_union/configs"
