#!/usr/bin/bash
#SBATCH --job-name=tto-full-rank
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%j_rank.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
OUTPUT_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1
DIA_ROOT=$OUTPUT_ROOT/dia_union
cd "$WORKTREE"
uv run --no-sync python scripts/tto_dia_union.py aggregate \
  --input-dir "$DIA_ROOT/conditions" \
  --output "$DIA_ROOT/pooled_config_results.csv" \
  --expected-conditions 4
uv run --no-sync python scripts/tto_dia_union.py rank-full-finetune-screen \
  --pooled-results "$DIA_ROOT/pooled_config_results.csv" \
  --grid "$OUTPUT_ROOT/grid.csv" \
  --output "$DIA_ROOT/promotion.json"
