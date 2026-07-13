#!/usr/bin/bash
#SBATCH --job-name=tto-full-prod-analyze
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-7
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%A_%a_analyze_production.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
DIA_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/production/dia_union
CONDITIONS=(C11 C12 D1 D2 C7 C8 C9 C10)
CONDITION=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}
cd "$WORKTREE"
uv run --no-sync python scripts/tto_dia_union.py analyze-condition \
  --membership "$DIA_ROOT/membership.csv" \
  --condition "$CONDITION" \
  --report "$DIA_ROOT/conditions/$CONDITION/search_HumanP1_${CONDITION}_DIA_diann/report.parquet" \
  --output "$DIA_ROOT/conditions/$CONDITION/condition_results.csv"
