#!/usr/bin/bash
#SBATCH --job-name=tto-full-prod-speclib
#SBATCH --partition=p.hpcl93
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%j_production_speclib.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
DIA_ROOT=$BATCH_ROOT/full_finetune_v1/production/dia_union
SHIMS=$BATCH_ROOT/dia_union/python_shims
PYTHON=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/micromamba/envs/alphapeptdeep/bin/python
export PYTHONPATH="$SHIMS:$WORKTREE"
cd "$WORKTREE"
"$PYTHON" scripts/dia_search/generate_speclib.py \
  --fasta "$DIA_ROOT/extended.fasta" \
  --output-dir "$DIA_ROOT" \
  --output-name speclib.tsv \
  --hla-threshold 0.9 \
  --min-len 8 \
  --max-len 14
