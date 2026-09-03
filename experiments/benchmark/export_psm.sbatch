#!/bin/bash
#SBATCH --job-name=bench_psm
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/psm_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/psm_%A_%a.err
set -uo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite

# One array task per (model, cell) pair listed in PAIRS_FILE, one pair per line.
PAIR=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$PAIRS_FILE")
MODEL="${PAIR%% *}"
CELL="${PAIR##* }"
echo "task ${SLURM_ARRAY_TASK_ID}: ${MODEL} x ${CELL}"
uv run python -m experiments.benchmark.export_psm "$MODEL" "$CELL"
