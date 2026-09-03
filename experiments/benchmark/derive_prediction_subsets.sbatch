#!/bin/bash
#SBATCH --job-name=derive-subsets
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/derive_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/derive_%A_%a.err
set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
MANIFEST="${SUBSET_MODEL_MANIFEST:?set SUBSET_MODEL_MANIFEST to one model name per line}"
MODEL="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")"
[[ -n "$MODEL" ]] || { echo "no model at zero-based task $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

cd "$REPO"
derive() {
  local source_cell="$1" destination_cell="$2"
  uv run python -m experiments.benchmark.deleak_v2 subset-predictions \
    "$MODEL" \
    "$BENCH/predictions/$MODEL/$source_cell" \
    "$BENCH/predictions/$MODEL/$destination_cell" \
    --manifest "$BENCH/manifests/$destination_cell/manifest.csv" \
    --audit "$BENCH/manifests/$destination_cell/audits/$MODEL.csv"
}

derive nine_v2_balanced nine_v2_maximal_deleaked
echo "OK derived the maximal-de-leak prediction subset for $MODEL"
