#!/bin/bash
#SBATCH --job-name=bench_fanout
#SBATCH --partition=p.hpcl8,p.hpcl93,p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-7%8
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/fanout_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/fanout_%A_%a.err
# CoC-capped (%8) fan-out of pixi-based competitors across the remaining cells.
# One array task = one (model, cell); each runs all species for that pair.
set -uo pipefail
export PATH="/fs/home/hartout/.pixi/bin:$PATH"
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite

PAIRS=(
  "Casanovo nine_species"   "Casanovo five_leaked"
  "InstaNovo nine_species"  "InstaNovo five_leaked"
  "InstaNovo+ nine_species" "InstaNovo+ five_leaked"
  "ModaNovo nine_species"   "ModaNovo five_leaked"
)
read -r MODEL CELL <<< "${PAIRS[$SLURM_ARRAY_TASK_ID]}"
echo "=== fanout task $SLURM_ARRAY_TASK_ID: $MODEL x $CELL on $(hostname) ==="

uv run python - "$MODEL" "$CELL" <<'PY'
import sys
from experiments.benchmark.registry import load_models, load_datasets
from experiments.benchmark.models.competitor_runner import build_run_commands, run_commands_allowing_progress
from experiments.benchmark.staging import prediction_dir, bench_root
model_name, cell_key = sys.argv[1], sys.argv[2]
model = load_models("experiments/benchmark/config/models.yaml")[model_name]
cell = load_datasets("experiments/benchmark/config/datasets.yaml")[cell_key]
pred = prediction_dir(bench_root("20260628"), model.name, cell.key)
pred.mkdir(parents=True, exist_ok=True)
cmds = build_run_commands(model, cell, pred)
print(f"{model_name} x {cell_key}: {len(cmds)} species -> {pred}", flush=True)
raise SystemExit(run_commands_allowing_progress(cmds))
PY
