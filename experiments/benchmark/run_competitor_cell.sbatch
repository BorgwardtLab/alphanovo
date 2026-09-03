#!/bin/bash
#SBATCH --job-name=bench_comp
#SBATCH --partition=p.hpcl8,p.hpcl93,p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/comp_%x_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/comp_%x_%j.err
set -uo pipefail
export PATH="/fs/home/hartout/.pixi/bin:$PATH"
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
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
