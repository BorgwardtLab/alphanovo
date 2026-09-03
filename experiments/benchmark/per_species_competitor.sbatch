#!/bin/bash
#SBATCH --job-name=comp_sp
#SBATCH --partition=p.hpcl8,p.hpcl93,p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --array=0-55%4
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/compsp_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/compsp_%A_%a.err
set -uo pipefail
export PATH="/fs/home/hartout/.pixi/bin:$PATH"
REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:?submit from the repository root or set REPO_ROOT}}"
MANIFEST="${SPECIES_MANIFEST:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/manifests/competitor_species.txt}"
[ -f "$REPO/pyproject.toml" ] || { echo "invalid repository root: $REPO" >&2; exit 66; }
[ -f "$MANIFEST" ] || { echo "missing species manifest: $MANIFEST" >&2; exit 66; }
cd "$REPO"
line=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$MANIFEST")
MODEL="${line%%|*}"; rest="${line#*|}"; CELL="${rest%%|*}"; MGF="${rest#*|}"
echo "=== $MODEL / $CELL / $(basename "$MGF") ==="
uv run python - "$MODEL" "$CELL" "$MGF" <<'PY'
import subprocess, sys
from pathlib import Path
from experiments.benchmark.registry import load_models, load_datasets
from experiments.benchmark.models.competitor_runner import build_run_command, output_ext
from experiments.benchmark.staging import prediction_dir, bench_root
model_name, cell_key, mgf = sys.argv[1], sys.argv[2], Path(sys.argv[3])
model = load_models("experiments/benchmark/config/models.yaml")[model_name]
cell = load_datasets("experiments/benchmark/config/datasets.yaml")[cell_key]
pred = prediction_dir(bench_root("20260628"), model.name, cell.key); pred.mkdir(parents=True, exist_ok=True)
out = pred / f"{mgf.stem}.{output_ext(model)}"
if model.name not in {"InstaNovo", "InstaNovo+"} and out.exists() and out.stat().st_size > 0:
    print("already done", out)
    raise SystemExit(0)
cmd = build_run_command(model, mgf, out)
print("RUN", cmd[-1][:100], flush=True)
raise SystemExit(subprocess.run(cmd).returncode)
PY
