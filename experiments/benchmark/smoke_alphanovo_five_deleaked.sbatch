#!/bin/bash
#SBATCH --job-name=bench_anovo_smoke
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/anovo_smoke_five_deleaked_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/anovo_smoke_five_deleaked_%j.err
set -euo pipefail
REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
cd "$REPO"
CELL="five_deleaked"
RUNTAG=${RUNTAG:-20260628}
uv run python -m experiments.benchmark.submit dispatch "AlphaNovo:${CELL}" --runtag "$RUNTAG"
