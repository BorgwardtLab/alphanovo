#!/usr/bin/env bash
#SBATCH --job-name=metaptcm_hf_bench
#SBATCH --partition=p.hpcl93
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/metaptcm_hf_bench_%j.out
#SBATCH --error=logs/metaptcm_hf_bench_%j.err

set -euo pipefail

if [[ -z "${NUM_WORKERS:-}" ]]; then
  echo "NUM_WORKERS must be set (e.g., 1,2,4,8,16)"
  exit 1
fi

mkdir -p logs

export METAPTCM_ROOT="${METAPTCM_ROOT:-$HOME/metaptcm}"
export PYTHONPATH="$PWD:$METAPTCM_ROOT:${PYTHONPATH:-}"

python experiments/io_benchmark/metaptcm_hf_benchmark.py \
  --hf-dataset-path /fs/pool/pool-mann-projects/metaptcm/huggingface/metaptcm_v8_hf \
  --batch-size 128 \
  --steps 10000 \
  --warmup 50 \
  --num-workers "${NUM_WORKERS}" \
  --device cuda:0 \
  --log-file logs/metaptcm_hf_benchmark_w${NUM_WORKERS}_${SLURM_JOB_ID}.log
