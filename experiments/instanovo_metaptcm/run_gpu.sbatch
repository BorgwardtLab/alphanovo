#!/bin/bash
#SBATCH --job-name=instanovo-trial
#SBATCH --partition=gpudev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:15:00

set -euo pipefail

source_dir=${1:?frozen source directory required}
environment_dir=${2:?environment directory required}
data_dir=${3:?converted data directory required}
output_dir=${4:?output directory required}
preflight_receipt=${5:?preflight receipt required}
mkdir -p "$output_dir"
cd "$source_dir"
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export NEPTUNE_MODE=offline
export WANDB_MODE=disabled
unset S3_ENDPOINT AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset AICHOR_LOGS_PATH NEPTUNE_API_TOKEN WANDB_API_KEY
unset AICHOR_OUTPUT_PATH

nvidia-smi \
    --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw \
    --format=csv --loop=5 > "$output_dir/gpu_monitor.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT

"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.track_trial \
    --train-path "$data_dir/train/*.parquet" \
    --valid-path "$data_dir/validation/*.parquet" \
    --residues-path "$data_dir/residues.yaml" \
    --preflight-receipt "$preflight_receipt" \
    --batch-size 128 --warmup-steps 25 --measure-steps 50 \
    --output-dir "$output_dir/batch128"

"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.track_trial \
    --train-path "$data_dir/train/*.parquet" \
    --valid-path "$data_dir/validation/*.parquet" \
    --residues-path "$data_dir/residues.yaml" \
    --preflight-receipt "$preflight_receipt" \
    --batch-size 512 --warmup-steps 25 --measure-steps 100 \
    --output-dir "$output_dir/batch512"
