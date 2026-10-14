#!/bin/bash
#SBATCH --job-name=instanovo-batch-scaling
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:30:00

set -euo pipefail

source_dir=${1:?frozen package snapshot root required}
environment_dir=${2:?environment directory required}
data_dir=${3:?audited pilot dataset directory required}
output_dir=${4:?fresh trial output directory required}
preflight_receipt=${5:?pilot preflight receipt required}
cd "$source_dir"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1 NEPTUNE_MODE=offline WANDB_MODE=disabled
unset S3_ENDPOINT AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset AICHOR_LOGS_PATH AICHOR_OUTPUT_PATH NEPTUNE_API_TOKEN WANDB_API_KEY

"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify

# Reverse the second pair to expose drift on the same allocated device.
for specification in 512:50:500:a 1024:25:250:a 1024:25:250:b 512:50:500:b; do
    IFS=: read -r batch_size warmup_steps measure_steps replicate <<< "$specification"
    timeout --signal=TERM --kill-after=15s 390s \
        "$environment_dir/bin/python" -m experiments.instanovo_metaptcm.track_trial \
        --train-path "$data_dir/train/*.parquet" \
        --valid-path "$data_dir/validation/*.parquet" \
        --residues-path "$data_dir/residues.yaml" \
        --preflight-receipt "$preflight_receipt" \
        --output-dir "$output_dir/batch${batch_size}_${replicate}" \
        --batch-size "$batch_size" --warmup-steps "$warmup_steps" \
        --measure-steps "$measure_steps" --max-seconds 300 \
        --entity pjhartout --expected-username pjhartout \
        --project instanovo-metaptcm
done
