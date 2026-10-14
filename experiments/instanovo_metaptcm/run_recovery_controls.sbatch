#!/bin/bash
#SBATCH --job-name=instanovo-recovery-controls
#SBATCH --partition=gpudev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:15:00

set -euo pipefail

source_dir=${1:?frozen package snapshot root required}
environment_dir=${2:?environment directory required}
data_dir=${3:?converted dataset directory required}
output_dir=${4:?fresh controls directory required}
preflight_receipt=${5:?complete preflight receipt required}
reference_output=${6:?prior native GPU baseline directory required}
cd "$source_dir"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1 NEPTUNE_MODE=offline WANDB_MODE=disabled
unset S3_ENDPOINT AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset AICHOR_LOGS_PATH AICHOR_OUTPUT_PATH NEPTUNE_API_TOKEN WANDB_API_KEY

"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.verify_training_controls \
    --train-path "$data_dir/train/*.parquet" \
    --valid-path "$data_dir/validation/*.parquet" \
    --residues-path "$data_dir/residues.yaml" \
    --preflight-receipt "$preflight_receipt" \
    --reference-output "$reference_output" \
    --output-dir "$output_dir" --max-seconds 650
