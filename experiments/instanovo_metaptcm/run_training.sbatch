#!/bin/bash
#SBATCH --job-name=instanovo-training
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300

set -euo pipefail

source_dir=${1:?frozen package snapshot root required}
environment_dir=${2:?environment directory required}
data_dir=${3:?converted dataset directory required}
output_dir=${4:?persistent training directory required}
preflight_receipt=${5:?complete preflight receipt required}
total_steps=${6:?native training schedule endpoint required}
shift 6
cd "$source_dir"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1 NEPTUNE_MODE=offline
unset S3_ENDPOINT AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset AICHOR_LOGS_PATH AICHOR_OUTPUT_PATH NEPTUNE_API_TOKEN WANDB_API_KEY

"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify

if [[ -n "${SLURM_ARRAY_JOB_ID:-}" && -f "$output_dir/tracking_state.json" ]]; then
    "$environment_dir/bin/python" - "$output_dir/tracking_state.json" <<'PY'
import json
import sys
from pathlib import Path

ledger = json.loads(Path(sys.argv[1]).read_text())
if ledger["status"] == "failed":
    raise SystemExit("Previous training attempt failed; inspect it before a manual resume.")
PY
fi

tracker_pid=""
forward_signal() {
    if [[ -n "$tracker_pid" ]]; then
        kill -s "$1" "$tracker_pid" 2>/dev/null || true
    fi
}
trap 'forward_signal USR1' USR1
trap 'forward_signal TERM' TERM

"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.track_training \
    --train-path "$data_dir/train/*.parquet" \
    --valid-path "$data_dir/validation/*.parquet" \
    --residues-path "$data_dir/residues.yaml" \
    --preflight-receipt "$preflight_receipt" \
    --output-dir "$output_dir" --total-steps "$total_steps" \
    --batch-size 128 --resume auto --checkpoint-seconds 3600 \
    --max-seconds 85500 --checkpoint-grace-seconds 240 "$@" &
tracker_pid=$!

result=1
for wait_attempt in {1..64}; do
    set +e
    wait "$tracker_pid"
    result=$?
    set -e
    if ! kill -0 "$tracker_pid" 2>/dev/null; then
        break
    fi
done
if kill -0 "$tracker_pid" 2>/dev/null; then
    forward_signal TERM
    exit 1
fi
if [[ "$result" -eq 75 ]]; then
    printf 'Training paused after a committed checkpoint; submit this command again to resume.\n'
    exit 75
fi
exit "$result"
