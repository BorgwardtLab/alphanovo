#!/bin/bash
#SBATCH --job-name=instanovo-convert-corpus
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@180

set -euo pipefail
source_dir=${1:?frozen package snapshot root required}
environment_dir=${2:?environment directory required}
output_dir=${3:?converted data directory required}
data_root=${4:?MetaPTCM source root required}
shift 4
cd "$source_dir"
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
converter_pid=""
forward_signal() {
    if [[ -n "$converter_pid" ]]; then
        kill -s "$1" "$converter_pid" 2>/dev/null || true
    fi
}
trap 'forward_signal USR1' USR1
trap 'forward_signal TERM' TERM
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.local_only \
    "$source_dir/experiments/instanovo_metaptcm/convert_data.py" \
    --source-root "$data_root" --output-dir "$output_dir" \
    --source-split train_peptdeep_bootstrap_5 --resume \
    --shard-count 2048 --rows-per-shard 100000000 \
    --validation-rows-per-shard 100000000 --workers 8 --seed 42 "$@" &
converter_pid=$!
result=1
for wait_attempt in {1..64}; do
    set +e
    wait "$converter_pid"
    result=$?
    set -e
    if ! kill -0 "$converter_pid" 2>/dev/null; then
        break
    fi
done
if kill -0 "$converter_pid" 2>/dev/null; then
    forward_signal TERM
    exit 1
fi
if [[ "$result" -eq 75 ]]; then
    printf 'Conversion paused safely; submit this command again to resume.\n'
    exit 75
fi
exit "$result"
