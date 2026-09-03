#!/usr/bin/env bash
set -euo pipefail
runner_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$runner_dir/../instanovo_atomic.sh"

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.csv> <plus-checkpoint>" >&2
  exit 64
fi

seed=${INSTANOVO_SEED:-101}
if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
  echo "INSTANOVO_SEED must be a non-negative integer" >&2
  exit 64
fi
export INSTANOVO_SEED=$seed

batch_override=()
if [[ -n "${INSTANOVO_PREDICT_BATCH_SIZE:-}" ]]; then
  if [[ ! "$INSTANOVO_PREDICT_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "INSTANOVO_PREDICT_BATCH_SIZE must be a positive integer" >&2
    exit 64
  fi
  batch_override=("batch_size=$INSTANOVO_PREDICT_BATCH_SIZE")
fi

knapsack_override=()
if [[ -n "${INSTANOVO_KNAPSACK_PATH:-}" ]]; then
  knapsack_override=("knapsack_path=$INSTANOVO_KNAPSACK_PATH")
fi

base_checkpoint=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/models/instanovo/instanovo-v1.2.0.ckpt
predict_instanovo_plus() {
  local partial=$1
  python -m experiments.benchmark.instanovo_seeded predict \
    --data-path "$input_mgf" \
    --output-path "$partial" \
    --instanovo-model "$base_checkpoint" \
    --instanovo-plus-model "$plus_checkpoint" \
    --with-refinement \
    "${knapsack_override[@]}" \
    use_knapsack=true \
    "${batch_override[@]}"
}

input_mgf=$1
plus_checkpoint=$3
run_instanovo_atomic "$input_mgf" "$2" predict_instanovo_plus
