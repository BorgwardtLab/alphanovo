#!/usr/bin/env bash
set -euo pipefail
runner_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$runner_dir/../instanovo_atomic.sh"

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.csv> <checkpoint>" >&2
  exit 64
fi

seed=${INSTANOVO_SEED:-101}
if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
  echo "INSTANOVO_SEED must be a non-negative integer" >&2
  exit 64
fi
export INSTANOVO_SEED=$seed

knapsack_override=()
if [[ -n "${INSTANOVO_KNAPSACK_PATH:-}" ]]; then
  knapsack_override=("knapsack_path=$INSTANOVO_KNAPSACK_PATH")
fi

predict_instanovo() {
  local partial=$1
  python -m experiments.benchmark.instanovo_seeded predict \
    --data-path "$input_mgf" \
    --output-path "$partial" \
    --instanovo-model "$model_checkpoint" \
    --no-refinement \
    "${knapsack_override[@]}" \
    use_knapsack=true
}

input_mgf=$1
model_checkpoint=$3
run_instanovo_atomic "$input_mgf" "$2" predict_instanovo
