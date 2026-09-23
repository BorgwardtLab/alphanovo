#!/usr/bin/env bash
set -euo pipefail
runner_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_python="$runner_dir/../../../../.venv/bin/python"
source "$runner_dir/../instanovo_atomic.sh"
if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.csv> <checkpoint>" >&2
  exit 64
fi
"$project_python" -m experiments.benchmark.specialist_baselines record InstaNovo-P "$3"
# Never reuse a completed CSV from a different checkpoint and certify it as this run.
if [[ -e "$2" ]]; then
  echo "Refusing to replace existing specialist prediction: $2" >&2
  exit 64
fi
input_mgf=$1
model_checkpoint=$3
export INSTANOVO_SEED=101
knapsack_path=${INSTANOVO_KNAPSACK_PATH:-null}
predict_phospho() {
  local partial=$1
  # Campaign planning selects an explicit cache with the phospho profile.
  # Without one, retain native private graph construction.
  python -m experiments.benchmark.instanovo_seeded predict \
    --config-name instanovo-p \
    --data-path "$input_mgf" --output-path "$partial" \
    --instanovo-model "$model_checkpoint" --no-refinement \
    use_knapsack=true num_beams=5 "knapsack_path=$knapsack_path"
}
run_instanovo_atomic "$input_mgf" "$2" predict_phospho
