#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.csv> <checkpoint>" >&2
  exit 64
fi

abspath() {
  if [[ "$1" = /* ]]; then
    printf '%s\n' "$1"
  else
    printf '%s/%s\n' "$PWD" "$1"
  fi
}

mgf=$(abspath "$1")
out=$(abspath "$2")
checkpoint=$3
source_dir="$PIXI_PROJECT_ROOT/denovo/RefineNovo"
if [[ "$checkpoint" != /* ]]; then
  checkpoint="$source_dir/$checkpoint"
fi

work_root=${TMPDIR:-/tmp}
mkdir -p "$work_root" "$(dirname "$out")"
work_dir=$(mktemp -d "$work_root/refinenovo.XXXXXX")
partial="$(dirname "$out")/.$(basename "$out").partial.$$"
cleanup() {
  rm -rf "$work_dir"
  rm -f "$partial"
}
trap cleanup EXIT
config_args=()
if [[ -n "${REFINENOVO_PREDICT_BATCH_SIZE:-}" ]]; then
  if [[ ! "$REFINENOVO_PREDICT_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "REFINENOVO_PREDICT_BATCH_SIZE must be a positive integer" >&2
    exit 64
  fi
  config="$work_dir/config.yaml"
  cp "$source_dir/RefineNovo/config.yaml" "$config"
  if [[ $(grep -c '^predict_batch_size:' "$config") -ne 1 ]]; then
    echo "RefineNovo config must define predict_batch_size exactly once" >&2
    exit 1
  fi
  sed -E -i "s/^predict_batch_size:.*/predict_batch_size: $REFINENOVO_PREDICT_BATCH_SIZE/" "$config"
  config_args=(--config="$config")
fi

# The imputer is staged before inference. Loading the compiled
# artifact directly avoids ninja rewriting it when a frozen environment moves;
# pinning CUDA architectures alone cannot make a JIT cache immutable.
# Retain the author's CUDA toolkit availability for its separate CuPy decoder.
module load cuda/12.8 2>/dev/null || true
if ! command -v nvcc >/dev/null 2>&1 && [[ -z "${CUDA_HOME:-}" ]]; then
  for cuda_root in /mpcdf/soft/SLE_15/packages/x86_64/cuda/12.8.1 \
                   /fs/pool/pool-hartout/.software/cuda/128/toolkit; do
    if [[ -x "$cuda_root/bin/nvcc" ]]; then
      export CUDA_HOME="$cuda_root"
      export PATH="$cuda_root/bin:$PATH"
      break
    fi
  done
fi
cd "$work_dir"
PYTHONPATH="$source_dir:$PIXI_PROJECT_ROOT/../../../..${PYTHONPATH:+:$PYTHONPATH}" \
  python -B -m experiments.benchmark.refinenovo_native run -- \
    --mode=denovo \
    --peak_path="$mgf" \
    --model="$checkpoint" \
    "${config_args[@]}" \
    --output="$out"
python "$PIXI_PROJECT_ROOT/../../refinenovo_to_csv.py" "$work_dir/denovo_LAUD.txt" "$partial"
mv -f "$partial" "$out"
