#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.csv> <checkpoint>" >&2
  exit 64
fi

cd experiments/benchmark/envs/contranovo/src
python -m ContraNovo.ContraNovo \
  --mode=denovo \
  --model="$3" \
  --peak_path="$1" \
  --output="$2"
