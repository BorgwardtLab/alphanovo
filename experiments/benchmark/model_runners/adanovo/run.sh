#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.mztab> <checkpoint>" >&2
  exit 64
fi

cd experiments/benchmark/envs/adanovo/adanovo_v1
python adanovo.py \
  --mode=denovo \
  --model="$3" \
  --peak_path="$1" \
  --config=config.yaml \
  --output="$2"
