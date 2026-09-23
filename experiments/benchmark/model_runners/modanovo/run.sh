#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.mztab> <checkpoint>" >&2
  exit 64
fi

config_args=()
batch_config=
cleanup() {
  [[ -z "$batch_config" ]] || rm -f "$batch_config"
}
trap cleanup EXIT

if [[ -n "${MODANOVO_PREDICT_BATCH_SIZE:-}" ]]; then
  if [[ ! "$MODANOVO_PREDICT_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "MODANOVO_PREDICT_BATCH_SIZE must be a positive integer" >&2
    exit 64
  fi
  batch_config=$(mktemp "${TMPDIR:-/tmp}/modanovo-config.XXXXXX.yaml")
  python -c 'import sys, yaml; from modanovo.config import Config; Config.copy_default(sys.argv[1]); path = sys.argv[1]; config = yaml.safe_load(open(path)); config["predict_batch_size"] = int(sys.argv[2]); yaml.safe_dump(config, open(path, "w"), sort_keys=False)' \
    "$batch_config" "$MODANOVO_PREDICT_BATCH_SIZE"
  config_args=(--config "$batch_config")
fi

# Empty peak arrays must raise into the native parser, not read outside Numba buffers.
export NUMBA_BOUNDSCHECK=1

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 modanovo sequence \
  -o "$2" \
  --model "$3" \
  "${config_args[@]}" \
  "$1"
