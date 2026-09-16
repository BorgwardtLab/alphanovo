#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <input.mgf> <output.csv>" >&2
  exit 64
fi

# The shared pinned runner attests the runtime before discovery and stage five.
exec bash "$PIXI_PROJECT_ROOT/run_isolated.sh" "$1" "$2"
