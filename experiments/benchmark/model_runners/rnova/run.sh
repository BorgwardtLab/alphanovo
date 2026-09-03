#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <input.mgf> <output.csv>" >&2
  exit 64
fi

repo_root="$(cd "$PIXI_PROJECT_ROOT/../../../.." && pwd)"
runtime_manifest="$PIXI_PROJECT_ROOT/runtime_manifest.json"
uv run --offline --frozen --project "$repo_root" \
  python -m experiments.benchmark.rnova_cache \
  validate-runtime "$PIXI_PROJECT_ROOT" "$runtime_manifest"

bash "$PIXI_PROJECT_ROOT/run_isolated.sh" "$1" "$2"
