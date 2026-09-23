#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.tsv> <checkpoint>" >&2
  exit 64
fi
runner_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_python="$runner_dir/../../../../.venv/bin/python"
exec "$project_python" -m experiments.benchmark.specialist_baselines run-prime \
  "$1" "$2" "$3" --runtime-python "$CONDA_PREFIX/bin/python"
