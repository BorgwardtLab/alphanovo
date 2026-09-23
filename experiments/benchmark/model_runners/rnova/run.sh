#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <input.mgf> <output.csv>" >&2
  exit 64
fi

workers=${RNOVA_SEQFILL_PROCS:-1}
chunk_size=${RNOVA_CHUNK_SIZE:-2048}
if [[ ! "$workers" =~ ^[1-9][0-9]*$ ]] || [[ ! "$chunk_size" =~ ^[1-9][0-9]*$ ]]; then
  echo "RNoVA worker count and chunk size must be positive integers" >&2
  exit 64
fi
if (( workers == 1 )); then
  exec bash "$PIXI_PROJECT_ROOT/run_isolated.sh" "$1" "$2"
fi
cpus=${SLURM_CPUS_PER_TASK:-$(nproc)}
if (( workers > cpus )); then
  echo "RNoVA workers ($workers) exceed allocated CPUs ($cpus)" >&2
  exit 64
fi

env_dir=$(realpath "$PIXI_PROJECT_ROOT")
root=$(realpath "$env_dir/../../../..")
mgf=$(realpath "$1")
out=$(realpath -m "$2")
pin="${out}.pin"
packed="${out}.packed"
native_runner="$env_dir/run_isolated_pinned.sh"
bash "$native_runner" pin "$mgf" "$pin"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
env -u LD_LIBRARY_PATH PYTHONPATH="$root" "$root/.venv/bin/python" \
  -m experiments.benchmark.rnova_packed \
  "$mgf" "$pin" "$env_dir/runtime_manifest.json" "$native_runner" \
  "$(command -v pixi)" "$root/experiments/benchmark/envs/pixi.toml" "$packed" "$workers" "$chunk_size"

partial="${out}.partial.$$"
trap 'rm -f "$partial" "${partial}.manifest.json"' EXIT
cp "$packed/predictions.csv" "$partial"
env -u LD_LIBRARY_PATH PYTHONPATH="$root" "$root/.venv/bin/python" \
  - "$packed/predictions.csv.manifest.json" "${partial}.manifest.json" "$out" <<'PY'
import sys
from pathlib import Path
from experiments.benchmark.rnova_cache import _read_json, _write_json_atomic

record = _read_json(Path(sys.argv[1]))
record["artifact"]["path"] = str(Path(sys.argv[3]).resolve())
_write_json_atomic(Path(sys.argv[2]), record)
PY
mv -f "${partial}.manifest.json" "${out}.manifest.json"
if ! mv -f "$partial" "$out"; then
  rm -f "${out}.manifest.json"
  exit 1
fi
