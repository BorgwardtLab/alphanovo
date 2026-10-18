#!/bin/bash
#SBATCH --job-name=bench_prep
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/prep_%x_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/prep_%x_%j.err
set -uo pipefail
REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
cd "$REPO"
uv run python - "$MGFDIR" "$OUT" <<'PY'
import sys
from pathlib import Path
from experiments.benchmark.preprocess import mgf_to_hdf
mgfdir, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
mgfs = sorted(mgfdir.glob("*.mgf"))
print(f"converting {len(mgfs)} MGFs -> {out}", flush=True)
for mgf in mgfs:
    dst = out / f"{mgf.stem}.hdf"
    if dst.exists(): print("skip", mgf.name, flush=True); continue
    try:
        mgf_to_hdf(mgf, dst); print("ok", mgf.name, flush=True)
    except Exception as e:  # noqa: BLE001
        print("FAIL", mgf.name, repr(e)[:200], flush=True)
PY
