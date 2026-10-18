#!/bin/bash
#SBATCH --job-name=anovo_sp
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=160G
#SBATCH --time=48:00:00
#SBATCH --array=0-27%4
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/anovosp_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/anovosp_%A_%a.err
set -uo pipefail
REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
cd "$REPO"
# The manifest is an input, not a property of the driver: the published one covers the three species
# cells, and a run that also spans ptm_holdout's strata supplies its own rather than overwriting it.
MAN=${MAN:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/manifests/alphanovo_species.txt}
line=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$MAN")
CELL="${line%%|*}"; HDF="${line#*|}"; SP=$(basename "$HDF" .hdf)
OUT="/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/predictions/AlphaNovo/$CELL"
echo "=== AlphaNovo $CELL / $SP ($HDF) ==="
# Skip only a parseable, cardinality-matched predictions/metrics publication.
if uv run python -c 'import sys; from pathlib import Path; import h5py; from alphanovo.utils.data import result_artifacts_complete; handle = h5py.File(sys.argv[3], "r"); expected = handle["library/precursor_df/sequence"].shape[0]; handle.close(); raise SystemExit(0 if result_artifacts_complete(Path(sys.argv[1]), sys.argv[2], expected_predictions=expected) else 1)' "$OUT/$SP" "$SP" "$HDF"; then
  echo "already done $SP"
  exit 0
fi
RUNTAG=${RUNTAG:-20260628}
uv run python -m experiments.benchmark.submit dispatch "AlphaNovo:${CELL}:${SP}" --runtag "$RUNTAG"
