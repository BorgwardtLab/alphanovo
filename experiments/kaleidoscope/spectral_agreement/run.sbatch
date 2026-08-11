#!/bin/bash
#SBATCH --job-name=spectral-agreement
#SBATCH --partition=p.hpcl91
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
# The 108-precursor cohort used 0.80 GiB and 2:03; selection caps a run at 8,000 rows.
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=spectral_agreement_%j.out
#SBATCH --error=spectral_agreement_%j.err
set -euo pipefail

: "${COHORT_RESULTS:?set COHORT_RESULTS to cohort_psm_results.parquet}"
: "${MANIFEST:?set MANIFEST to the cohort run manifest}"
: "${OUT:?set OUT to a new result directory}"

REPO="${SPECTRAL_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"

if [[ -e "$OUT" ]]; then
  echo "FATAL: immutable output path already exists: $OUT" >&2
  exit 1
fi
OUT_PARENT=$(dirname "$OUT")
mkdir -p "$OUT_PARENT"
STAGED_OUT=$(mktemp -d "$OUT_PARENT/.spectral-agreement.XXXXXX.tmp")
cleanup() {
  rm -rf -- "$STAGED_OUT"
}
trap cleanup EXIT

PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" uv run --script --python 3.11 \
  experiments/kaleidoscope/spectral_agreement/score.py \
  --cohort-results "$COHORT_RESULTS" \
  --manifest "$MANIFEST" \
  --out-dir "$STAGED_OUT"

uv run python -m experiments.kaleidoscope.spectral_agreement.summarize \
  --scored-tsv "$STAGED_OUT/spectral_agreement.tsv" \
  --cohort-results "$COHORT_RESULTS" \
  --manifest "$MANIFEST" \
  --out-dir "$STAGED_OUT"

for artifact in spectral_agreement.tsv validation_summary.json spectral_agreement.png spectral_agreement.pdf; do
  [[ -f "$STAGED_OUT/$artifact" ]] || { echo "FATAL: missing output artifact: $artifact" >&2; exit 1; }
done
[[ ! -e "$OUT" ]] || { echo "FATAL: immutable output path appeared during the run: $OUT" >&2; exit 1; }
mv -T "$STAGED_OUT" "$OUT"
trap - EXIT
