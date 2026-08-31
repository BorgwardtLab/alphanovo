#!/bin/bash
#SBATCH --job-name=mp_verify_gate
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

# Cohort-completeness gate between inference and the confirming searches.
#
# It exists because the searches must not start on a partial cohort. Chaining them directly on
# the inference arrays with afterok would block on any single task failing, and with afterany
# they would happily search whatever landed. This runs afterany, then fails loudly and names
# the missing runs, so an incomplete cohort is a stopped chain with a diagnosis rather than a
# summary computed over 44 of 48 runs.
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the inference output directory}"
RUN_LIST="${RUN_LIST:?set RUN_LIST to a file of run stems, one per line}"
cd "$REPO"

missing=()
empty=()
while read -r run; do
    csv="$PREDICTIONS_DIR/${run}_predictions.csv"
    if [[ ! -f "$csv" ]]; then
        missing+=("$run")
    elif [[ ! -s "$csv" ]]; then
        empty+=("$run")
    fi
done < "$RUN_LIST"

total=$(wc -l < "$RUN_LIST")
echo "cohort: $((total - ${#missing[@]} - ${#empty[@]}))/$total prediction files present and non-empty"
if (( ${#missing[@]} || ${#empty[@]} )); then
    (( ${#missing[@]} )) && printf 'missing: %s\n' "${missing[@]}" >&2
    (( ${#empty[@]} )) && printf 'empty: %s\n' "${empty[@]}" >&2
    echo "cohort incomplete; resubmit the failed inference tasks before searching" >&2
    exit 1
fi

# A prediction file that parses but carries no top-beam rows would search as an empty database.
uv run --no-sync python - "$PREDICTIONS_DIR" "$RUN_LIST" <<'PY'
import sys
from pathlib import Path

import pandas as pd

predictions_dir, run_list = Path(sys.argv[1]), Path(sys.argv[2])
runs = run_list.read_text().split()
rows = 0
for run in runs:
    frame = pd.read_csv(predictions_dir / f"{run}_predictions.csv", usecols=["score", "beam_rank"])
    kept = int(((frame["beam_rank"] == 0) & (frame["score"] >= 0.9)).sum())
    assert kept > 0, f"{run}: no top-beam rows at score>=0.9, nothing to search"
    rows += kept
print(f"{len(runs)} runs carry {rows:,} confident top-beam rows in total")
PY
