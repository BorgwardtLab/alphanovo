#!/bin/bash
#SBATCH --job-name=mp_infer_convert
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%A_%a.log
set -euo pipefail

# mzML -> HDF for the runs a rerun of inference needs. The July 2026 cohort's converted
# inputs were deleted after that run (only the exported SpecLibs remain beside the
# prediction CSVs), so any rerun starts here rather than from an existing HDF directory.
#
# The array indexes RUN_LIST, one run per task. Keep the --array range in step with the
# line count of that file: `--array=0-$(($(wc -l < RUN_LIST) - 1))%16`.
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to the rerun output directory}"
RUN_LIST="${RUN_LIST:?set RUN_LIST to a file of run stems, one per line}"
MZML_DIR="${MZML_DIR:-/fs/pool/pool-mann-projects/Peter/Masters_Thesis_RAW_files}"
HDF_DIR="$OUTPUT_ROOT/hdf"
cd "$REPO"
mkdir -p "$HDF_DIR"

mapfile -t RUNS < "$RUN_LIST"
RUN="${RUNS[$SLURM_ARRAY_TASK_ID]}"
MZML="$MZML_DIR/$RUN.mzML"
HDF="$HDF_DIR/$RUN.hdf"

test -s "$MZML" || { echo "missing mzML: $MZML" >&2; exit 1; }
if [[ -s "$HDF" ]]; then
    echo "SKIP: $HDF already exists"
    exit 0
fi

echo "converting $MZML -> $HDF"
uv run --no-sync python -m alphanovo.utils.converters.mzml_to_speclib "$MZML" -o "$HDF_DIR" -j 1
test -s "$HDF" || { echo "converter wrote no $HDF" >&2; exit 1; }
