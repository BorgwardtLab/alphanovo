#!/bin/bash
#SBATCH --job-name=convert_winnow
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=convert_winnow_%j.out
#SBATCH --error=convert_winnow_%j.err
set -euo pipefail

WORKTREE="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat_new_benchmark"
DATA_ROOT="/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data"
SPLITS_DIR="${DATA_ROOT}/winnow_splits"
HDF_DIR="${SPLITS_DIR}/hdf"
SCRIPT="${WORKTREE}/experiments/new_benchmark/01_data_preparation/convert_parquet_to_hdf.py"

cd "${WORKTREE}"

echo "=== Winnow Parquet -> HDF Conversion ==="
echo "Start: $(date)"
echo "Node: $(hostname)"

# Phase 0: Re-index InstaNovo beam CSVs
echo ""
echo "--- Phase 0: Re-indexing InstaNovo beam CSVs ---"
uv run python experiments/new_benchmark/01_data_preparation/reindex_instanovo_beams.py reindex \
    --input-dir "${SPLITS_DIR}" \
    --output-dir "${SPLITS_DIR}/reindexed" \
    --validate

# Phase 1: Convert parquet to HDF
# General splits: split by source_dataset (one HDF per dataset)
for SPLIT in general_train general_val general_test; do
    PARQUET="${SPLITS_DIR}/${SPLIT}.parquet"
    if [ ! -f "${PARQUET}" ]; then
        echo "WARN: ${PARQUET} not found, skipping"
        continue
    fi
    echo ""
    echo "--- Converting ${SPLIT} (split by dataset) ---"
    uv run python "${SCRIPT}" convert \
        --parquet "${PARQUET}" \
        --output-dir "${HDF_DIR}/${SPLIT}/" \
        --split-by-dataset
done

# Single-dataset splits: chunk by 50K spectra
for SPLIT in helaqc_labelled helaqc_raw_less_train celegans_labelled celegans_raw immuno2_labelled immuno2_raw; do
    PARQUET="${SPLITS_DIR}/${SPLIT}.parquet"
    if [ ! -f "${PARQUET}" ]; then
        echo "WARN: ${PARQUET} not found, skipping"
        continue
    fi
    echo ""
    echo "--- Converting ${SPLIT} (chunked) ---"
    uv run python "${SCRIPT}" convert \
        --parquet "${PARQUET}" \
        --output-dir "${HDF_DIR}/${SPLIT}/" \
        --chunk-size 50000
done

echo ""
echo "=== Conversion complete ==="
echo "End: $(date)"

# Summary
echo ""
echo "--- HDF file summary ---"
for SPLIT_DIR in "${HDF_DIR}"/*/; do
    SPLIT_NAME=$(basename "${SPLIT_DIR}")
    N_FILES=$(find "${SPLIT_DIR}" -name "*.hdf" | wc -l)
    echo "  ${SPLIT_NAME}: ${N_FILES} HDF files"
done
