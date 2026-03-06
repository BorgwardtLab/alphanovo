#!/usr/bin/env bash
# Copy benchmark data from temporary worktree to permanent shared storage.
# Excludes intermediate files that can be regenerated.
#
# Usage: bash experiments/new_benchmark/copy_to_permanent.sh

set -euo pipefail

SRC="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data"
DST="/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data"

EXCLUDE_ARGS=(
    --exclude='mzml/'
    --exclude='ptcm_input/'
    --exclude='ptcm_input_*/'
    --exclude='ptcm_predicted/'
    --exclude='ptcm_predicted_*/'
    --exclude='hdf_chunks*/'
    --exclude='logs/'
    --exclude='mlp_*/'
    --exclude='*noconstraint*'
    --exclude='conversion_cache/'
)

DATASETS=(
    monodelphis
    chromera_velia
    neurospora_crassa
    oryzias_latipes
    phaeodactylum_tricornutum
)

for ds in "${DATASETS[@]}"; do
    echo "========================================"
    echo "Copying $ds ..."
    echo "========================================"
    rsync -av --progress "${EXCLUDE_ARGS[@]}" "$SRC/$ds/" "$DST/$ds/"
    echo
done

# Top-level dirs
echo "Copying combined_analysis..."
rsync -av --progress "$SRC/combined_analysis/" "$DST/combined_analysis/"

echo "Copying combined_analysis_rope..."
rsync -av --progress "$SRC/combined_analysis_rope/" "$DST/combined_analysis_rope/"

echo "Copying shared..."
rsync -av --progress "$SRC/shared/" "$DST/shared/"

echo
echo "Done. Total size:"
du -sh "$DST"
