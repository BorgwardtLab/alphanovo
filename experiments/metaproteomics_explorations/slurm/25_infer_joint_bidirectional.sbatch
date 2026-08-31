#!/bin/bash
#SBATCH --job-name=mp_infer_jbd
#SBATCH --partition=p.hpcl91
#SBATCH --exclude=hpcl9101
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x_%A_%a.log
set -euo pipefail

# De novo inference over one run's spectra, one array task per run.
#
# Decoding settings are the July 2026 cohort's, so a difference against
# alphanovo_inference_2026_07_03 is attributable to the checkpoint: beam 10, constrained,
# window precursor matching, in-memory dataset, h100 loader preset. num_return_sequences
# stays at its default of 1, which for a joint bidirectional checkpoint means the fused
# best of the two decode directions -- one row per spectrum, matching the July CSVs.
#
# hpcl9101 is excluded because the gpu:h100 gres only exists on hpcl9102/03/04; that node
# carries MIG slices instead.
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to the rerun output directory}"
RUN_LIST="${RUN_LIST:?set RUN_LIST to a file of run stems, one per line}"
CKPT="${CKPT:-/fs/pool/pool-mann-projects/Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt}"
BATCH="${BATCH:-64}"
HDF_DIR="$OUTPUT_ROOT/hdf"
cd "$REPO"

mapfile -t RUNS < "$RUN_LIST"
RUN="${RUNS[$SLURM_ARRAY_TASK_ID]}"
HDF="$HDF_DIR/$RUN.hdf"
CSV="$OUTPUT_ROOT/${RUN}_predictions.csv"

test -s "$HDF" || { echo "missing HDF: $HDF -- run 24_infer_convert.sbatch first" >&2; exit 1; }
# Resume on the marker, not on the CSV: inference writes the CSV non-atomically, so a
# truncated file from a killed task must re-run rather than SKIP.
if [[ -f "$CSV.done" ]]; then
    echo "SKIP: $CSV already complete"
    exit 0
fi

echo "inferring on $HDF -> $OUTPUT_ROOT"
uv run --no-sync python scripts/inference.py \
    inference.model.checkpoint="$CKPT" \
    inference.peak_path="$HDF" \
    inference.output_path="$OUTPUT_ROOT" \
    model.n_beams=10 \
    model.prediction_method=constrained \
    model.varlen=false \
    inference.precursor_match_mode=window \
    data.dataset_type=in_memory \
    loaders=h100 \
    loaders.val_batch_size="$BATCH" \
    compute.n_workers=4
test -s "$CSV" || { echo "inference wrote no $CSV" >&2; exit 1; }
touch "$CSV.done"
