#!/bin/bash
#SBATCH -J hla_jbd
#SBATCH -p p.hpcl93
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH -t 3:00:00
#SBATCH --nice=10000
#SBATCH --array=0-90%8
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/logs/hla_jbd_%A_%a.log
# AlphaNovo joint-bidirectional inference over the PXD006939 HLA benchmark, class I and II in one
# array. The manifest carries both classes, so the two arms cannot drift apart in checkpoint,
# contract or code revision -- which is the whole point of the rerun.
#
# The inference contract below is byte-identical to the superseded
# `no_PXD006939_ptm_holdout` HLA campaign (constrained, beam 10, one returned sequence, batch 32,
# multi-objective on, metrics off, speclib off). Only the checkpoint and the code revision move, so
# a difference in the eval tables is attributable to the model rather than to the harness.
#
# ppm, not window: window mode reads per-spectrum isolation-window columns, and no PXD006939 HDF
# carries them. ppm is also what the superseded arm used, so the comparison stays like-for-like.
set -euo pipefail

IMMUNO=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
MANIFEST=$IMMUNO/pxd6939_mleb_runs.tsv
SRC=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/src/alphanovo_jbd_3b9fc6a4f
REV=3b9fc6a4f74029ac7d977501adab72b60872c66a
CKPT=/fs/pool/pool-mann-projects/Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt
ARM=predictions_alphanovo_joint_bidirectional

# The pinned checkout has to outlive the branch it came from. Merging PR #292 deleted
# feat/joint-bidirectional-decoding and took its worktree with it mid-run, failing 94 tasks at
# run.sh exit 64. Assert the revision instead of trusting that the path still resolves.
actual=$(git -C "$SRC" rev-parse HEAD)
if [[ "$actual" != "$REV" ]]; then
  echo "source root is at $actual, expected $REV" >&2
  exit 64
fi
if ! git -C "$SRC" diff --quiet || ! git -C "$SRC" diff --cached --quiet; then
  echo "source root $SRC has uncommitted changes; refusing to attribute results to $REV" >&2
  exit 64
fi
[[ -s "$CKPT" ]] || { echo "missing checkpoint $CKPT" >&2; exit 64; }

# Manifest columns: hla_class, rawbase, hdf, n_spectra. Row 1 is the header, so task 0 is line 2.
row=$(awk -F'\t' -v i="$SLURM_ARRAY_TASK_ID" 'NR == i + 2' "$MANIFEST")
[[ -n "$row" ]] || { echo "no manifest row for array task $SLURM_ARRAY_TASK_ID" >&2; exit 0; }
IFS=$'\t' read -r CLS RAWBASE HDF NSPEC <<<"$row"

case "$CLS" in
  I) BENCH=$IMMUNO/pxd6939_hla1_bench ;;
  II) BENCH=$IMMUNO/pxd6939_bench ;;
  *) echo "unknown hla_class '$CLS' for $RAWBASE" >&2; exit 64 ;;
esac
OUT=$BENCH/$ARM
mkdir -p "$OUT" "$IMMUNO/logs"
[[ -s "$HDF" ]] || { echo "missing HDF $HDF" >&2; exit 64; }

# Resumable, and strict about what counts as done: a complete run writes exactly one row per
# manifest spectrum, so a shorter file is a partial write from a killed task, not a finished one.
CSV=$OUT/${RAWBASE}_predictions.csv
if [[ -s "$CSV" ]]; then
  have=$(($(wc -l <"$CSV") - 1))
  if [[ "$have" -eq "$NSPEC" ]]; then
    echo "already complete: $RAWBASE ($have rows)"
    exit 0
  fi
  echo "incomplete output for $RAWBASE ($have/$NSPEC rows), recomputing"
fi

export TQDM_DISABLE=1
cd "$SRC"
uv run --offline --frozen python scripts/inference.py \
  "hydra.run.dir=$OUT.hydra/$RAWBASE" \
  "inference.model.checkpoint=$CKPT" \
  "inference.peak_path=$HDF" \
  "inference.output_path=$OUT" \
  inference.precursor_match_mode=ppm \
  inference.save_speclib=false \
  inference.compute_metrics=false \
  model.varlen=false \
  model.prediction_method=constrained \
  model.n_beams=10 \
  model.num_return_sequences=1 \
  data.dataset_type=in_memory \
  training.multi_objective.enabled=true \
  loaders.val_batch_size=32 \
  logs.wandb.enable=false \
  logs.comet.enable=false

rows=$(($(wc -l <"$CSV") - 1))
if [[ "$rows" -ne "$NSPEC" ]]; then
  echo "row count mismatch for $RAWBASE: wrote $rows, manifest says $NSPEC" >&2
  exit 65
fi
echo "$(date +%H:%M:%S) done $RAWBASE ($rows rows)"
