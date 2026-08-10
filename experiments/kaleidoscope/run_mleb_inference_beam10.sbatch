#!/bin/bash
#SBATCH --job-name=anovo_kscope_beam10
#SBATCH --partition=p.hpcl94g,p.hpcl91
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Request the GPU by type, not just count. p.hpcl91 contains one node (hpcl9101) whose only GPUs
# are MIG slices, and a bare `gpu:1` there yields a h100_pcie_2g.20gb -- two sevenths of a card.
# Measured on this run: 63,914 spectra at ten candidates took 56 minutes to decode on that slice.
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --array=0-25
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_mleb_05396_beam10/logs/%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_mleb_05396_beam10/logs/%A_%a.err
# Re-predict the same 26 runs as run_mleb_inference.sbatch, keeping all ten beam candidates per
# spectrum instead of only the top one.
#
# Why: Kaleidoscope's decoy is a reversed genome, so target and decoy differ in where a peptide was
# found, not in the peptide. With one candidate per spectrum nothing competes, and every measured
# spectrum-reading feature separates target from decoy at AUC 0.44-0.51 (.context/rescore/FINDINGS.md).
# pXg (Choi & Paek, MCP 2024) keeps the top ten de novo candidates, which restores competition
# between interpretations of one spectrum. That is the difference this run supplies.
#
# Decode cost is unchanged: the shipped run already searched with `n_beams=10` and then discarded
# nine candidates at `num_return_sequences=1`. Only the speclib export, the CSV, and everything
# downstream grow tenfold.
#
# This launcher runs from the feat/custom_prism worktree, not feat/data_bootstrapping. The two trees
# decode identically -- data_bootstrapping's diff is confined to TrainingMixin, the streaming
# datamodule, and an I/L refactor that preserves behaviour -- but only custom_prism joins bags on
# (spec_idx, beam_rank). data_bootstrapping keys that join on spec_idx alone, where ten rows per
# spectrum collapse through `.to_dict()` and every beam silently inherits one arbitrary beam's bag.
set -euo pipefail

if (( $# != 0 )); then
  echo "FATAL: this launcher accepts no positional arguments" >&2
  exit 64
fi

readonly REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/custom_prism
readonly SOURCE_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_mleb_05396
readonly PRED_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_mleb_05396_beam10
readonly MANIFEST="$SOURCE_ROOT/runs.tsv"
readonly CHECKPOINT=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/models/alphanovo_mleb_05396/model-epoch07-step058144-peprecall0.5396.ckpt
readonly RUNS=26
readonly BEAMS=10

prediction_provenance_valid() {
  uv run --offline --frozen python -c '
import sys
from pathlib import Path

from alphanovo.utils.prediction_provenance import content_file_identity
from kaleidoscope.prediction_validation import validate_prediction_provenance

prediction_csv = Path(sys.argv[1])
spectrum_hdf = Path(sys.argv[2])
validate_prediction_provenance(
    prediction_csv,
    content_file_identity(prediction_csv),
    content_file_identity(spectrum_hdf),
)
' "$1" "$2"
}

readonly TASK_ID="${SLURM_ARRAY_TASK_ID:?submit this launcher as its declared SLURM array}"
if [[ ! "$TASK_ID" =~ ^[0-9]+$ ]] || (( TASK_ID >= RUNS )); then
  echo "FATAL: SLURM_ARRAY_TASK_ID must be in [0, $((RUNS - 1))], got '$TASK_ID'" >&2
  exit 64
fi
[[ -f "$MANIFEST" ]] || { echo "FATAL: missing run manifest: $MANIFEST" >&2; exit 1; }
readonly MANIFEST_RUNS=$(( $(wc -l < "$MANIFEST") - 1 ))
if (( MANIFEST_RUNS != RUNS )); then
  echo "FATAL: manifest has $MANIFEST_RUNS runs but the array is sized for $RUNS; resize both together" >&2
  exit 1
fi

IFS=$'\t' read -r COHORT SAMPLE HDF RAWBASE SPECTRA < <(sed -n "$((TASK_ID + 2))p" "$MANIFEST")
readonly COHORT SAMPLE HDF RAWBASE SPECTRA

[[ "$SPECTRA" =~ ^[1-9][0-9]*$ ]] || {
  echo "FATAL: manifest row $TASK_ID has invalid n_spectra: '$SPECTRA'" >&2
  exit 1
}
readonly EXPECTED_ROWS=$(( SPECTRA * BEAMS ))

readonly OUTPUT_DIR="$PRED_ROOT/$COHORT"
readonly OUTPUT="$OUTPUT_DIR/${RAWBASE}_predictions.csv"
readonly HYDRA_DIR="$PRED_ROOT/logs/hydra/$COHORT/$SAMPLE/${SLURM_ARRAY_JOB_ID}_${TASK_ID}"

[[ -f "$CHECKPOINT" ]] || { echo "FATAL: missing checkpoint: $CHECKPOINT" >&2; exit 1; }
[[ -f "$HDF" ]] || { echo "FATAL: missing run HDF: $HDF" >&2; exit 1; }
cd "$REPO"

# Inference writes the decode before enriching it, so complete row count alone is not a restart
# certificate. Only a full bag-enriched CSV with provenance bound to this CSV and HDF can be skipped;
# a complete but uncertified output is safe to replace because inference rewrites the whole file.
if [[ -e "$OUTPUT" ]]; then
  [[ -f "$OUTPUT" ]] || { echo "FATAL: output path is not a regular file: $OUTPUT" >&2; exit 1; }
  EXISTING_ROWS=$(( $(wc -l < "$OUTPUT") - 1 ))
  read -r EXISTING_HEADER < "$OUTPUT" || EXISTING_HEADER=
  if (( EXISTING_ROWS == EXPECTED_ROWS )) && [[ ",${EXISTING_HEADER}," == *",sequence_with_bags,"* ]]; then
    if prediction_provenance_valid "$OUTPUT" "$HDF"; then
      echo "SKIP: certified complete output for $COHORT/$SAMPLE ($EXISTING_ROWS/$EXPECTED_ROWS rows, bags present): $OUTPUT"
      exit 0
    fi
    echo "REDO: $COHORT/$SAMPLE has complete rows but missing or stale provenance; rerunning: $OUTPUT"
  elif (( EXISTING_ROWS == EXPECTED_ROWS )); then
    # Every spectrum decoded but the export did not finish. Inference rewrites the whole file, so
    # redoing it is safe, and re-decoding is the only way back to a file that carries bags.
    echo "REDO: $COHORT/$SAMPLE has a complete decode with no bags; rerunning: $OUTPUT"
  else
    echo "FATAL: refusing to overwrite truncated output for $COHORT/$SAMPLE ($EXISTING_ROWS/$EXPECTED_ROWS rows): $OUTPUT" >&2
    exit 1
  fi
fi

mkdir -p "$OUTPUT_DIR" "$HYDRA_DIR" "$PRED_ROOT/logs"
export TQDM_DISABLE=1
echo "RUN: array=$TASK_ID cohort=$COHORT sample=$SAMPLE run=$RAWBASE spectra=$SPECTRA beams=$BEAMS expected_rows=$EXPECTED_ROWS output=$OUTPUT"

uv run --offline --frozen python scripts/inference.py \
  "hydra.run.dir=$HYDRA_DIR" \
  "inference.model.checkpoint=$CHECKPOINT" \
  "inference.peak_path=$HDF" \
  "inference.output_path=$OUTPUT_DIR" \
  inference.save_speclib=true \
  inference.compute_metrics=false \
  model.varlen=false \
  model.prediction_method=constrained \
  "model.n_beams=$BEAMS" \
  "model.num_return_sequences=$BEAMS" \
  data.dataset_type=in_memory \
  training.multi_objective.enabled=true \
  loaders.val_batch_size=32 \
  compute.n_workers=8 \
  logs.wandb.enable=false \
  logs.comet.enable=false

[[ -f "$OUTPUT" ]] || { echo "FATAL: AlphaNovo did not create $OUTPUT" >&2; exit 1; }
ACTUAL_ROWS=$(( $(wc -l < "$OUTPUT") - 1 ))
if (( ACTUAL_ROWS != EXPECTED_ROWS )); then
  echo "FATAL: output row mismatch for $COHORT/$SAMPLE ($ACTUAL_ROWS/$EXPECTED_ROWS): $OUTPUT" >&2
  exit 1
fi
read -r OUTPUT_HEADER < "$OUTPUT"
if [[ ",${OUTPUT_HEADER}," != *",sequence_with_bags,"* ]]; then
  echo "FATAL: $OUTPUT has no sequence_with_bags column; the speclib export did not finish" >&2
  exit 1
fi
if ! prediction_provenance_valid "$OUTPUT" "$HDF"; then
  echo "FATAL: output provenance is missing, stale, or bound to another source: $OUTPUT" >&2
  exit 1
fi
echo "DONE: $COHORT/$SAMPLE ($ACTUAL_ROWS/$EXPECTED_ROWS rows): $OUTPUT"
