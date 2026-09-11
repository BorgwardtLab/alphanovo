#!/bin/bash -l
#SBATCH --job-name=mp_pooled_preds
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

# One pooled predictions-only search over the whole analysed cohort. build-fasta appends every
# analysed run's filtered predictions to cRAP, add-decoys formats the target+decoy database,
# manifest places every analysed mzML in one FragPipe experiment, and the headless FragPipe
# run below writes verification/search/preds/<experiment>/psm.tsv, which figures.py reads as
# the taxonomic peptide population's support. Per-run attribution survives through the
# spectrum-file column of psm.tsv.
#
# Set FROZEN_ANALYSIS=1 to search a fully validated root whose PROVENANCE.json was written by
# an older cli.py; the root's artifacts are revalidated first.
REPO="${REPO:?set REPO to a stable AlphaNovo checkout, not a feature worktree}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the prediction CSV directory}"
MZML_DIR="${MZML_DIR:?set MZML_DIR to the directory holding every analysed mzML}"
FROZEN_ANALYSIS="${FROZEN_ANALYSIS:-0}"
case "$FROZEN_ANALYSIS" in
  0) FROZEN_ANALYSIS_FLAG="--no-frozen-analysis" ;;
  1) FROZEN_ANALYSIS_FLAG="--frozen-analysis" ;;
  *) echo "FROZEN_ANALYSIS must be 0 or 1, got $FROZEN_ANALYSIS" >&2; exit 2 ;;
esac
RAM_GB="${RAM_GB:-160}"
JAVA_MODULE="${JAVA_MODULE:-java/jdk-17}"
module load "$JAVA_MODULE"
JAVA_HOME="$(dirname "$(dirname "$(command -v java)")")"
export JAVA_HOME
test -x "$JAVA_HOME/bin/java" || { echo "$JAVA_MODULE did not provide a usable JAVA_HOME" >&2; exit 1; }

FRAGPIPE_ROOT=/fs/pool/pool-mann-projects/Peter/FragPipe-22.0-new/fragpipe
SPACE=preds
SEARCH_DIR="$OUTPUT_ROOT/verification/search/$SPACE"

cd "$REPO"
DDA="uv run --no-sync python -m experiments.metaproteomics_explorations.dda_verification"
$DDA build-fasta --space "$SPACE" --output-root "$OUTPUT_ROOT" --predictions-dir "$PREDICTIONS_DIR" "$FROZEN_ANALYSIS_FLAG"
$DDA add-decoys --space "$SPACE" --output-root "$OUTPUT_ROOT"
$DDA manifest --space "$SPACE" --output-root "$OUTPUT_ROOT" --mzml-dir "$MZML_DIR" "$FROZEN_ANALYSIS_FLAG"

# FragPipe writes its own settings under the user's home; point it at the search directory so
# a quota-bound home fileset cannot fail the search.
FRAGPIPE_HOME="$SEARCH_DIR/fragpipe_home"
mkdir -p "$FRAGPIPE_HOME"
export JAVA_OPTS="${JAVA_OPTS:-} -Duser.home=$FRAGPIPE_HOME"
cd "$SEARCH_DIR"
"$FRAGPIPE_ROOT/bin/fragpipe" --headless \
  --workflow "$SEARCH_DIR/$SPACE.workflow" \
  --manifest "$SEARCH_DIR/$SPACE.fp-manifest" \
  --workdir "$SEARCH_DIR" \
  --config-tools-folder "$FRAGPIPE_ROOT/tools" \
  --ram "$RAM_GB" --threads "$SLURM_CPUS_PER_TASK"

test -f "$SEARCH_DIR/stool/psm.tsv" || { echo "pooled search produced no $SEARCH_DIR/stool/psm.tsv" >&2; exit 1; }
echo "pooled $SPACE search complete: $(wc -l < "$SEARCH_DIR/stool/psm.tsv") psm.tsv lines"
