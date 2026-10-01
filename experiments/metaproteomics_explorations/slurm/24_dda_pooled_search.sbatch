#!/bin/bash -l
#SBATCH --job-name=mp_pooled_search
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%j.log
set -euo pipefail

# One pooled search over the whole analysed cohort. build-fasta appends every analysed run's
# filtered predictions to the SPACE basis (uhgp90: UHGP-90 + human + cRAP) and, for a space
# with a depth-two screen, drops the appended entries the merged screen table reaches; run
# `build-fasta --unscreened`, 25_depth2_screen.sbatch and 26_depth2_screen_merge.sbatch
# first or build-fasta fails on the missing table. add-decoys formats
# the target+decoy database, manifest places every analysed mzML in one FragPipe experiment, and
# the headless FragPipe run below writes verification/search/<SPACE>/<experiment>/psm.tsv, which
# figures.py reads as the taxonomic peptide population's support. Per-run attribution survives
# through the spectrum-file column of psm.tsv. A sliced basis is split by MSFragger's own
# msfragger_pep_split.py, which FragPipe drives when --config-python names an interpreter with
# numpy and pandas; the repository's is passed.
#
# Set FROZEN_ANALYSIS=1 to search a fully validated root whose PROVENANCE.json was written by
# an older cli.py; the root's artifacts are revalidated first.
REPO="${REPO:?set REPO to a stable AlphaNovo checkout, not a feature worktree}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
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
SPACE="${SPACE:-uhgp90}"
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
PYTHON_BIN="$(cd "$REPO" && uv run --no-sync python -c 'import sys; print(sys.executable)')"
cd "$SEARCH_DIR"
"$FRAGPIPE_ROOT/bin/fragpipe" --headless --config-python "$PYTHON_BIN" \
  --workflow "$SEARCH_DIR/$SPACE.workflow" \
  --manifest "$SEARCH_DIR/$SPACE.fp-manifest" \
  --workdir "$SEARCH_DIR" \
  --config-tools-folder "$FRAGPIPE_ROOT/tools" \
  --ram "$RAM_GB" --threads "$SLURM_CPUS_PER_TASK"

test -f "$SEARCH_DIR/stool/psm.tsv" || { echo "pooled search produced no $SEARCH_DIR/stool/psm.tsv" >&2; exit 1; }
echo "pooled $SPACE search complete: $(wc -l < "$SEARCH_DIR/stool/psm.tsv") psm.tsv lines"
