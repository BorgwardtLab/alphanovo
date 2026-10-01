#!/bin/bash -l
#SBATCH --job-name=mp_perrun
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%A_%a.log
set -euo pipefail

# One search per run. That run's own de novo predictions are appended to a basis, so every
# PSM is same-run evidence by construction.
#
# Independent searches fan out as array tasks. Each owns its directory, so no philosopher
# workspace is shared. The per-run command takes the slice count from its search space, so a
# `uhgp90` task runs MSFragger's database split while `preds` and `human` search unsliced.
#
# Set SPACE=human or SPACE=uhgp90 and AUGMENTED=0 or 1 to build the completion-bound AN- or
# AN+ cohort over that basis. The per-run command owns database construction, FragPipe
# execution, validation, and atomic completion publication for either selection.
#
# The #SBATCH resources above fit the human basis. The UHGP-90 basis needs a large-memory
# node: override them on the sbatch command line (--partition, --mem, --cpus-per-task,
# --time) and set RAM_GB to the MSFragger heap that allocation allows.
SPACE="${SPACE:-preds}"
AUGMENTED="${AUGMENTED:-1}"
case "$AUGMENTED" in
  0)
    ARM="${SPACE}_standard"
    AUGMENTED_FLAG="--no-augmented"
    ;;
  1)
    ARM="$SPACE"
    AUGMENTED_FLAG="--augmented"
    ;;
  *)
    echo "AUGMENTED must be 0 or 1, got $AUGMENTED" >&2
    exit 2
    ;;
esac
FROZEN_ANALYSIS="${FROZEN_ANALYSIS:-0}"
case "$FROZEN_ANALYSIS" in
  0)
    FROZEN_ANALYSIS_FLAG="--no-frozen-analysis"
    ;;
  1)
    FROZEN_ANALYSIS_FLAG="--frozen-analysis"
    ;;
  *)
    echo "FROZEN_ANALYSIS must be 0 or 1, got $FROZEN_ANALYSIS" >&2
    exit 2
    ;;
esac
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the prediction CSV directory}"
REPO="${REPO:?set REPO to a stable AlphaNovo checkout, not a feature worktree}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
# Choose a distinct root for each prediction set. The arm directories under
# verification/perrun/ are keyed by run, not by prediction set, so sharing a root
# would overwrite the searches the current figure rests on.
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
: "${SLURM_ARRAY_TASK_ID:?submit with --array derived from analysis_runs.csv}"

# Compute nodes carry no java at all (no /usr/lib/jvm, none on PATH); the MPCDF module tree
# provides it, and the login shell above is what makes `module` available. Clusters name the
# module differently, so JAVA_MODULE selects it.
RAM_GB="${RAM_GB:-8}"
JAVA_MODULE="${JAVA_MODULE:-java/jdk-17}"
module load "$JAVA_MODULE"
JAVA_HOME="$(dirname "$(dirname "$(command -v java)")")"
export JAVA_HOME
test -x "$JAVA_HOME/bin/java" || { echo "java/jdk-17 did not provide a usable JAVA_HOME" >&2; exit 1; }

cd "$REPO"

# The same list _analysed_runs builds: the sample column, string-sorted. Read it with awk
# rather than through the module, because importing the module costs each task a Python
# start-up that is pure overhead beside a search this short; LC_ALL=C matches Python's
# codepoint sort.
RUN=$(awk -F, 'NR>1 {print $1}' "$OUTPUT_ROOT/summary/analysis_runs.csv" | LC_ALL=C sort | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
test -n "$RUN" || { echo "no run at index $SLURM_ARRAY_TASK_ID in analysis_runs.csv" >&2; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID -> run $RUN ($ARM)"

uv run --no-sync python -m experiments.metaproteomics_explorations.dda_verification per-run \
  --run "$RUN" --space "$SPACE" "$AUGMENTED_FLAG" "$FROZEN_ANALYSIS_FLAG" \
  --output-root "$OUTPUT_ROOT" --predictions-dir "$PREDICTIONS_DIR" \
  --threads "$((SLURM_CPUS_PER_TASK * 2))" --ram-gb "$RAM_GB"

D="$OUTPUT_ROOT/verification/perrun/$ARM/$RUN"
test -f "$D/COMPLETE.json" || { echo "missing completed search manifest in $D" >&2; exit 1; }
