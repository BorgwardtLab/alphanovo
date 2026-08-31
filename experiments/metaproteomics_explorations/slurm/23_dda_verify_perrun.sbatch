#!/bin/bash -l
#SBATCH --job-name=mp_perrun
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --array=0-47%24
#SBATCH --output=logs/%x_%A_%a.log
set -euo pipefail

# One search per run: that run's own de novo predictions are appended to a basis, so every PSM
# is same-run evidence by construction -- the distinction the pooled search cannot recover,
# because extend_fasta's samples= field degenerates to one constant for this cohort's flat
# predictions directory.
#
# Independent searches fan out as array tasks. Each owns its directory, so no philosopher
# workspace is shared, and each database is a few MB, so slicing is off and FragPipe's broken
# Java-side splitter is never reached (no --config-python needed for that reason).
#
# AUGMENTED=0 searches the basis alone. That is the before arm of the additions comparison and
# it writes to <space>_standard, so the two arms never share a workspace. Both arms must run
# over the same runs with the same engine and FDR for their difference to mean anything.
SPACE="${SPACE:-preds}"
AUGMENTED="${AUGMENTED:-1}"
if [[ "$AUGMENTED" == "1" ]]; then
    AUG_FLAG=--augmented
    ARM="$SPACE"
else
    AUG_FLAG=--no-augmented
    ARM="${SPACE}_standard"
fi
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the inference output directory}"
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations
# Overridable so a rerun of inference can be verified into its own root: the arm directories
# under verification/perrun/ are keyed by run, not by prediction set, so sharing a root would
# overwrite the searches the current figure rests on.
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
FP=/fs/pool/pool-mann-projects/Peter/FragPipe-22.0-new/fragpipe

# Compute nodes carry no java at all (no /usr/lib/jvm, none on PATH); the MPCDF module tree
# provides it, and the login shell above is what makes `module` available.
module load java/jdk-17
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
echo "task $SLURM_ARRAY_TASK_ID -> run $RUN"

uv run --no-sync python -m experiments.metaproteomics_explorations.dda_verification per-run \
  --run "$RUN" --space "$SPACE" $AUG_FLAG \
  --output-root "$OUTPUT_ROOT" --predictions-dir "$PREDICTIONS_DIR"

D="$OUTPUT_ROOT/verification/perrun/$ARM/$RUN"
test -f "$D/$ARM.workflow" || { echo "missing workflow in $D" >&2; exit 1; }
test -f "$D/$ARM.fp-manifest" || { echo "missing manifest in $D" >&2; exit 1; }

# Every FragPipe instance syncs its bundled workflows into ~/.config/FragPipe at startup with
# a bare copy (no overwrite), so concurrent array tasks race on the shared cache and the loser
# dies with FileAlreadyExistsException dressed up as "Could not save fragger_*.params" -- this
# is what killed the 2026-08-25 human_std/human_aug launch. FragPipe resolves that cache from
# the JVM's user.home, which JDK-17 reads from passwd, not $HOME, so the isolation has to be a
# JVM option. The launcher script forwards JAVA_OPTS verbatim. One cache per task, inside the
# task's own directory, and no two JVMs ever share a config file.
export JAVA_OPTS="-Duser.home=$D/fragpipe_home"
mkdir -p "$D/fragpipe_home"

# Heap is 8 GB against a ~6 MB database, which is already generous. It is deliberately not
# larger: FragPipe reports a JVM heap reservation failure as "Could not save fragger_*.params
# file to working dir", the same misleading error seen at UHGP-90 scale, so an oversized -Xmx
# on a busy node fails the task with a message that points at the wrong thing entirely. The
# %N array cap above is load-bearing for the same reason -- concurrency times heap is what
# has to fit the node, alongside whatever else is running on it.
# Hyde allocates two hardware threads per requested CPU (the CoC's n_cores*2 rule), so the
# search gets twice the requested core count or it leaves half its allocation idle.
/usr/bin/time -v "$FP/bin/fragpipe" --headless \
  --workflow "$D/$ARM.workflow" \
  --manifest "$D/$ARM.fp-manifest" \
  --workdir "$D" \
  --config-tools-folder "$FP/tools" \
  --ram 8 \
  --threads "$((SLURM_CPUS_PER_TASK * 2))"
