#!/bin/bash -l
#SBATCH --job-name=mp_msfragger_split
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

# Runs MSFragger via its own standalone split-search-merge script rather than through
# FragPipe's headless orchestration.
#
# FragPipe 22 headless fails to write fragger_*.params for this database regardless of
# msfragger.misc.slice-db (tried 1 and 8) and regardless of --ram (tried 160 and 320) --
# its own --dry-run plans the identical command set validly and exits 0, so the fault is in
# its Java-side slicing wrapper, not the search parameters. Running MSFragger completely
# unsplit instead hits MSFragger's OWN explicit error after 19.5 minutes: "Not enough memory
# allocated to MSFragger" at -Xmx360G against 27.6M target+decoy entries x 58 files at once --
# genuinely too large to index unsplit, which is exactly the scenario Duong et al. 2024 split
# into 8 for.
#
# msfragger_pep_split.py (shipped alongside MSFragger-4.1.jar) is MSFragger's own standalone
# splitter: it partitions the FASTA into num_parts, runs one MSFragger JVM per partition
# SEQUENTIALLY (so peak memory is bounded by one slice, not by num_parts slices at once), then
# merges the partial results back into one pepXML + one Percolator .pin per input run. It does
# not go through FragPipe's broken wrapper at all.
SPACE="${SPACE:-uhgp90}"
NUM_PARTS="${NUM_PARTS:-8}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
FP="${FP:-/fs/pool/pool-mann-projects/Peter/FragPipe-22.0-new/fragpipe}"
JVM_XMX="${JVM_XMX:-440g}"

module load java/jdk-17
JAVA_HOME="$(dirname "$(dirname "$(command -v java)")")"
export JAVA_HOME
java -version 2>&1 | sed -n '1p'

D="$OUTPUT_ROOT/verification/search/$SPACE"
PARAMS="$D/fragger.params"
test -f "$PARAMS" || { echo "missing $PARAMS; run the manifest command first" >&2; exit 1; }

# FragPipe's own workflow-override mechanism does not propagate msfragger.calibrate_mass into
# the generated fragger.params (verified: the .workflow file correctly holds
# msfragger.calibrate_mass=0, but a regenerated fragger.params still read 2) -- so this is
# patched directly rather than trusted, with a loud check so a stale value can never run
# unattended. calibrate_mass=2's own OWN pre-search pass needs a near-full-scale MSFragger run
# over the whole database regardless of the later split, and OOMs even at -Xmx440G; 0 is the
# fix MSFragger's own error text prescribes.
CALIBRATE_MASS="${CALIBRATE_MASS:-0}"
python3 - "$PARAMS" "$CALIBRATE_MASS" <<'PY'
import re, sys
path, value = sys.argv[1], sys.argv[2]
text = open(path).read()
pattern = re.compile(r"^calibrate_mass = \d+", re.MULTILINE)
# Presence of a match, not a content change, proves the line exists: the patch is a correct
# no-op whenever the file is already at the target value (idempotent), which a
# changed-content check would wrongly reject as "pattern not found".
assert pattern.search(text), "calibrate_mass line not found in fragger.params"
open(path, "w").write(pattern.sub(f"calibrate_mass = {value}", text, count=1))
PY
grep -qx "calibrate_mass = ${CALIBRATE_MASS}" <(grep '^calibrate_mass' "$PARAMS" | cut -d'#' -f1 | sed 's/[[:space:]]*$//') \
    || { echo "calibrate_mass patch did not take; refusing to run unattended" >&2; grep '^calibrate_mass' "$PARAMS" >&2; exit 1; }
echo "confirmed calibrate_mass = $CALIBRATE_MASS in $PARAMS"

mapfile -t MZML < <(cut -f1 "$D/$SPACE.fp-manifest")
echo "splitting into $NUM_PARTS parts, searching ${#MZML[@]} runs"

cd "$D"
/usr/bin/time -v python3 "$FP/tools/msfragger_pep_split.py" \
    "$NUM_PARTS" "java -Xmx${JVM_XMX} -jar" "$FP/tools/MSFragger-4.1.jar" "$PARAMS" "${MZML[@]}"

echo "=== pepXML/pin produced ==="
ls -la "$D"/*.pepXML "$D"/*.pin 2>/dev/null | wc -l
