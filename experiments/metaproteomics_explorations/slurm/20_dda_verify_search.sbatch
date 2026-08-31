#!/bin/bash -l
#SBATCH --job-name=mp_dda_verify
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

# Searches every analysed run's mzML against the pooled UHGP-90 + de novo target+decoy
# database, replicating Duong et al. 2024 (MSFragger/FragPipe, stricttrypsin, fully tryptic,
# C+57.02146 fixed, database split 8, PeptideProphet/ProteinProphet FDR <= 1%).
SPACE="${SPACE:-uhgp90}"
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
FP="${FP:-/fs/pool/pool-mann-projects/Peter/FragPipe-22.0-new/fragpipe}"
THREADS="${THREADS:-$SLURM_CPUS_PER_TASK}"
RAM="${RAM:-160}"

# Compute nodes carry no java at all (no /usr/lib/jvm, none on PATH); the MPCDF module tree
# provides it. The login shell above is what makes `module` available.
module load java/jdk-17
JAVA_HOME="$(dirname "$(dirname "$(command -v java)")")"
export JAVA_HOME
test -x "$JAVA_HOME/bin/java" || { echo "java/jdk-17 did not provide a usable JAVA_HOME" >&2; exit 1; }
java -version 2>&1 | sed -n '1p'

# MSFragger's database splitting is a Python helper needing numpy and pandas; the nodes have
# no configured interpreter, so point FragPipe at the project venv. Without this, slice-db>1
# fails with "not all preconditions for enabling slicing were met".
PYTHON_BIN="${PYTHON_BIN:-$REPO/.venv/bin/python3}"
test -x "$PYTHON_BIN" || { echo "no python at $PYTHON_BIN" >&2; exit 1; }
"$PYTHON_BIN" -c 'import numpy, pandas' || { echo "$PYTHON_BIN lacks numpy/pandas" >&2; exit 1; }

D="$OUTPUT_ROOT/verification/search/$SPACE"
test -f "$D/$SPACE.workflow" || { echo "missing workflow; run the manifest command first" >&2; exit 1; }
test -f "$D/$SPACE.fp-manifest" || { echo "missing manifest; run the manifest command first" >&2; exit 1; }

/usr/bin/time -v "$FP/bin/fragpipe" --headless \
    --workflow "$D/$SPACE.workflow" \
    --manifest "$D/$SPACE.fp-manifest" \
    --workdir "$D" \
    --config-tools-folder "$FP/tools" \
    --config-python "$PYTHON_BIN" \
    --ram "$RAM" --threads "$THREADS"
