#!/bin/bash
# Fan the six mass-equivalence sweeps out in parallel, then fold them in.
#
# The six sweeps are independent of each other; every sweep loads the filtered predictions
# itself, so there is no shared input stage. All of them have to land before fold-mass reads
# them (it raises on a missing sweep rather than treating it as an empty one).
#
# The microbial partition is 13.8M proteins against 40k for human and 116 for cRAP, so it
# gets its own resource shape; sizing all six alike would either starve microbial or idle
# most of a node on cRAP.
set -euo pipefail

REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the inference output directory}"
cd "$(dirname "$0")"
mkdir -p logs

COMMON="ALL,REPO=$REPO,OUTPUT_ROOT=$OUTPUT_ROOT,PREDICTIONS_DIR=$PREDICTIONS_DIR"

SWEEPS=""
for ARM in target decoy; do
    for SOURCE in microbial human contaminant; do
        if [[ "$SOURCE" == "microbial" ]]; then
            RES="--cpus-per-task=8 --mem=96G --time=12:00:00"
        else
            RES="--cpus-per-task=4 --mem=48G --time=03:00:00"
        fi
        JOB=$(sbatch --parsable $RES \
            --job-name="mp_mass_${SOURCE}_${ARM}" \
            --export="$COMMON,SOURCE=$SOURCE,ARM=$ARM" 04_mass.sbatch)
        echo "  sweep $SOURCE/$ARM: $JOB"
        SWEEPS="${SWEEPS:+$SWEEPS:}$JOB"
    done
done

# Deliberately stops at the sweeps. fold-mass rewrites the match table that `merge` builds
# from the exact hits, so it has to run after it, and 05_finalize already sequences
# merge -> fold -> summarize. Chain that on the colon-separated list below.
echo "sweeps: $SWEEPS"
echo "$SWEEPS"
