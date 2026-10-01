#!/bin/bash
# Submit all source-matched target and shuffled-control mass sweeps. Human and cRAP use
# the measured small-catalogue profile; UHGP-90 uses the measured microbial profile.
# stdout is only the colon-separated dependency list consumed by 00_submit_chain.sh.
set -euo pipefail

REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the prediction CSV directory}"
MASS_DEPENDENCY="${MASS_DEPENDENCY:-}"
cd "$(dirname "$0")"
export LOG_ROOT="${LOG_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs}"
mkdir -p "$LOG_ROOT"

COMMON="ALL,REPO=$REPO,OUTPUT_ROOT=$OUTPUT_ROOT,PREDICTIONS_DIR=$PREDICTIONS_DIR"
DEPENDENCY_ARGS=()
if [ -n "$MASS_DEPENDENCY" ]; then
    DEPENDENCY_ARGS=(--dependency="afterok:$MASS_DEPENDENCY")
fi

SWEEPS=""
for ARM in target decoy; do
    for SOURCE in microbial human contaminant; do
        if [ "$SOURCE" = microbial ]; then
            RESOURCES=(--cpus-per-task=1 --mem=18G --time=02:00:00)
        else
            RESOURCES=(--cpus-per-task=1 --mem=10G --time=00:30:00)
        fi
        JOB=$(sbatch --parsable --output="$LOG_ROOT/%x_%j.log" "${DEPENDENCY_ARGS[@]}" "${RESOURCES[@]}" \
            --job-name="mp_mass_${SOURCE}_${ARM}" \
            --export="$COMMON,SOURCE=$SOURCE,ARM=$ARM,MATCHER_THREADS=2" 04_mass.sbatch)
        echo "04_mass.sbatch ($SOURCE/$ARM) -> $JOB" >&2
        SWEEPS="${SWEEPS:+$SWEEPS:}$JOB"
    done
done

printf '%s\n' "$SWEEPS"
