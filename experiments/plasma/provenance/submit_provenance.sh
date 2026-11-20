#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf 'Usage: %s CONFIG LOG_DIR\n' "$0" >&2
    exit 2
fi
SCRIPT_DIR=$(dirname "$(realpath "$0")")
cd "$(realpath "$SCRIPT_DIR/../../..")"
CONFIG=$(realpath "$1")
LOG_DIR=$2
RESOURCES=$(uv run --no-sync python -m experiments.plasma.provenance.prepare_cascade "$CONFIG")
read -r CASCADE_CPUS CASCADE_MEMORY <<< "$RESOURCES"
PROJECTION_CPUS=$(uv run --no-sync python -c 'import sys; from omegaconf import OmegaConf; print(OmegaConf.load(sys.argv[1]).projection.workers)' "$CONFIG")
mkdir -p "$LOG_DIR"
DEPENDENCY=()
if [[ -n "${SEARCH_DEPENDENCY:-}" ]]; then
    DEPENDENCY=(--dependency="afterok:$SEARCH_DEPENDENCY" --kill-on-invalid-dep=yes)
fi
SUBMITTED_JOBS=()
SUBMISSION_RELEASED=0
cleanup_submission() {
    if (( SUBMISSION_RELEASED == 0 && ${#SUBMITTED_JOBS[@]} > 0 )); then
        scancel "${SUBMITTED_JOBS[@]}" || true
    fi
}
trap cleanup_submission EXIT
PROJECTION_JOB=$(sbatch --hold --parsable "${DEPENDENCY[@]}" --cpus-per-task="$PROJECTION_CPUS" \
    --output="$LOG_DIR/projections-%j.log" "$SCRIPT_DIR/assign_canonical.sbatch" "$CONFIG")
SUBMITTED_JOBS+=("$PROJECTION_JOB")
MATCHING_JOB=$(sbatch --hold --parsable --dependency="afterok:$PROJECTION_JOB" --kill-on-invalid-dep=yes \
    --output="$LOG_DIR/airr-matching-%j.log" "$SCRIPT_DIR/../ig_annotation/match_airr.sbatch" "$CONFIG")
SUBMITTED_JOBS+=("$MATCHING_JOB")
CASCADE_JOB=$(sbatch --hold --parsable --dependency="afterok:$MATCHING_JOB" --kill-on-invalid-dep=yes \
    --cpus-per-task="$CASCADE_CPUS" --mem="$CASCADE_MEMORY" \
    --output="$LOG_DIR/cascade-%j.log" "$SCRIPT_DIR/run_cascade.sbatch" "$CONFIG")
SUBMITTED_JOBS+=("$CASCADE_JOB")
scontrol release "${SUBMITTED_JOBS[@]}"
SUBMISSION_RELEASED=1
trap - EXIT
printf 'Peptide projections: %s\nComplete AIRR matching: %s\nResidual cascade: %s\n' "$PROJECTION_JOB" "$MATCHING_JOB" "$CASCADE_JOB"
