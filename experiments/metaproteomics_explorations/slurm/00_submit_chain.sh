#!/bin/bash
# Submit exact matching, the no-floor bag arms, all six generalized-mass arms, and one
# finalizer. The default dependency graph is:
#
#   download -> prepare -> match-rust
#                            |-> bag patterns -> target/decoy bag arrays -|
#                            |-> six target/decoy mass sweeps ------------|-> finalize(both)
#
# Resume from completed exact matching with ``bags``, ``mass``, or ``both``. ``finalize``
# runs the one finalizer in ``both`` mode against already completed sweep outputs.
set -euo pipefail
cd "$(dirname "$0")"
export LOG_ROOT="${LOG_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs}"
mkdir -p "$LOG_ROOT"
START="${1:-download}"
N_SHARDS="${N_SHARDS:-24}"
BAG_ARRAY_CONCURRENCY="${BAG_ARRAY_CONCURRENCY:-24}"
REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the prediction CSV directory}"
export REPO OUTPUT_ROOT PREDICTIONS_DIR N_SHARDS BAG_ARRAY_CONCURRENCY
[[ "$N_SHARDS" =~ ^[1-9][0-9]*$ ]] || { echo "N_SHARDS must be a positive integer" >&2; exit 1; }
[[ "$BAG_ARRAY_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || {
    echo "BAG_ARRAY_CONCURRENCY must be a positive integer" >&2
    exit 1
}

submit_after() {  # submit_after <dependency-or-empty> <script> [extra sbatch args...]
    local previous="$1"
    local script="$2"
    shift 2
    local jid
    if [ -z "$previous" ]; then
        jid=$(sbatch --parsable --output="$LOG_ROOT/%x_%A_%a.log" "$@" "$script")
    else
        jid=$(sbatch --parsable --output="$LOG_ROOT/%x_%A_%a.log" --dependency=afterok:"$previous" "$@" "$script")
    fi
    echo "$script${*:+ ($*)} -> $jid" >&2
    printf '%s\n' "$jid"
}

submit_bags_after() {
    local previous="$1"
    local patterns target decoy array_spec
    array_spec="0-$((N_SHARDS - 1))%${BAG_ARRAY_CONCURRENCY}"
    patterns=$(submit_after "$previous" 06_bag_patterns.sbatch)
    target=$(submit_after "$patterns" 07_anchor_bag_fanout.sbatch \
        --array="$array_spec" --export=ALL,ARM=target)
    decoy=$(submit_after "$patterns" 07_anchor_bag_fanout.sbatch \
        --array="$array_spec" --export=ALL,ARM=decoy)
    printf '%s:%s\n' "$target" "$decoy"
}

submit_mass_after() {
    local previous="$1"
    MASS_DEPENDENCY="$previous" ./04_submit_mass.sh
}

submit_rescues_after() {
    local previous="$1"
    local mode="$2"
    local bag_jobs mass_jobs dependencies
    case "$mode" in
        bags)
            bag_jobs=$(submit_bags_after "$previous")
            dependencies="$bag_jobs"
            ;;
        mass)
            mass_jobs=$(submit_mass_after "$previous")
            dependencies="$mass_jobs"
            ;;
        both)
            bag_jobs=$(submit_bags_after "$previous")
            mass_jobs=$(submit_mass_after "$previous")
            dependencies="$bag_jobs:$mass_jobs"
            ;;
        *)
            echo "unknown rescue submission mode: $mode" >&2
            exit 1
            ;;
    esac
    submit_after "$dependencies" 05_finalize.sbatch --export=ALL,RESCUE="$mode" >/dev/null
}

case "$START" in
    download)
        download_job=$(submit_after "" 01_download.sbatch)
        prepare_job=$(submit_after "$download_job" 02_prepare.sbatch)
        exact_job=$(submit_after "$prepare_job" 03_match_rust.sbatch)
        submit_rescues_after "$exact_job" both
        ;;
    prepare)
        prepare_job=$(submit_after "" 02_prepare.sbatch)
        exact_job=$(submit_after "$prepare_job" 03_match_rust.sbatch)
        submit_rescues_after "$exact_job" both
        ;;
    match-rust)
        exact_job=$(submit_after "" 03_match_rust.sbatch)
        submit_rescues_after "$exact_job" both
        ;;
    bags|mass|both)
        submit_rescues_after "" "$START"
        ;;
    finalize)
        submit_after "" 05_finalize.sbatch --export=ALL,RESCUE=both >/dev/null
        ;;
    *)
        echo "unknown start stage: $START (download|prepare|match-rust|bags|mass|both|finalize)" >&2
        exit 1
        ;;
esac
