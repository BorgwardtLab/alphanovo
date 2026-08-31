#!/bin/bash
# Submit the exact plus anchor-bag pipeline as a SLURM dependency chain. Each stage starts
# only after the previous succeeds. Override REPO, OUTPUT_ROOT, PREDICTIONS_DIR, N_SHARDS,
# or BAG_ARRAY_CONCURRENCY through the environment.
#
#   download -> prepare -> match-rust -> bag-patterns
#            -> bag sweep (target + decoy, in parallel) -> finalize(bags)
#
# The pattern file contains the residual left by the exact pass, which bag-patterns reads
# straight from the prediction CSVs and the Rust exact hits. The single finalize writes the
# exact match table, folds in the completed bag sweeps, and summarizes the result.
#
# To resume from an already-built reference (reference/ + shards/ present), pass a start
# stage: ./00_submit_chain.sh match-rust (or: bags, finalize).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
START="${1:-download}"
N_SHARDS="${N_SHARDS:-24}"
BAG_ARRAY_CONCURRENCY="${BAG_ARRAY_CONCURRENCY:-24}"
REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the prediction CSV directory}"
[[ "$N_SHARDS" =~ ^[1-9][0-9]*$ ]] || { echo "N_SHARDS must be a positive integer" >&2; exit 1; }
[[ "$BAG_ARRAY_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || {
    echo "BAG_ARRAY_CONCURRENCY must be a positive integer" >&2
    exit 1
}

dep=""
submit() {  # submit <script> [extra sbatch args...], chaining afterok on the previous job
    local script="$1"
    shift
    local jid
    if [ -z "$dep" ]; then
        jid=$(sbatch --parsable "$@" "$script")
    else
        jid=$(sbatch --parsable --dependency=afterok:"$dep" "$@" "$script")
    fi
    echo "$script${*:+ ($*)} -> $jid"
    dep="$jid"
}

submit_bag_arms() {  # both sweep arms from the same dependency, then join on both
    local previous="$dep" target decoy
    local array_spec="0-$((N_SHARDS - 1))%${BAG_ARRAY_CONCURRENCY}"
    target=$(sbatch --parsable --dependency=afterok:"$previous" \
        --array="$array_spec" --export=ALL,ARM=target 07_anchor_bag_fanout.sbatch)
    echo "07_anchor_bag_fanout.sbatch (target, array $array_spec) -> $target"
    decoy=$(sbatch --parsable --dependency=afterok:"$previous" \
        --array="$array_spec" --export=ALL,ARM=decoy 07_anchor_bag_fanout.sbatch)
    echo "07_anchor_bag_fanout.sbatch (decoy, array $array_spec) -> $decoy"
    dep="$target:$decoy"
}

submit_bags() {
    submit 06_bag_patterns.sbatch
    submit_bag_arms
    submit 05_finalize.sbatch --export=ALL,RESCUE=bags
}

case "$START" in
    download)
        submit 01_download.sbatch
        submit 02_prepare.sbatch
        submit 03_match_rust.sbatch
        submit_bags
        ;;
    prepare)
        submit 02_prepare.sbatch
        submit 03_match_rust.sbatch
        submit_bags
        ;;
    match-rust)
        submit 03_match_rust.sbatch
        submit_bags
        ;;
    bags)
        submit_bags
        ;;
    finalize)
        submit 05_finalize.sbatch --export=ALL,RESCUE=bags
        ;;
    *)
        echo "unknown start stage: $START (download|prepare|match-rust|bags|finalize)" >&2
        exit 1
        ;;
esac
