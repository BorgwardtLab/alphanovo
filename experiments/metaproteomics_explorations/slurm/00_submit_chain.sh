#!/bin/bash
# Submit the metaproteomics exploration pipeline as a SLURM dependency chain. Each stage
# starts only after the previous succeeds. Override REPO/OUTPUT_ROOT/PREDICTIONS_DIR/
# N_SHARDS via the environment.
#
#   download -> prepare -> match-rust -> finalize(none) -> bag-patterns
#            -> bag sweep (target + decoy, in parallel) -> finalize(bags)
#
# The rescue layer is the anchor-bag sweep. The pattern file it reads is the residual the
# exact pass left, so the exact merge has to land first, which is why finalize runs twice:
# once to write the parquet the patterns come out of, once to fold the sweep back in. The
# second merge re-derives the exact columns from the same inputs, so the fold is idempotent.
#
# The generalized mass sweep is reachable as `./00_submit_chain.sh mass`, which fans the six
# (source, arm) sweeps out through 04_submit_mass.sh and chains a fold-mass finalize on them.
#
# To resume from an already-built reference (reference/ + shards/ present), pass a start
# stage: ./00_submit_chain.sh match-rust (or: bags, finalize, mass).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
START="${1:-download}"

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
    target=$(sbatch --parsable --dependency=afterok:"$previous" \
        --export=ALL,ARM=target 07_anchor_bag_fanout.sbatch)
    echo "07_anchor_bag_fanout.sbatch (target) -> $target"
    decoy=$(sbatch --parsable --dependency=afterok:"$previous" \
        --export=ALL,ARM=decoy 07_anchor_bag_fanout.sbatch)
    echo "07_anchor_bag_fanout.sbatch (decoy) -> $decoy"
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
        submit 05_finalize.sbatch --export=ALL,RESCUE=none
        submit_bags
        ;;
    prepare)
        submit 02_prepare.sbatch
        submit 03_match_rust.sbatch
        submit 05_finalize.sbatch --export=ALL,RESCUE=none
        submit_bags
        ;;
    match-rust)
        submit 03_match_rust.sbatch
        submit 05_finalize.sbatch --export=ALL,RESCUE=none
        submit_bags
        ;;
    bags)
        submit_bags
        ;;
    finalize)
        submit 05_finalize.sbatch --export=ALL,RESCUE=bags
        ;;
    mass)
        # 04_submit_mass.sh owns the fan-out (six sweeps, sized per source) and prints the
        # colon-separated job list last; 04_mass.sbatch needs SOURCE/ARM and cannot be
        # submitted bare.
        PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR for the mass sweeps}"
        dep=$(./04_submit_mass.sh | tee /dev/stderr | tail -1)
        submit 05_finalize.sbatch --export=ALL,RESCUE=mass
        ;;
    *)
        echo "unknown start stage: $START (download|prepare|match-rust|bags|finalize|mass)" >&2
        exit 1
        ;;
esac
