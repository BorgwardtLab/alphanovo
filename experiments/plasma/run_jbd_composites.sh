#!/bin/bash
# Render the BCR cells the figure chain defers, then compose both plasma figures.
#
# `run_joint_bidirectional_figures.sbatch` builds every panel that reads a cohort directory and
# stops: the two composites also place BCR panels, which come from the BCR arm's own Snakemake DAG
# (`experiments/plasma/bcr/Snakefile`) and not from the cohort. This is that stage. Three cells are
# missing until it runs -- IMGT coverage and retained-by-donor from `plasma_bcr_panels`, the
# validation funnel from `plasma_bcr_validation_panels` -- and both composites refuse to draw
# without them.
#
# The 8 h repertoire null is not on this path. The funnel reads `05_bcr_matches` and
# `12_depth_rarefaction` only, so the figures are ready when the 05-08 chain and the rarefaction
# land, and the null the supplement needs is never waited on here.
#
# Rendering is a few minutes of matplotlib, so this runs inline rather than through sbatch:
#   experiments/plasma/run_jbd_composites.sh
#
# WAIT_MIN makes it submittable while both arms are still running: it polls for its inputs instead
# of failing on the first missing one. The wait is bounded and names the artifact it gave up on, so
# a stalled arm surfaces as that artifact rather than as a figure that never appeared.
#   WAIT_MIN=900 experiments/plasma/run_jbd_composites.sh

set -euo pipefail
cd "$(dirname "$0")/../.."

FIGURE_DATA=${FIGURE_DATA:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data}
RESULTS=${RESULTS:-$FIGURE_DATA/plasma_bcr/results_dia_confirmed_joint_bidirectional_epoch08_mass_equiv}
POOLS=${POOLS:-$FIGURE_DATA/plasma_bcr/pools_fulldepth}
COHORT=${COHORT:-$FIGURE_DATA/dia_search/lab_cohort_jbd_epoch08_per_run}
PANEL_DIR=${PANEL_DIR:-runs/plasma/panels_jbd}
WAIT_MIN=${WAIT_MIN:-0}
POLL_SEC=${POLL_SEC:-120}

# Panels are gated on being newer than the search they describe, not on existing. The directory
# already holds panels from the run that died on the superseded pooled search, so an existence
# check would compose the figure out of those the moment the BCR arm landed -- the one failure
# mode this stage exists to prevent, and an invisible one, because a stale panel draws fine.
REFERENCE=${REFERENCE:-$COHORT/search_lab_cohort_dia_files_diann/report.parquet}

# The BCR tables the three deferred cells read, then every panel the composites place that this
# stage does not render itself. Listing the panels rather than trusting the chain's exit status is
# what makes a partial chain fail here, by name, instead of inside a composite's size check.
TABLES=(
    "$RESULTS/peptides_classified.parquet"
    "$RESULTS/validated_candidates.tsv"
    "$RESULTS/cdr_overlap.tsv"
    "$RESULTS/05_bcr_matches/peptide_matches.tsv"
    "$RESULTS/05_bcr_matches/peptide_match_summary.tsv"
    "$RESULTS/05_bcr_matches/repertoire_summary.tsv"
    "$RESULTS/06_blast/retained.tsv"
    "$RESULTS/12_depth_rarefaction/rarefaction_by_depth.tsv"
)

PANELS=(
    "$PANEL_DIR/plasma_search_yield.png"
    "$PANEL_DIR/plasma_search_yield_legend.png"
    "$PANEL_DIR/plasma_origin_strata_pie.png"
    "$PANEL_DIR/plasma_ig_by_donor.png"
    "$PANEL_DIR/ig_donor_spread.png"
    "$PANEL_DIR/plasma_alphanovo_origin_flow.png"
    "$PANEL_DIR/plasma_private_ig_owner_heatmap.png"
    "$PANEL_DIR/plasma_prep_replication.png"
    "$PANEL_DIR/unknown/unknown_explanation_ladder.png"
    "$PANEL_DIR/unknown/unknown_misread_family.png"
    "$PANEL_DIR/unknown/unknown_anchor_families.png"
    "$PANEL_DIR/unknown/unknown_protein_census.png"
    "$PANEL_DIR/unknown/unknown_reassignment_null.png"
)

deadline=$((SECONDS + WAIT_MIN * 60))

# "$@" is a test command, polled until it passes. Naming what never arrived is the whole point of
# the bound: a stalled arm has to surface as the artifact it failed to write, not as a wait that
# looks the same as a slow one.
wait_until() {
    local what=$1
    shift
    while ! "$@"; do
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "gave up after ${WAIT_MIN} min waiting for $what" >&2
            exit 1
        fi
        sleep "$POLL_SEC"
    done
}

# The reference is itself an output of the running search, so it is waited for like everything
# else. Asserting it here would only mean the stage cannot be started before the arm it waits on.
wait_until "the corrected pooled search to date panels against: $REFERENCE" test -e "$REFERENCE"
for table in "${TABLES[@]}"; do
    wait_until "$table" test -e "$table"
done
for panel in "${PANELS[@]}"; do
    wait_until "$panel to be rebuilt after $REFERENCE" test "$panel" -nt "$REFERENCE"
done
echo "${#TABLES[@]} tables present; ${#PANELS[@]} panels newer than $REFERENCE"

echo "=== bcr panels ==="
uv run python -m experiments.plasma.panels.plasma_bcr_panels \
    --results-dir "$RESULTS" --pools-dir "$POOLS" --out-dir "$PANEL_DIR"
uv run python -m experiments.plasma.panels.plasma_bcr_validation_panels \
    --results-dir "$RESULTS" --out-dir "$PANEL_DIR"

# plasma_composite reads one flat directory, so the pool cells it names are linked beside the
# standard ones rather than rendered twice. The chain links these too; relinking keeps this stage
# runnable on its own.
for stem in unknown_protein_census unknown_reassignment_null unknown_misread_family \
    unknown_explanation_ladder unknown_pool_legend; do
    for suffix in png pdf; do
        [ -e "$PANEL_DIR/unknown/$stem.$suffix" ] && ln -sfn "$PANEL_DIR/unknown/$stem.$suffix" "$PANEL_DIR/$stem.$suffix"
    done
done

echo "=== composites ==="
uv run python -m experiments.plasma.panels.plasma_composite --panel-dir "$PANEL_DIR"
# joint_composite is the over-ceiling draft that carries every panel worth considering, so it is
# composed beside the submission figure rather than instead of it.
uv run python -m experiments.plasma.panels.joint_composite \
    --standard-dir "$PANEL_DIR" --pool-dir "$PANEL_DIR/unknown" --output-dir "$PANEL_DIR/composites"

echo "=== done ==="
echo "composites in $PANEL_DIR and $PANEL_DIR/composites"
