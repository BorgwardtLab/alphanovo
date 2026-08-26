#!/bin/bash
# Rebuild the plasma figure set on the joint-bidirectional cohort, in dependency order.
#
# Everything here reads a cohort directory, so the sequence is fixed by what each step needs
# rather than by convenience: confirmations join predictions to the per-donor searches, origins
# assign the confirmed peptides, the division table counts those origins, the ladder measures the
# block the origins could not name, and only then can a panel draw any of it.
#
# The BCR arm is not in here. Its nulls are an eight-hour 32-CPU job, so it runs from
# `experiments/plasma/bcr/run_dia_confirmed.sbatch` against this cohort and its panels are
# redrawn when that lands.
#
# Submit it gated on every per-donor analysis stage:
#   sbatch --dependency=afterok:<id>:<id>:... \
#     --export=ALL,COHORT=<per-run cohort>,COMBINED=<combined search dir> \
#     experiments/plasma/run_joint_bidirectional_figures.sbatch
#SBATCH -p p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --job-name=jbd_figures
#SBATCH --output=logs/slurm_logs/jbd_figures_%j.out
#SBATCH --error=logs/slurm_logs/jbd_figures_%j.err

set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/personal-proteome-panel
# Called directly rather than activated: under `set -u` the activate script returns before it
# exports PATH, which leaves `python` pointing at the conda install that shadows this venv.
PY=.venv/bin/python
export PYTHONUNBUFFERED=1

: "${COHORT:?set COHORT to the per-run cohort directory}"
: "${COMBINED:?set COMBINED to the finished cohort-wide DIA-NN search directory}"

FIGURE_DATA=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data
REFERENCE_FASTA=/fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/03_DIANN_output/20230606_Human_SwissProt_Isoforms_FASTA.fasta
IG_MANIFEST=$FIGURE_DATA/peptide_prism/plasma_ig_fasta/ig_fasta_manifest.tsv
WGS_FASTA_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/wgs/fasta
# The origin assignment reads these to recover each peptide's unresolved region and its
# carbamidomethyl spelling, which the DIA report does not carry. They must be the predictions this
# cohort's search FASTA was built from, or the relation stops matching the one that admitted them.
PREDICTIONS=${PREDICTIONS:-/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_joint_bidirectional_epoch08/plasma}
UNKNOWN_DB=runs/plasma/unknown
PANEL_DIR=runs/plasma/panels_jbd
LADDER_DIR=$PANEL_DIR/unknown/mass_equiv

# The panels read `combined_search_diann`; the pipeline names its output after the DIA file list.
# Linking rather than copying keeps one search on disk under the name each reader expects.
if [ ! -e "$COHORT/combined_search_diann" ]; then
    ln -s "$COMBINED" "$COHORT/combined_search_diann"
fi
if [ ! -e "$COHORT/combined_search_diann/report.parquet" ]; then
    echo "combined search has no report.parquet: $COHORT/combined_search_diann" >&2
    exit 1
fi

# Each step runs only when its own output is absent. The analysis CLIs refuse to overwrite, so
# without this a rerun to fix one panel would either abort at the first finished step or need a
# finished ladder deleted to get past it.
if [ ! -e "$COHORT/peptide_confirmations.tsv" ]; then
    echo "=== confirmations ==="
    "$PY" -m alphanovo.cli.peptide_confirmations --cohort-root "$COHORT"
fi

if [ ! -e "$COHORT/personal_origins/peptide_origins.tsv" ]; then
    echo "=== origins ==="
    "$PY" experiments/plasma/personal_origins.py run \
        --search-dir "$COHORT/combined_search_diann" \
        --reference-fasta "$REFERENCE_FASTA" \
        --ig-manifest "$IG_MANIFEST" \
        --wgs-fasta-dir "$WGS_FASTA_DIR" \
        --predictions-dir "$PREDICTIONS" \
        --out-dir "$COHORT/personal_origins" \
        --mass-equiv
fi

if [ ! -e "$COHORT/cohort_division.tsv" ]; then
    echo "=== division ==="
    "$PY" -m experiments.plasma.build_cohort_division --data-root "$COHORT"
fi

# All six databases, not a subset: the origin donut's outer ring is the ladder's measurement of
# the unassigned block, and it refuses to draw when the frame carries no column for a source it
# expects. A ladder built on fewer databases is not a cheaper version of this one, it is a
# different measurement.
if [ ! -e "$LADDER_DIR/unknown_ladder.parquet" ]; then
    echo "=== unknown pool ladder ==="
    "$PY" experiments/plasma/unknown_pool.py ladder \
        --origins "$COHORT/personal_origins/peptide_origins.tsv" \
        --search-dir "$COHORT/combined_search_diann" \
        --reference-fasta "$REFERENCE_FASTA" \
        --ig-manifest "$IG_MANIFEST" \
        --source "contaminant_uniprot=$UNKNOWN_DB/contaminants.fasta" \
        --source "contaminant_curated=$UNKNOWN_DB/thisp_contaminant.fasta" \
        --source "ig_germline:nt=$UNKNOWN_DB/ig_germline_nt.fasta" \
        --source "isoform_chess=$UNKNOWN_DB/chess.protein.fa" \
        --source "ncorf_nuorfdb=$UNKNOWN_DB/nuorfdb.fasta" \
        --source "observed_plasma=$UNKNOWN_DB/apd_plasma.fasta" \
        --out-dir "$LADDER_DIR"
fi

echo "=== panels ==="
run_panel() {
    module=$1
    shift
    echo "--- $module $* ---"
    "$PY" -m "experiments.plasma.panels.$module" "$@" --data-root "$COHORT" --out-dir "$PANEL_DIR"
}

for command in ig-origin-shares dia-confirmed-origins ig-by-donor ig-donor-concordance ig-donor-spread; do
    run_panel ig_panels "$command"
done
# origin-strata-pie draws the ladder's measurement as the outer ring of the division table's
# unassigned wedge, so it must read this run's ladder: the default points at the frozen one, and
# the panel refuses to draw a ring whose parent wedge came from a different run.
run_panel plasma_origin_donut origin-strata-pie --ladder-dir "$LADDER_DIR"
for command in grouped-origins-pie alphanovo-origins-pie; do
    run_panel plasma_origin_donut "$command"
done
# A Typer app with one command and no callback takes its options directly: naming the command
# would be read as a positional argument and rejected.
run_panel plasma_origin_flow
for command in prep-replication-matrix prep-replication search-yield; do
    run_panel plasma_sample_panels "$command"
done
for command in render render-grouped; do
    run_panel plasma_sankey "$command"
done
run_panel plasma_sankey_plotly
for command in \
    private-owner-heatmap private-owner-rank private-owner-concordance \
    private-detection-multiplicity private-ig-by-donor; do
    run_panel plasma_private_ig_panels "$command"
done

echo "=== unknown pool panels ==="
# pool-legend is a static key and composition reads the origins table; neither takes --ladder-dir.
for command in \
    explanation-ladder anchor-threshold mass-shift distance-profile \
    source-reach protein-census reassignment-null public-evidence anchor-families misread-family; do
    echo "--- unknown_pool_panels $command ---"
    "$PY" -m experiments.plasma.panels.unknown_pool_panels "$command" \
        --ladder-dir "$LADDER_DIR" --out-dir "$PANEL_DIR/unknown"
done
"$PY" -m experiments.plasma.panels.unknown_pool_panels pool-legend --out-dir "$PANEL_DIR/unknown"
"$PY" -m experiments.plasma.panels.unknown_pool_panels composition \
    --origins "$COHORT/personal_origins/peptide_origins.tsv" --out-dir "$PANEL_DIR/unknown"

echo "=== composites ==="
# plasma_composite reads one flat directory, so the pool panels it names are linked beside the
# standard ones rather than rendered twice.
mkdir -p "$PANEL_DIR/composites"
for stem in unknown_protein_census unknown_reassignment_null unknown_misread_family \
    unknown_explanation_ladder unknown_pool_legend; do
    for suffix in png pdf; do
        [ -e "$PANEL_DIR/unknown/$stem.$suffix" ] && ln -sfn "$PANEL_DIR/unknown/$stem.$suffix" "$PANEL_DIR/$stem.$suffix"
    done
done

"$PY" -m experiments.plasma.panels.unknown_composite \
    --panel-dir "$PANEL_DIR/unknown" --output "$PANEL_DIR/composites/unknown_composite.pdf"

# plasma_composite and joint_composite both place BCR panels, which the BCR arm rebuilds on its
# own eight-hour nulls. They are composed there, once every cell they declare exists.
echo "plasma_composite and joint_composite deferred: they place BCR panels this stage does not build"

echo "=== done ==="
echo "panels in $PANEL_DIR"
