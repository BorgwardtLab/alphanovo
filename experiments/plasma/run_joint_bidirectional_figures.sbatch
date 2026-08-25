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

echo "=== confirmations ==="
"$PY" -m alphanovo.cli.peptide_confirmations run --cohort-root "$COHORT"

echo "=== origins ==="
"$PY" experiments/plasma/personal_origins.py run \
    --search-dir "$COHORT/combined_search_diann" \
    --reference-fasta "$REFERENCE_FASTA" \
    --ig-manifest "$IG_MANIFEST" \
    --wgs-fasta-dir "$WGS_FASTA_DIR" \
    --out-dir "$COHORT/personal_origins" \
    --mass-equiv

echo "=== division ==="
"$PY" -m experiments.plasma.build_cohort_division --data-root "$COHORT"

echo "=== unknown pool ladder ==="
"$PY" experiments/plasma/unknown_pool.py ladder \
    --origins "$COHORT/personal_origins/peptide_origins.tsv" \
    --search-dir "$COHORT/combined_search_diann" \
    --reference-fasta "$REFERENCE_FASTA" \
    --ig-manifest "$IG_MANIFEST" \
    --source "contaminant_uniprot=$UNKNOWN_DB/contaminants.fasta" \
    --source "contaminant_curated=$UNKNOWN_DB/thisp_contaminant.fasta" \
    --out-dir "$LADDER_DIR"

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
for command in origin-strata-pie grouped-origins-pie alphanovo-origins-pie; do
    run_panel plasma_origin_donut "$command"
done
run_panel plasma_origin_flow render-alphanovo-flow
for command in prep-replication-matrix prep-replication search-yield; do
    run_panel plasma_sample_panels "$command"
done
for command in render render-grouped; do
    run_panel plasma_sankey "$command"
done
run_panel plasma_sankey_plotly render
for command in \
    private-owner-heatmap private-owner-rank private-owner-concordance \
    private-detection-multiplicity private-ig-by-donor; do
    run_panel plasma_private_ig_panels "$command"
done

echo "=== unknown pool panels ==="
for command in \
    explanation-ladder anchor-threshold pool-legend mass-shift distance-profile composition \
    source-reach protein-census reassignment-null public-evidence anchor-families misread-family; do
    echo "--- unknown_pool_panels $command ---"
    "$PY" -m experiments.plasma.panels.unknown_pool_panels "$command" \
        --ladder-dir "$LADDER_DIR" --out-dir "$PANEL_DIR/unknown"
done

echo "=== done ==="
echo "panels in $PANEL_DIR"
