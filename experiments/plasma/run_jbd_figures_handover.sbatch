#!/bin/bash
# Swap the cohort onto the corrected pooled search and rebuild everything derived from it.
#
# The first pooled search was built with require_full_coverage=true, so its FASTA never held the
# bagged predictions and the origins table lacked 19,704 peptides the per-donor searches confirm.
# Once the corrected pooled search lands, this job re-points combined_search_diann at it, drops
# the artifacts derived from the superseded one, and resubmits the figure chain. Confirmations
# stay: they are built from the per-donor searches and never read the pooled one.
#
# Submit gated on the corrected chain's analysis stage:
#   sbatch --dependency=afterok:<analysis id> \
#     --export=ALL,COHORT=<per-run cohort> experiments/plasma/run_jbd_figures_handover.sbatch
#SBATCH -p p.hpcl94c
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --job-name=jbd_fig_handover
#SBATCH --output=logs/slurm_logs/jbd_fig_handover_%j.out
#SBATCH --error=logs/slurm_logs/jbd_fig_handover_%j.err

set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/personal-proteome-panel
: "${COHORT:?set COHORT to the per-run cohort directory}"

CORRECTED="$COHORT/search_lab_cohort_dia_files_diann"
if [ ! -e "$CORRECTED/report.parquet" ]; then
    echo "corrected pooled search has no report.parquet: $CORRECTED" >&2
    exit 1
fi

ln -sfn "$CORRECTED" "$COHORT/combined_search_diann"
rm -rf "$COHORT/personal_origins" "$COHORT/cohort_division.tsv" runs/plasma/panels_jbd/unknown/mass_equiv
echo "re-pointed combined_search_diann and cleared origins, division and ladder"

sbatch --export=ALL,COHORT="$COHORT",COMBINED="$CORRECTED" \
    experiments/plasma/run_joint_bidirectional_figures.sbatch
