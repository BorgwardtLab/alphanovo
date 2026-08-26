#!/bin/bash
# Measure separately what the model change and the widened matching relation each rescue.
#
# The whole cohort's repertoires are read one donor at a time, so peak memory is one repertoire
# rather than eighteen; the reference proteome and both prediction sets stay resident throughout.
#SBATCH -p p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=jbd_relation_rescue
#SBATCH --output=logs/slurm_logs/jbd_relation_rescue_%j.out
#SBATCH --error=logs/slurm_logs/jbd_relation_rescue_%j.err

set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/personal-proteome-panel
PY=.venv/bin/python
export PYTHONUNBUFFERED=1

KALEIDOSCOPE=/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope
FIGURE_DATA=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data

"$PY" -m experiments.plasma.measure_relation_rescue \
    --old-predictions "$KALEIDOSCOPE/predictions_no_pxd006939_ptm_holdout/plasma" \
    --new-predictions "$KALEIDOSCOPE/predictions_joint_bidirectional_epoch08/plasma" \
    --reference-fasta /fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/03_DIANN_output/20230606_Human_SwissProt_Isoforms_FASTA.fasta \
    --ig-manifest "$FIGURE_DATA/peptide_prism/plasma_ig_fasta/ig_fasta_manifest.tsv" \
    --out-tsv runs/plasma/relation_rescue/rescue_by_donor.tsv
