#!/bin/bash
# Queue the DIA search on the joint-bidirectional predictions.
#
# This job only submits: it waits for the inference array, checks that all 18 prediction CSVs
# landed, then hands the extend_fasta -> speclib -> search -> analysis chain to Submitit, which
# carries its own inter-stage dependencies. Submitting the chain directly would fail at
# validation, because the prediction files it reads do not exist until inference finishes.
#
# Submit it gated on the inference array:
#   sbatch --dependency=afterok:<inference array id> \
#     experiments/plasma/run_joint_bidirectional_dia_search.sbatch
#SBATCH -p p.hpcl94c
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --job-name=jbd_dia_submit
#SBATCH --output=logs/slurm_logs/jbd_dia_submit_%j.out
#SBATCH --error=logs/slurm_logs/jbd_dia_submit_%j.err

set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/personal-proteome-panel
# Called directly rather than activated: under `set -u` the activate script returns before it
# exports PATH, which leaves `python` pointing at the conda install that shadows this venv.
PY=.venv/bin/python
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1

PREDICTIONS=/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_joint_bidirectional_epoch08/plasma
# A new cohort root: the panels read a cohort directory by name, and a rerun that lands in the
# superseded tree makes the two populations indistinguishable afterwards.
OUT_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/lab_cohort_joint_bidirectional_epoch08

FOUND=$(find "$PREDICTIONS" -maxdepth 1 -name '*_predictions.csv' | wc -l)
if [ "$FOUND" -ne 18 ]; then
    echo "expected 18 prediction CSVs in $PREDICTIONS, found $FOUND" >&2
    exit 1
fi
echo "submitting DIA search on $FOUND prediction files -> $OUT_DIR"

# The filter stays at the dataset's own settings (score 0.9, full coverage, mass equivalence),
# which is what defines the canonical DIA-confirmed population the panels quote.
"$PY" scripts/dia_search.py \
    dia_search/dataset=lab_cohort_tryptic \
    workflow.from_stage=extend_fasta \
    "paths.predictions=[$PREDICTIONS/*_predictions.csv]" \
    "paths.output_dir=$OUT_DIR"
