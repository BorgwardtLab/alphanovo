#!/bin/bash
# Joint bidirectional de novo inference for the plasma lab cohort (18 DDA runs) and the
# HumanP1 MPNST plate (8 DDA runs), replacing the single-direction ptm-holdout predictions
# the plasma and unknown-pool analyses currently read.
#
# The checkpoint carries two decoders (alphanovo_decoder_directions = n_to_c, c_to_n), so
# every spectrum is decoded in both directions and the beams are fused; nothing selects a
# direction at the CLI. Verified before submission: the config below builds a model whose
# 630 tensors match the checkpoint exactly, with no missing, unexpected or reshaped entry.
#
# training.multi_objective.enabled is the one override the stock inference config forces the
# wrong way: it pins false, while the checkpoint carries the fragment-annotation and
# composition heads and would refuse to load without them.
#
# Concurrency is capped and the array runs at low priority because other arrays of this
# user already hold H100s; this one backfills rather than competing with them.
#SBATCH -p p.hpcl91,p.hpcl94g
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --nice=10000
#SBATCH --job-name=jbd_plasma_mpnst
#SBATCH --array=0-25%4
#SBATCH --output=logs/slurm_logs/jbd_infer_%A_%a.out
#SBATCH --error=logs/slurm_logs/jbd_infer_%A_%a.err

set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/personal-proteome-panel
# Called directly rather than activated: under `set -u` the activate script returns before it
# exports PATH, which leaves `python` pointing at the conda install that shadows this venv.
PY=.venv/bin/python
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1

CKPT=/fs/pool/pool-mann-projects/Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt
OUT_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_joint_bidirectional_epoch08

PLASMA_HDF=/fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA/hdf
MPNST_HDF=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/DDA/raw/hdf

# Same run set as the superseded ptm-holdout predictions, read from the source peak
# directories rather than from that output tree (its .hdf files are speclib exports).
# The plasma directory holds exactly the cohort; the HumanP1 directory holds the whole
# plate, of which these eight wells are the four MPNST lines under two conditions
# (C7/C8 90-8TL, C9/C10 S462, C11/C12 88-14, D1/D2 88-3T).
PLASMA_FILES=("$PLASMA_HDF"/*.hdf)
MPNST_RUN=20251126_OA3_Eno03_16p3min_MW_DDA_HumanP1
MPNST_FILES=()
for WELL in C7 C8 C9 C10 C11 C12 D1 D2; do
    WELL_HDF="$MPNST_HDF/${MPNST_RUN}_${WELL}.hdf"
    if [ ! -f "$WELL_HDF" ]; then
        echo "missing MPNST input: $WELL_HDF" >&2
        exit 1
    fi
    MPNST_FILES+=("$WELL_HDF")
done
N_PLASMA=${#PLASMA_FILES[@]}
N_MPNST=${#MPNST_FILES[@]}
if [ "$N_PLASMA" -ne 18 ] || [ "$N_MPNST" -ne 8 ]; then
    echo "expected 18 plasma and 8 mpnst inputs, found $N_PLASMA and $N_MPNST" >&2
    exit 1
fi

if [ "$SLURM_ARRAY_TASK_ID" -lt "$N_PLASMA" ]; then
    COHORT=plasma
    HDF=${PLASMA_FILES[$SLURM_ARRAY_TASK_ID]}
else
    COHORT=mpnst
    HDF=${MPNST_FILES[$(( SLURM_ARRAY_TASK_ID - N_PLASMA ))]}
fi
OUTDIR="$OUT_ROOT/$COHORT"
STEM=$(basename "$HDF" .hdf)
mkdir -p "$OUTDIR"

echo "RUN: array=$SLURM_ARRAY_TASK_ID cohort=$COHORT stem=$STEM ckpt=$CKPT outdir=$OUTDIR"

# save_speclib is what writes sequence_with_bags into the prediction CSV, which the BCR and
# unknown-pool stages both read; the speclib .hdf itself is a byproduct and is dropped below.
"$PY" scripts/inference.py \
    inference.model.checkpoint="$CKPT" \
    inference.peak_path="$HDF" \
    inference.output_path="$OUTDIR" \
    inference.save_speclib=true \
    model.n_beams=10 \
    model.precursor_encoding.encoder_pseudo_peak_charge2=true \
    training.multi_objective.enabled=true \
    data.dataset_type=in_memory \
    loaders=h100 \
    compute.n_workers=0

rm -f "$OUTDIR/${STEM}.hdf"
echo "DONE: $COHORT/$STEM"
