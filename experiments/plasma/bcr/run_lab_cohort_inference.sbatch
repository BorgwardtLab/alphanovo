#!/bin/bash
# Constrained inference for the 20260302 Lab cohort plasma DDA (18 individuals)
# across two retrained checkpoints. 36 tasks = 2 checkpoints x 18 hdf files.
# Unthrottled across both H100 partitions for max throughput (explicit CoC override).
#SBATCH -p p.hpcl91,p.hpcl94g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --job-name=labcohort_constr
#SBATCH --array=0-35
#SBATCH --output=logs/slurm_logs/labcohort_constr_%A_%a.out
#SBATCH --error=logs/slurm_logs/labcohort_constr_%A_%a.err

set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo
source .venv/bin/activate
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1

HDF_DIR=/fs/gpfs41/lv12/fileset02/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA/hdf
BASE=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR

CKPTS=(
  /fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/multislope_fragann_comp02_peptdeep_retrained_1pp/model-epoch12-step058020-peprecall0.5138.ckpt
  /fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/multislope_fragann_comp02_peptdeep_retrained_2pp/model-epoch12-step058020-peprecall0.5156.ckpt
)
OUTDIRS=(
  "$BASE/alphanovo_multislope_fragann_comp02_peptdeep_retrained_1pp"
  "$BASE/alphanovo_multislope_fragann_comp02_peptdeep_retrained_2pp"
)
# The two checkpoints have different architectures: 1pp was trained with the z=2
# precursor pseudo-peak OFF, 2pp with it ON. Must match per checkpoint or load_state_dict fails.
CHARGE2=(false true)

FILES=("$HDF_DIR"/*.hdf)
N=${#FILES[@]}                          # 18
CK_IDX=$(( SLURM_ARRAY_TASK_ID / N ))
FILE_IDX=$(( SLURM_ARRAY_TASK_ID % N ))

CKPT=${CKPTS[$CK_IDX]}
OUTDIR=${OUTDIRS[$CK_IDX]}
CHARGE2_VAL=${CHARGE2[$CK_IDX]}
HDF=${FILES[$FILE_IDX]}
STEM=$(basename "$HDF" .hdf)

echo "task=$SLURM_ARRAY_TASK_ID ck_idx=$CK_IDX file_idx=$FILE_IDX stem=$STEM"
echo "ckpt=$CKPT"
echo "outdir=$OUTDIR"

# Flash path (varlen=true, the config default): flash-attn 2.8.1 prebuilt wheel
# (cu12torch2.10cxx11abiTRUE-cp313) installed into .venv. encoder_pseudo_peak_charge2
# is per-checkpoint (see CHARGE2 above); HDF input needs in_memory.
python scripts/inference.py \
    inference.model.checkpoint="$CKPT" \
    inference.peak_path="$HDF" \
    inference.output_path="$OUTDIR" \
    model.precursor_encoding.encoder_pseudo_peak_charge2="$CHARGE2_VAL" \
    data.dataset_type=in_memory \
    loaders=h100 \
    compute.n_workers=0

# CK92 sibling dir is CSV-only; drop the speclib byproduct, keep only the CSV.
# save_speclib stays on so predictions carry the sequence_with_bags column.
rm -f "$OUTDIR/${STEM}.hdf"
