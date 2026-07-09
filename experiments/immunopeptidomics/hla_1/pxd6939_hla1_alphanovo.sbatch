#!/bin/bash
#SBATCH -J px1_an
#SBATCH -p p.hpcl93
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH -t 3:00:00
#SBATCH --array=0-50%10
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/logs/an_%A_%a.log
# AlphaNovo inference on the PXD006939 HLA-I raws: raw -> HDF (alpharaw) -> scripts/inference.py.
# Same checkpoint/config as the HLA-II pxd6939 run so the two class arms are comparable.
set -e
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
CKPT=/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/multislope_fragann_comp02_peptdeep_2pp/model-epoch12-step058020-peprecall0.5092.ckpt
mkdir -p "$BENCH/hdf" "$BENCH/mzml" "$BENCH/predictions" "$BENCH/logs"
mapfile -t F < "$BENCH/hlapI_raws.txt"
RAW="${F[$SLURM_ARRAY_TASK_ID]}"; [ -z "$RAW" ] && exit 0
STEM=$(basename "$RAW" .raw); HDF="$BENCH/hdf/$STEM.hdf"
# HDFs are prebuilt by pxd6939_hla1_build_hdfs.sbatch (the raw->mzML->HDF converter path was stale).
[ -s "$HDF" ] || { echo "missing prebuilt HDF: $HDF"; exit 1; }
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
export TQDM_DISABLE=1
uv run python scripts/inference.py \
  inference.model.checkpoint="$CKPT" inference.peak_path="$HDF" \
  inference.output_path="$BENCH/predictions/" \
  model.varlen=false data.dataset_type=in_memory loaders=h100 compute.n_workers=0
