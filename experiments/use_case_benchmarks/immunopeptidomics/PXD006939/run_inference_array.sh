#!/bin/bash
#SBATCH -p p.hpcl93
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH --job-name=immuno
#SBATCH --time=8:00:00
#SBATCH --array=0-117%8
#SBATCH --output=./logs/slurm_logs/immuno_%A_%a.out
#SBATCH --error=./logs/slurm_logs/immuno_%A_%a.err
source ~/.bashrc
source .venv/bin/activate
cd ~/alphanovo

HDF_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/hdf/
FILES=("$HDF_DIR"/*.hdf)                 # bash array with every .hdf
HDF_FILE=${FILES[$SLURM_ARRAY_TASK_ID]}  # pick the one for this array task

python scripts/inference.py \
    inference.model.checkpoint=/fs/pool/pool-mann-borgwardt/alphanovo/logs/n_peaks_exp/n_peaks_475/2025-05-25_16-36-19/checkpoints/last-v1.ckpt \
    inference.peak_path="$HDF_FILE" \
    inference.output_path=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo/ \
    loaders=l40s \
    compute.n_workers=0
