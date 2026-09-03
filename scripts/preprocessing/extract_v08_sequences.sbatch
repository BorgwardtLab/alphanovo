#!/bin/bash
#SBATCH --job-name=v08_seqs
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/extract_v08_sequences_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/extract_v08_sequences_%j.err
set -uo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite

# Unique training peptides for the v0.8 de-leaking filter. v0.8's train split is
# Arrow, not HDF, so this needs the format-detecting extractor. Only the
# `sequence` column is read; the shards' mzs/intensities make up nearly all of
# the split's ~73 GB and are never touched.
uv run python scripts/preprocessing/extract_training_sequences.py \
  training_dir=/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training/hf/train \
  cache_file=/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training_sequences_metaptcm_v0.8.txt
