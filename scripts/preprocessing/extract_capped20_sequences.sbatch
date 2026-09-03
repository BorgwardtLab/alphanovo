#!/bin/bash
#SBATCH --job-name=capped20_seqs
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/extract_capped20_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/extract_capped20_%j.err
set -uo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite

# The train source v0.8's filter_summary actually names (source_train_dir),
# distinct from v0.8/training/hf/train. Extract to compare its per-species
# overlap against filter_summary's recorded counts, settling whether
# capped20 alone reproduces the de-leak or whether lebedev's massive.txt is
# also required.
uv run python scripts/preprocessing/extract_training_sequences.py \
  training_dir=/fs/pool/pool-mann-projects/Lebedev/metaptcm_v8_hf_split_v07_capped20_20260217_124707/train \
  cache_file=/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training_sequences_capped20.txt
