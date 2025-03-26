#!/bin/bash -l
#SBATCH -J alphanovo
#SBATCH -o logs/slurm_logs/alphanovo_%A_%a.out
#SBATCH -e logs/slurm_logs/alphanovo_%A_%a.err
#SBATCH -t 8-00:00:00
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=400G
#SBATCH --partition=p.hpcl94g,p.hpcl91

# Run the experiment with the specified parameters
/fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python scripts/running.py \
    +experiment=decoder_only/llama \
    "preprocessing.n_peaks=150" \
    "preprocessing.min_sequence_coverage=0" \
    "logs.wandb.name=llama_150_peaks_0_coverage" \
    "logs.prefix=./logs/decoder_only/llama/preprocessing_experiments/n_peaks_150_coverage_0"
