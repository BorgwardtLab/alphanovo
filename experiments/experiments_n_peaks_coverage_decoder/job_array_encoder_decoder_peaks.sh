#!/bin/bash -l
#SBATCH -J denovo
#SBATCH --array=0-4
#SBATCH -o logs/slurm_logs/encoder_decoder_%A_%a.out
#SBATCH -e logs/slurm_logs/encoder_decoder_%A_%a.err
#SBATCH -t 8-00:00:00
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=400G
#SBATCH --partition=p.hpcl91,p.hpcl94g

declare -A N_PEAKS_EXPERIMENTS=(
    ["0"]="150"
    ["1"]="475"
    ["2"]="800"
    ["3"]="1000"
    ["4"]="1200"
)

# Get the current experiment configuration
EXPERIMENT_ID=$SLURM_ARRAY_TASK_ID
N_PEAKS="${N_PEAKS_EXPERIMENTS[$EXPERIMENT_ID]}"

echo "Running experiment with n_peaks=${N_PEAKS}"

# Run the experiment with the specified parameters
/fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python scripts/running.py \
    "preprocessing.n_peaks=${N_PEAKS} training.max_epochs=10"
