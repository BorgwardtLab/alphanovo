#!/bin/bash -l
#SBATCH -J alphanovo
#SBATCH --array=0-4%5
#SBATCH -o logs/slurm_logs/alphanovo_%A_%a.out
#SBATCH -e logs/slurm_logs/alphanovo_%A_%a.err
#SBATCH -t 8-00:00:00
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH --partition=p.hpcl94g,p.hpcl91
# Define experiment configurations
declare -A EXPERIMENTS=(
    # n_peaks, coverage
    ["0"]="150 0.0"
    ["1"]="475 0.0"
    ["2"]="800 0.0"
    ["3"]="800 0.8"
    ["4"]="800 0.95"
)

# Get the current experiment configuration
EXPERIMENT_ID=$SLURM_ARRAY_TASK_ID
read N_PEAKS COVERAGE <<< "${EXPERIMENTS[$EXPERIMENT_ID]}"

module purge

# Run the experiment with the specified parameters
/fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python scripts/running.py \
    +experiment=decoder_only/llama \
    "preprocessing.n_peaks=${N_PEAKS}" \
    "preprocessing.min_sequence_coverage=${COVERAGE}" \
    "logs.wandb.name=llama_${N_PEAKS}_peaks_${COVERAGE}_coverage" \
    "logs.prefix=./logs/decoder_only/llama/preprocessing_experiments/n_peaks_${N_PEAKS}_coverage_${COVERAGE}"
