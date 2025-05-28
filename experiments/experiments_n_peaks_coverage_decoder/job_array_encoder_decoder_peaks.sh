#!/bin/bash -l
#SBATCH -J denovo
#SBATCH --array=0-4
#SBATCH -o logs/slurm_logs/encoder_decoder_peaks_%A_%a.out
#SBATCH -e logs/slurm_logs/encoder_decoder_peaks_%A_%a.err
#SBATCH -t 8-00:00:00
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=250G
#SBATCH --partition=p.hpcl91,p.hpcl94g

# Just in case
export PYTHONHASHSEED=42

declare -A N_PEAKS_EXPERIMENTS=(
    ["0"]="150"
    ["1"]="475"
    ["2"]="800"
    ["3"]="1000"
    ["4"]="1200"
)


logs_path_prefix="/fs/pool/pool-mann-borgwardt/alphapeptseq/logs/n_peaks_exp/"

declare -A LOG_PATH=(
    ["0"]="${logs_path_prefix}/n_peaks_150/2025-05-25_16-36-19/"
    ["1"]="${logs_path_prefix}/n_peaks_475/2025-05-25_16-36-19/"
    ["2"]="${logs_path_prefix}/n_peaks_800/2025-05-25_16-36-29/"
    ["3"]="${logs_path_prefix}/n_peaks_1000/2025-05-04_08-26-28/"
    ["4"]="${logs_path_prefix}/n_peaks_1200/2025-05-25_16-37-17/"
)

# Get the current experiment configuration
EXPERIMENT_ID=$SLURM_ARRAY_TASK_ID
N_PEAKS="${N_PEAKS_EXPERIMENTS[$EXPERIMENT_ID]}"

echo "Running experiment with n_peaks=${N_PEAKS}"

# Run the experiment with the specified parameters
/fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python scripts/running.py \
    preprocessing.n_peaks=${N_PEAKS} \
    training.max_epochs=10 \
    logs.path=${LOG_PATH[$EXPERIMENT_ID]} \
    logs.wandb.name=alphapeptseq_cont_${N_PEAKS} \
    logs.wandb.tags=[alphapeptseq,cont,n_peaks_${N_PEAKS}] \
    training.resume_from_checkpoint=${LOG_PATH[$EXPERIMENT_ID]}/checkpoints/last.ckpt \
    training.validate_before_training=false
