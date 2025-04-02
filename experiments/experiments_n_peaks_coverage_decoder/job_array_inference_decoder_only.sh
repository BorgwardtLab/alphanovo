#!/bin/bash -l
#SBATCH -J encoder_decoder
#SBATCH --array=0-4
#SBATCH -o logs/slurm_logs/encoder_decoder_%A_%a.out
#SBATCH -e logs/slurm_logs/encoder_decoder_%A_%a.err
#SBATCH -t 8-00:00:00
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=400G
#SBATCH --partition=p.hpcl94g,p.hpcl91

# Define an array of model checkpoint paths
ROOT_PATH="/fs/pool/pool-hartout/Documents/Git/alphapeptseq"
declare -a model_paths=(
  "${ROOT_PATH}/logs/decoder_only/llama/preprocessing_experiments/n_peaks_150_coverage_0/2025-03-26_11-19-39/checkpoints/last.ckpt"
  "${ROOT_PATH}/logs/decoder_only/llama/preprocessing_experiments/n_peaks_475_coverage_0.0/2025-03-25_14-02-36/checkpoints/last.ckpt"
  "${ROOT_PATH}/logs/decoder_only/llama/preprocessing_experiments/n_peaks_800_coverage_0/2025-03-26_09-00-35/checkpoints/last.ckpt"
  "${ROOT_PATH}/logs/decoder_only/llama/preprocessing_experiments/n_peaks_800_coverage_0.8/2025-03-25_14-02-36/checkpoints/last.ckpt"
  "${ROOT_PATH}/logs/decoder_only/llama/preprocessing_experiments/n_peaks_800_coverage_0.95/2025-03-25_21-57-53/checkpoints/last.ckpt"
)

declare -a results_paths=(
  "${ROOT_PATH}/logs/decoder_only/llama/preprocessing_experiments/n_peaks_150_coverage_0/results/"
  "${ROOT_PATH}/logs/decoder_only/llama/preprocessing_experiments/n_peaks_475_coverage_0.0/results/"
  "${ROOT_PATH}/logs/decoder_only/llama/preprocessing_experiments/n_peaks_800_coverage_0/results/"
  "${ROOT_PATH}/logs/decoder_only/llama/preprocessing_experiments/n_peaks_800_coverage_0.8/results/"
  "${ROOT_PATH}/logs/decoder_only/llama/preprocessing_experiments/n_peaks_800_coverage_0.95/results/"
)

# Use the SLURM_ARRAY_TASK_ID to select the appropriate model path
MODEL_PATH=${model_paths[$SLURM_ARRAY_TASK_ID]}
RESULTS_PATH=${results_paths[$SLURM_ARRAY_TASK_ID]}

/fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python experiments/species_benchmark/nine_species_benchmark.py +experiment=decoder_only/llama checkpoint.model_save_folder_path=${MODEL_PATH} results.path=${RESULTS_PATH}
