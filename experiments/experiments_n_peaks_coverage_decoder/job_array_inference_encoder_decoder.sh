#!/bin/bash -l
#SBATCH -J encoder_decoder
#SBATCH --array=0-5
#SBATCH -o logs/slurm_logs/encoder_decoder_%A_%a.out
#SBATCH -e logs/slurm_logs/encoder_decoder_%A_%a.err
#SBATCH -t 8-00:00:00
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH --partition=p.hpcl94g,p.hpcl91

ROOT_PATH="/fs/pool/pool-hartout/Documents/Git/alphapeptseq"

declare -A N_PEAKS_EXPERIMENTS=(
    ["0"]="150"
    ["1"]="475"
    ["2"]="475"
    ["3"]="800"
    ["4"]="800"
    ["5"]="800"
)

declare -A COVERAGE_EXPERIMENTS=(
    ["0"]="0.0"
    ["1"]="0.0"
    ["2"]="0.8"
    ["3"]="0.0"
    ["4"]="0.8"
    ["5"]="0.95"
)

declare -a model_paths=(
  "${ROOT_PATH}/logs/encoder_decoder/casanovo/preprocessing_experiments/n_peaks_150_coverage_0.0/2025-04-01_12-00-23/checkpoints/last.ckpt"
  "${ROOT_PATH}/logs/encoder_decoder/casanovo/preprocessing_experiments/n_peaks_475_coverage_0.0/2025-04-01_12-00-23/checkpoints/last.ckpt"
  "${ROOT_PATH}/logs/encoder_decoder/casanovo/preprocessing_experiments/n_peaks_475_coverage_0.8/2025-04-01_12-00-23/checkpoints/last.ckpt"
  "${ROOT_PATH}/logs/encoder_decoder/casanovo/preprocessing_experiments/n_peaks_800_coverage_0.0/2025-04-01_20-52-31/checkpoints/last.ckpt"
  "${ROOT_PATH}/logs/encoder_decoder/casanovo/preprocessing_experiments/n_peaks_800_coverage_0.8/2025-04-01_17-47-56/checkpoints/last.ckpt"
  "${ROOT_PATH}/logs/encoder_decoder/casanovo/preprocessing_experiments/n_peaks_800_coverage_0.95/2025-04-01_12-00-23/checkpoints/last.ckpt"
)

# Use the SLURM_ARRAY_TASK_ID to select the appropriate model path
MODEL_PATH=${model_paths[$SLURM_ARRAY_TASK_ID]}
N_PEAKS=${N_PEAKS_EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}
COVERAGE=${COVERAGE_EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}

srun /fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python experiments/species_benchmark/nine_species_benchmark.py +experiment=encoder_decoder/encoder_decoder checkpoint.model_save_folder_path=${MODEL_PATH} preprocessing.n_peaks=${N_PEAKS} preprocessing.min_sequence_coverage=${COVERAGE} nine_species_results.path=${ROOT_PATH}/logs/nine_species_results/encoder_decoder/ nine_species_results.filename=encoder_decoder_${N_PEAKS}_${COVERAGE}.csv
