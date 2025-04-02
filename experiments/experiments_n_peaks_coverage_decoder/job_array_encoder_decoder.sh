#!/bin/bash -l
#SBATCH -J encoder_decoder
#SBATCH --array=0-5
#SBATCH -o logs/slurm_logs/encoder_decoder_%A_%a.out
#SBATCH -e logs/slurm_logs/encoder_decoder_%A_%a.err
#SBATCH -t 8-00:00:00
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH --partition=p.hpcl91,p.hpcl94g

declare -A N_PEAKS_EXPERIMENTS=(
    ["0"]="150"
    ["1"]="475"
    ["2"]="800"
    ["3"]="800"
    ["4"]="800"
    ["5"]="475"
)

declare -A COVERAGE_EXPERIMENTS=(
    ["0"]="0.0"
    ["1"]="0.0"
    ["2"]="0.0"
    ["3"]="0.8"
    ["4"]="0.95"
    ["5"]="0.8"
)

# Get the current experiment configuration
EXPERIMENT_ID=$SLURM_ARRAY_TASK_ID
N_PEAKS="${N_PEAKS_EXPERIMENTS[$EXPERIMENT_ID]}"
COVERAGE="${COVERAGE_EXPERIMENTS[$EXPERIMENT_ID]}"

echo "Running experiment with n_peaks=${N_PEAKS} and coverage=${COVERAGE}"

# Run the experiment with the specified parameters
srun /fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python scripts/running.py \
    +experiment=encoder_decoder/encoder_decoder \
    "preprocessing.n_peaks=${N_PEAKS}" \
    "preprocessing.min_sequence_coverage=${COVERAGE}" \
    "logs.wandb.name=casanovo_${N_PEAKS}_peaks_${COVERAGE}_coverage" \
    "logs.prefix=./logs/encoder_decoder/casanovo/preprocessing_experiments/n_peaks_${N_PEAKS}_coverage_${COVERAGE}"

if [ $status -ne 0 ]; then
    echo "Job failed with status $status. Requeuing..."
    scontrol requeue $SLURM_JOB_ID
    exit 1
fi
