#!/bin/bash -l
#SBATCH -J scaling
#SBATCH --array=0-3
#SBATCH -o logs/slurm_logs/scaling_%A_%a.out
#SBATCH -e logs/slurm_logs/scaling_%A_%a.err
#SBATCH -t 24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --partition=p.hpcl94g,p.hpcl91

SCALING_FACTORS=(0.5 1 1.5 2 2.5 3)
SCALING_FACTOR=${SCALING_FACTORS[$SLURM_ARRAY_TASK_ID]}

module purge

# Use bc for floating point calculations
DIM_FF=$(echo "1024 * ${SCALING_FACTOR}" | bc)
DIM_MODEL=$(echo "512 * ${SCALING_FACTOR}" | bc)
N_HEAD=$(echo "8 * ${SCALING_FACTOR}" | bc)
N_LAYERS=$(echo "9 * ${SCALING_FACTOR}" | bc)

/fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python scripts/running.py \
    +experiment=scaling/scaling \
    model.dim_feedforward=${DIM_FF%.*} \
    model.dim_model=${DIM_MODEL%.*} \
    model.n_head=${N_HEAD%.*} \
    model.n_layers=${N_LAYERS%.*}
