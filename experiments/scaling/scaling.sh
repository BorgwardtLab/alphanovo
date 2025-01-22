#!/bin/bash -l
#SBATCH -J scaling
#SBATCH --array=0-3
#SBATCH -o logs/slurm_logs/scaling_%A_%a.out
#SBATCH -e logs/slurm_logs/scaling_%A_%a.err
#SBATCH -t 24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=121G

SCALING_FACTORS=(0.5 1 1.5 2 2.5 3)
SCALING_FACTOR=${SCALING_FACTORS[$SLURM_ARRAY_TASK_ID]}

module purge

/u/phih/.miniforge/envs/alphapeptseq/bin/python scripts/running.py \
    +experiment=scaling/scaling \
    model.dim_feedforward=$((1024 * SCALING_FACTOR)) \
    model.dim_model=$((512 * SCALING_FACTOR)) \
    model.n_head=$((8 * SCALING_FACTOR)) \
    model.n_layers=$((9 * SCALING_FACTOR)) \
    model.activation=gelu \
