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

N_LAYERS=(8 16 32 64)
LAYER=${N_LAYERS[$SLURM_ARRAY_TASK_ID]}

module purge

/u/phih/.miniforge/envs/alphapeptseq/bin/python scripts/running.py +experiment=scaling/scaling model.n_layers=${LAYER}


# Debug to check if it's working in interactive mode.
# python scripts/running.py +experiment=scaling/scaling model.n_layers=64 logs.prefix=./logs/tests/ logs.wandb.enable=False debug.enable=true val_check_interval=0.5 training.validate_before_training=False loaders.train.batch_size=64
