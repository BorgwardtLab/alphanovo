#!/bin/bash -l
#SBATCH -J llama
#SBATCH --array=0-2%2
#SBATCH -o logs/slurm_logs/llama_%A_%a.out
#SBATCH -e logs/slurm_logs/llama_%A_%a.err
#SBATCH -t 10-00:00:00
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:h100:2
#SBATCH --ntasks-per-node=2
#SBATCH --mem=100G
#SBATCH --partition=p.hpcl94g,p.hpcl91

MODEL_SIZES=("m" "s" "xs")
MODEL_SIZE=${MODEL_SIZES[$SLURM_ARRAY_TASK_ID]}

CUDA_VISIBLE_DEVICES=0,1

/fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python scripts/running.py \
    +experiment=decoder_only/llama \
    model.size=${MODEL_SIZE}


# Debugging
# python scripts/running.py \
#     +experiment=decoder_only/llama \
#     model.size=xs \
#     logs.prefix=./logs/tests/ \
#     logs.wandb.enable=False \
#     debug.enable=true \
#     debug.limit_train_batches=50 \
#     debug.limit_val_batches=50 \
#     loaders.train.batch_size=64 \
#     training.accumulate_grad_batches=10 \
#     val_check_interval=0.25 \
#     training.validate_before_training=False \
#     data.limit_loaded_files=10
