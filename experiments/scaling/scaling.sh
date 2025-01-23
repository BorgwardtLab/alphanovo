#!/bin/bash -l
#SBATCH -J scaling
#SBATCH --array=0-5%3
#SBATCH -o logs/slurm_logs/scaling_%A_%a.out
#SBATCH -e logs/slurm_logs/scaling_%A_%a.err
#SBATCH -t 24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --partition=p.hpcl94g,p.hpcl91

# Define model size configurations
declare -A MODEL_SIZES=(
    # ff_size, hidden size, n_head, n_layers
    ["xs"]="1536 384 12 6" # This from Dexiong
    ["s"]="3072 768 12 12"
    ["m"]="4096 1024 16 24"
)

LEARNING_RATES=(1e-4 3e-4)
LR_IDX=$((SLURM_ARRAY_TASK_ID % 2))

SCALING_FACTORS=(xs s m)
SCALING_FACTOR=${SCALING_FACTORS[$SLURM_ARRAY_TASK_ID]}
LEARNING_RATE=${LEARNING_RATES[$LR_IDX]}

module purge

# Read values from MODEL_SIZES array
read DIM_FF DIM_MODEL N_HEAD N_LAYERS <<< "${MODEL_SIZES[$SCALING_FACTOR]}"

/fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python scripts/running.py \
    +experiment=scaling/scaling \
    model.dim_feedforward=$DIM_FF \
    model.dim_model=$DIM_MODEL \
    model.n_head=$N_HEAD \
    model.n_layers=$N_LAYERS \
    training.learning_rate=$LEARNING_RATE

# Debug largest model to check if it fits on H100.
# python scripts/running.py \
#     +experiment=scaling/scaling \
#     model.n_layers=24 \
#     logs.prefix=./logs/tests/ \
#     logs.wandb.enable=False \
#     debug.enable=true \
#     val_check_interval=0.5 \
#     training.validate_before_training=False \
#     model.dim_model=1024 \
#     model.n_head=16 \
#     model.dim_feedforward=4096 \
#     loaders.train.batch_size=128
