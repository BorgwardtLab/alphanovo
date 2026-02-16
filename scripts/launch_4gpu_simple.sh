#!/bin/bash
#SBATCH --partition=p.hpcl93
#SBATCH --job-name=denovo_4gpu_l40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-node=4
#SBATCH --mem-per-cpu=61g
#SBATCH --time=4320
#SBATCH --output=./logs/submitit/%j_simple.out
#SBATCH --error=./logs/submitit/%j_simple.err

# Changedirectory to project root
cd /fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphapeptseq-main-feat-hf_dataset_c

# Activate environment
source .venv/bin/activate

# Run training with correct working directory
python -u scripts/train.py \
    loaders=l40 \
    data=mpib_metaptcm_v08_hf \
    training=hf_streaming \
    compute.devices=4 \
    logs.wandb.enable=true \
    logs.comet.enable=false \
    data.hf_streaming.shuffle_buffer_size=1000000 \
    loaders.val.batch_size=512 \
    training.validate_before_training=false \
    training.warmup_iters=1000
