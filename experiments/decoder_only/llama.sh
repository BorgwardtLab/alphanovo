python scripts/running.py +experiment=decoder_only/llama


# Debugging
python scripts/running.py \
    +experiment=decoder_only/gpt2 \
    model.size=xs \
    logs.prefix=./logs/tests/ \
    logs.wandb.enable=False \
    debug.enable=true \
    loaders.train.batch_size=8 \
    val_check_interval=0.5 \
    training.validate_before_training=False \
    data.limit_loaded_files=2
