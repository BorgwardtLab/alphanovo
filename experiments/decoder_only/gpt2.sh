python scripts/running.py +experiment=decoder_only/gpt2


# Debugging
python scripts/running.py \
    +experiment=decoder_only/gpt2 \
    model.size=xs \
    logs.prefix=./logs/tests/ \
    logs.wandb.enable=False \
    debug.enable=true \
    debug.limit_train_batches=50 \
    debug.limit_val_batches=50 \
    loaders.train.batch_size=64 \
    training.accumulate_grad_batches=10 \
    val_check_interval=0.25 \
    training.validate_before_training=False \
    data.limit_loaded_files=10
