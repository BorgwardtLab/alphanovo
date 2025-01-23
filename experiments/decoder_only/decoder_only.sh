python scripts/running.py +experiment=decoder_only/gpt2



python scripts/running.py \
    +experiment=decoder_only/gpt2 \
    logs.prefix=./logs/tests/ \
    logs.wandb.enable=False \
    debug.enable=true \
    val_check_interval=0.5 \
    training.validate_before_training=False \
    data.limit_loaded_files=2
