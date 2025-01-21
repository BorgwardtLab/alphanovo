python scripts/running.py +experiment=scaling/scaling model.n_layers=8
python scripts/running.py +experiment=scaling/scaling model.n_layers=16
python scripts/running.py +experiment=scaling/scaling model.n_layers=32
python scripts/running.py +experiment=scaling/scaling model.n_layers=64


# Debug to check if it's working.
python scripts/running.py +experiment=scaling/scaling model.n_layers=64 logs.prefix=./logs/tests/ logs.wandb.enable=False debug.enable=true val_check_interval=0.5 training.validate_before_training=False loaders.train.batch_size=64
