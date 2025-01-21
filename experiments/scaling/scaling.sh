python scripts/running.py --config config/experiment/scaling/scaling.yaml model.n_layers 8
python scripts/running.py --config config/experiment/scaling/scaling.yaml model.n_layers 16
python scripts/running.py --config config/experiment/scaling/scaling.yaml model.n_layers 32
python scripts/running.py --config config/experiment/scaling/scaling.yaml model.n_layers 64


# Debug to check if it's working.
python scripts/running.py --config-name config/experiment/scaling/scaling.yaml model.n_layers=64 logs.prefix=./logs/tests/ logs.wandb.enable=False
