uv run scripts/train.py \
  data=local \
  loaders=test \
  logs.path=./logs/tests/ \
  training.validate_before_training=false \
  logs.wandb.enable=false \
  data.limit_loaded_files=2 \
  compute.compile=false