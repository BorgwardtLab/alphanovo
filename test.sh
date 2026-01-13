uv run scripts/inference.py \
    inference.model.checkpoint=/u/phih/Documents/Git/alphanovo/logs/experiments/20260113_091849_8gpu_train_dais_metaptcm/checkpoints/last.ckpt \
    inference.compute_metrics=true \
    inference.peak_path=/dais/fs/scratch/phih/alphanovo/metaptcm/v0.7/filtered_validation/Monodelphis_domestica.hdf \
    inference.output_path=/u/phih/Documents/Git/alphanovo/cute_mouse/
