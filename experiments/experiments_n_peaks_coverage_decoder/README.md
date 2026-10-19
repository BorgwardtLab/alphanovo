# Historical peak-coverage experiments

The obsolete training and inference array wrappers were retired. They referenced removed entry points
and decoder configurations and cannot select a compatible current model for their historical checkpoints.
`plot_results.py` remains for analysis of existing results. New sweeps use `scripts/train.py` or
`scripts/inference.py` with explicit Hydra experiment configuration and a shared
`config/hydra/launcher/` Submitit preset.
