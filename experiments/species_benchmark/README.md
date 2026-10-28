# Single-model species inference

`nine_species_benchmark.py` submits one task per configured species through the
native Submitit API. `inference.compute.launcher` selects a `config/submitit/`
resource preset, `inference.compute.resources` overrides its job parameters, and
`inference.compute.executor` supplies constructor options such as the log folder.
Choose a checkpoint-compatible model configuration.

```bash
uv run python experiments/species_benchmark/nine_species_benchmark.py \
  inference=nine_sp_filtered \
  inference.compute.launcher=slurm_mpib_h100_hpcl91 \
  inference.model.checkpoint=/shared/model.ckpt
```

For common preparation, cross-model evaluation and figures, use the
[benchmark workflow](../benchmark/README.md). Baseline execution and native
prediction formatting live in the
[private repository](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition).
