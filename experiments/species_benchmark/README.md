# Single-model species inference

`nine_species_benchmark.py` submits one task per configured species through the
shared Submitit executor. Inference profiles select inputs, logging and
`inference.compute.resources`; choose a checkpoint-compatible model configuration.

```bash
uv run python experiments/species_benchmark/nine_species_benchmark.py \
  inference=nine_sp_filtered \
  inference.compute.launcher=slurm_mpib_h100_single \
  inference.model.checkpoint=/shared/model.ckpt
```

For cross-model evaluation and current results, use the
[benchmark suite](../benchmark/README.md).
