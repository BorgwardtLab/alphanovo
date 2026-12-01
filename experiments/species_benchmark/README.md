# Single-model species inference

`nine_species_benchmark.py` submits one task per configured species through the
native Submitit API. `inference.compute.resources` sets job parameters such as
the partition and memory. `inference.compute.executor` sets executor options
such as the log folder.
Choose a checkpoint-compatible model configuration.

```bash
uv run python experiments/species_benchmark/nine_species_benchmark.py \
  inference=nine_sp_filtered \
  inference.species_data_root=/shared/species \
  inference.model.checkpoint=/shared/model.ckpt
```

For common preparation, cross-model evaluation and figures, use the
[benchmark workflow](../benchmark/README.md). Baseline execution and native
prediction formatting live in the
[private repository](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition).
