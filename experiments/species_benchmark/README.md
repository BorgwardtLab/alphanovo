# Historical nine-species inference

`nine_species_benchmark.py` submits one task per configured species through the shared
`submitit_executor`. The `nine_sp_filtered`, `nine_sp_unfiltered` and `nine_sp_filtered_debug`
inference profiles select `slurm_mpib_h100_single` and keep workload memory, wall time, logging
and concurrency under `inference.compute.resources`. Shared cluster access fallbacks apply to
the selected launcher. All three profiles cap concurrency within the Hyde long-job GPU limit.

```bash
uv run python experiments/species_benchmark/nine_species_benchmark.py \
  inference=nine_sp_filtered \
  inference.compute.launcher=slurm_mpib_h100_single \
  inference.model.checkpoint=/shared/model.ckpt
```

Select a checkpoint-compatible model configuration explicitly. The separate
`experiments/benchmark/` workflow implements the current cross-model benchmark suite.
