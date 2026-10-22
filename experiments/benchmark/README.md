# AlphaNovo benchmark inference

This directory runs AlphaNovo on curated, label-free HDF spectra. Data
preparation, other models, prediction adapters, cross-model scoring, aggregation
and figures live in the private
[benchmark workflow](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition).
That workflow uses AlphaNovo's existing metric definitions.

Configure the checkpoint, curated input directory and output directory in
[`config/jobs/benchmark/run_alphanovo.yaml`](../../config/jobs/benchmark/run_alphanovo.yaml).
The checkpoint must be compatible with this checkout. Inspect a submission:

```bash
uv run python -m alphanovo.cli.submit benchmark/run_alphanovo --dry-run \
  --override options.checkpoint=/shared/model.ckpt
```

Remove `--dry-run` to submit. Override `options.input_hdf_dir` and
`options.output_dir` for another curated population. HLA per-run recipes are
`hla/inference-i` and `hla/inference`; both require `options.run`.

In an allocation already configured for AlphaNovo, run inference directly:

```bash
uv run python -m experiments.benchmark.curated_inputs "$INFERENCE_HDF" \
  --precursor-match-mode window
uv run python -m experiments.benchmark.run_alphanovo \
  inference=benchmark_suite \
  inference.model.checkpoint="$CHECKPOINT" \
  inference.species_data_root="$INFERENCE_HDF" \
  inference.results.path=outputs/benchmark/alphanovo \
  inference.results.filename=alphanovo.csv
```

The input validator checks measured precursors, blank reference labels and
required isolation windows without modifying files. Inference saves predictions
per input HDF; model comparisons consume those saved predictions privately.
The private workflow retains charge-unavailable spectra in scoring denominators.

The shell runner under `model_runners/alphanovo/` supports an explicit compatible
source checkout for historical checkpoints. Existing campaign deployments and
results remain on the pool; no conversion or benchmark rerun is required by the
repository move. When conversion is needed, regenerate whole files through the
existing converters in the private preparation workflow.
