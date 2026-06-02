# Isolation-window ablation

This experiment compares precursor matching semantics for AlphaNovo inference.

## Modes

- `no_penalty`: no precursor mass/window penalty and no mass/window generation pruning (baseline).
- `ppm`: strict precursor neutral-mass tolerance using `inference.precursor_mass_tol`.
- `window`: mzML isolation-window target/lower/upper offsets when present, with row-wise fallback to a symmetric `inference.isolation_window_width` window centered on `precursor_mz` when the metadata is missing.

## Run

```bash
python experiments/isolation_window_ablation/run_ablation.py \
  +isolation_window_ablation=default \
  inference.model.checkpoint=/path/to/checkpoint.ckpt \
  inference.peak_path=/path/to/validation_hdf_or_dir \
  inference.output_path=/path/to/output_dir \
  model.prediction_method=constrained
```

Outputs are written to `inference.output_path/isolation_window_ablation/` unless `isolation_window_ablation.output_dir` is set.

## Outputs

- `full_decoding/<mode>/`: independent full decoding run per mode.
- `full_decoding_summary.csv`: runtime and metrics for full decoding modes.

Use the full decoding output to measure search-pruning and runtime effects per matching rule.

Beam confidence is computed from the raw decoder likelihood of the generated peptide, then adjusted by a binary penalty only when the final peptide m/z falls outside the active matching bounds. Logits processors can still affect which candidates are generated in full decoding, but they do not renormalize the final confidence score.

Note: `ppm` mode uses AlphaNovo's HuggingFace logits-processor path, not InstaNovo's knapsack reachability chart. During generation it prunes candidates above the isotope-adjusted upper ppm bound; final beam confidence applies the full lower/upper ppm match penalty.
