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

## Observed-mz fan-out workflow

The `run_ablation.py` harness is single-GPU and loops the modes sequentially. The
helpers below fan the ablation across species/modes (one SLURM job each) on
**observed** precursor masses, then aggregate and plot.

Directory layout (this experiment):

- `run_ablation.py`, `default.yaml` — the per-run ablation harness.
- `prepare_data.py` — build the derived validation HDFs (see below).
- `submit_ablation.sh` — SLURM launcher: `sbatch submit_ablation.sh <mode> <peak_hdf_or_dir> <out_dir>`
  (resolves the repo root from its own path; checkpoint via `$CKPT`).
- `analysis/aggregate_observed.py <fanout_dir>` — tidy metrics table across species × mode.
- `analysis/build_curves.py` — recovery-vs-threshold and recovery-vs-coverage curves
  (pooled per scope + per-species facets). Reads/writes under `$ABLATION_OUTPUT`
  (default: the on-pool `observed_fanout/` dir); caches parsed predictions to
  `parse_cache.pkl` so re-plots are seconds.

### 1. Derive datasets (observed mz / schema fix)

```bash
python experiments/isolation_window_ablation/prepare_data.py
```

`metaptcm` carries both `precursor_mz` (back-calculated monoisotopic) and
`precursor_mz_observed`; only the observed column exposes real precursor-mass
error. The casanovo nine-species HDFs lack `rt_norm`/`spec_idx`, added here
(`include_rt=false`, so the values are inert — only presence matters).

### 2. Fan out across species × modes

```bash
for sp in /path/to/derived/*/validation.hdf; do
  out=$FANOUT/<dataset>/$(basename "$(dirname "$sp")")
  for mode in no_penalty ppm window; do
    sbatch submit_ablation.sh "$mode" "$sp" "$out"
  done
done
```

### 3. Aggregate + plot

```bash
python experiments/isolation_window_ablation/analysis/aggregate_observed.py "$FANOUT"
python experiments/isolation_window_ablation/analysis/build_curves.py   # honors $ABLATION_OUTPUT
```

Data, predictions, and figures live on the data pool (not in git); only code
lives here.
