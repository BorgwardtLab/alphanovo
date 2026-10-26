# Benchmark scoring and figures

AlphaNovo scores standardized model predictions against separate curated
references, estimates uncertainty and renders species/HLA, PTM and nine-species
comparisons. Benchmark-specific acquisition reconstruction lives alongside this
workflow. Baseline execution and model-specific preparation and prediction
formatting belong to the private
[baselines repository](https://github.com/BorgwardtLab/alphanovo_baselines).
The scorer uses the existing metrics in `alphanovo.utils.metrics`.

Run commands from this repository root after `uv sync --extra dev`. Figure
rendering requires system-installed Arimo (`fonts-croscore`). Model weights and
native baseline environments are needed for inference, not scoring or rendering.

## Model inputs

The private [prediction formatter](https://github.com/BorgwardtLab/alphanovo_baselines/blob/main/integration/experiments/benchmark/FORMATTING.md)
reads existing native outputs and writes a reference table, one prediction table
per model and a `scoring.yaml`. Configure the curve calculation in that YAML
alongside the bootstrap settings below. Formatting preserves spectrum alignment,
literal mass shifts and native confidence. It does not assign correctness.

Inputs can be CSV files, Parquet files or directories of Parquet shards:

| Table | Required columns |
| --- | --- |
| References | `dataset`, `species`, `spectrum_id`, `backbone_id`, `target_masses` |
| Each model | `dataset`, `species`, `spectrum_id`, `pred_masses` |

Each spectrum identity occurs exactly once in the reference population and at
most once in each model input. Missing predictions become abstentions; duplicate
or extra identities fail. Model inputs may additionally contain `score` and
`emitted`. Masses are lists in Parquet and JSON arrays in CSV. Terminal deltas
fold into their adjacent residues. An empty prediction list is an abstention;
a null mass represents an unresolved emitted residue. Confidence does not gate
accuracy. Original reference backbones retain N/Q and normalize I to L for
paired resampling.

When converting labelled references, use `--reference-labels` to retain chemistry
outside the model vocabulary. Default conversion clears unsupported model labels;
`--require-labels` excludes them. See [model labels](../../docs/dataset_pipeline.md#model-labels).

Use canonical model names, such as `AlphaNovo`, `InstaNovo+` and `RNoVA`, in
every scoring and figure configuration. Unknown names fail when the
configuration loads. Native filenames may retain their original names because
their paths are explicit; model identities come from the configuration keys.

For example, `scoring.yaml` selects:

```yaml
references: references
models:
  AlphaNovo: predictions/AlphaNovo
  Casanovo: predictions/Casanovo
  RNoVA: predictions/RNoVA
output_root: results
bootstrap:
  num_replicates: 5000
  seed: 42
  chunk_size: 128
  resampling_unit: backbone
curves:
  n_points: 400
  workers: 1
  bootstrap:
    num_replicates: 5000
    confidence_level: 0.95
    seed: 42
```

Paths resolve against the configuration file. Choose a fresh `output_root` for
each analysis so products from different calculations cannot mix. Use a separate
configuration for a different shared population or model selection. Run:

```bash
uv run python -m experiments.benchmark.score /path/to/scoring.yaml
```

To score one declared species cohort with the same inputs and metrics:

```bash
uv run python -m experiments.benchmark.score_species /path/to/scoring.yaml \
  --dataset nine_species --species mus_musculus
```

This runs the same analysis for the selected cohort under
`output_root/species/nine_species/mus_musculus`.
The reference table fixes the cohort, including spectra with no model prediction.
Invalid references stop scoring. Use the complete-suite command for comparisons
that pool several species.

The analysis writes `master_table.csv`, per-model `psm/` tables, paired bootstrap
products under `bootstrap/results/`, and precision curves with their uncertainty
under `curves/<dataset>/<model>/`. Curve settings, availability and spectrum
denominators are saved with the products. Every reference spectrum contributes to
recall; every emitted prediction contributes to precision. See
[methodology.md](methodology.md) for definitions.

An explicit `pooled_groups` mapping selects additional spectrum-weighted
comparisons. The current non-tryptic group is:

```yaml
pooled_groups:
  five_deleaked:
    non_tryptic: [chromera_velia, oryzias_latipes]
```

Pooled curves are saved under `regime_curves/<dataset>/<model>/`; their metadata
records the member species. Single-species panels reuse the species curves.
Models without rankable confidence retain their accuracy estimates and an
explicit curve-availability status.

## Figures

The [dataset registry](config/datasets.yaml) selects curated reference paths;
the [model registry](config/models.yaml) selects model identities and applicability.
`BENCHMARK_CONFIG_ROOT` selects another registry directory. HLA additionally uses
[hla.json](config/hla.json), selected with `HLA_CAMPAIGN_CONFIG`: curated full and
held-out references, standardized predictions, inference-population membership
and prepared binding annotations. Its paths resolve against that JSON file.
The `pred_dirs` and `input_spectra` maps must select the same canonical model
names. The private HLA formatter converts native model names once, including
the `set` field in HLA-II binding annotations. Pass `--binding-annotations` to
that formatter and use the resulting `binding_annotations.parquet` in this
configuration; `GT` and the scientific annotation fields are preserved.

Point the renderer at the scored products and normalized HLA inputs:

```bash
export BENCHMARK_SUITE_ROOT=/path/to/scored/species
export HLA_CAMPAIGN_CONFIG=/path/to/hla.json
export ALPHANOVO_BENCHMARK_OUTPUT_DIR=outputs/benchmark/figures/species_hla
uv run python -m experiments.benchmark.compositing.render_benchmark --refresh-data
```

Species rendering reads the saved curves and bootstrap products. It does not
recalculate them when layout changes. It also consumes the curated
`digest_profile_five_deleaked.csv` beside the scored products. The composite centers its shared legend at the
bottom, stacks RF above CT and MD above RN, and emits no separate model legend.
HLA figures consume standardized residue masses and peptide backbones directly.
After migrating an existing HLA configuration and binding annotations, rebuild
the figure data with `--refresh-data`; caches with native model names are rejected.

The PTM manifest is a curated input describing overlapping strata:

```bash
BENCHMARK_SUITE_ROOT=/path/to/scored/ptm \
  uv run python -m experiments.benchmark.ptm_holdout_composite \
  --cell-root /path/to/curated/ptm --family head_to_head \
  --out-dir outputs/benchmark/figures/ptm
```

Render nine-species results from the same analysis output layout. Set
`scored_root` and `registry_root` in the JSON, relative to its location:

```bash
uv run python -m experiments.benchmark.nine_species_composite \
  --config experiments/benchmark/config/nine_species.json \
  --output-dir outputs/benchmark/figures/nine_species
```

Both full and strict cohorts belong in the configured analysis products. A
render requires their saved results; it never generates missing curves or draws.
Frozen campaign artifacts retain their existing layout. Create fresh analysis
outputs with the maintained workflow before using these rendering commands.

The [current acquisition campaign](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/README.md)
holds the selected scientific products. Paths are trusted; explicitly refresh
render caches after changing scientific inputs at the same paths.

## AlphaNovo inference

Configure curated label-free spectra, the checkpoint and output directory in
[`run_alphanovo.yaml`](run_alphanovo.yaml).
Inspect a submission with:

```bash
uv run python -m experiments.benchmark.run_alphanovo +benchmark=run_alphanovo \
  inference.model.checkpoint=/shared/model.ckpt \
  inference.species_data_root=/shared/curated_hdf --cfg job
```

Replace `--cfg job` with `--multirun` to submit through the selected Hydra launcher.
For HLA inference, use the matching experiment configuration:

```bash
uv run python scripts/inference.py +immunopeptidomics/hla_1=inference \
  inference.model.checkpoint=/shared/hla_model.ckpt \
  inference.peak_path=/shared/hla_run.hdf --cfg job
```

Use `hla_2` for class II. Supply each acquisition through `inference.peak_path`.
Validate acquisition precursors, blank reference labels and isolation windows without
modifying the HDF:

```bash
uv run python -m experiments.benchmark.curated_inputs "$INFERENCE_HDF" \
  --precursor-match-mode window
```

Keep labelled references separate from inference inputs. Regenerate whole files
through the applicable preparation workflow when acquisition inputs change.
Existing frozen sources, predictions and receipts remain on the pool.

## Acquisition preparation

For Nine Species release reconstruction, use the maintained
[preparation workflow](preparation.md). It runs the configured RAW producer,
checks the release measurements and source identities, and invokes the existing
converters to produce fresh references and label-free inference inputs.

The private [preparation workflow](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/preparation)
owns acquisition recovery, reference construction and label-free model inputs.
It uses acquisition m/z and charge, reports instrument isolation-target fallback
counts, and retains unknown-charge references as scoring abstentions.

Regenerate complete files when acquisition fields or reference chemistry change.
Reuse predictions only after comparing consumed spectrum identities, peaks, m/z
and charge. Recompute scores, uncertainty estimates and figures for changed
references. Preserve existing campaign artifacts in their current locations.
