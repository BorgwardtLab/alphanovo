# Benchmark scoring and figures

AlphaNovo scores standardized model predictions against separate curated
references, estimates uncertainty and renders species/HLA, PTM and nine-species
comparisons. Data preparation, baseline execution and model-specific prediction
formatting belong to the private
[baselines repository](https://github.com/BorgwardtLab/alphanovo_baselines).
The scorer uses the existing metrics in `alphanovo.utils.metrics`.

Run commands from this repository root after `uv sync --extra dev`. Figure
rendering requires system-installed Arimo (`fonts-croscore`). Model weights and
native baseline environments are needed for inference, not scoring or rendering.

## Model inputs

The private [prediction formatter](https://github.com/BorgwardtLab/alphanovo_baselines/blob/main/integration/experiments/benchmark/FORMATTING.md)
reads existing native outputs and writes a reference table, one prediction table
per model and a ready-to-run `scoring.yaml`. It preserves spectrum alignment,
literal mass shifts and native confidence. It does not assign correctness.

Inputs can be CSV files, Parquet files or directories of Parquet shards:

| Table | Required columns |
| --- | --- |
| References | `dataset`, `species`, `spectrum_id`, `backbone_id`, `target_masses` |
| Each model | `dataset`, `species`, `spectrum_id`, `pred_masses` |

Each spectrum identity occurs exactly once in each model input and in the
reference population. Model inputs may additionally contain `score` and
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
```

Paths resolve against the configuration file. Use a separate configuration for a
different shared population or model selection. Run:

```bash
uv run python -m experiments.benchmark.score /path/to/scoring.yaml
```

Outputs include `master_table.csv`, per-model `psm/` tables and paired bootstrap
products under `bootstrap/results/`. Every reference spectrum contributes to
recall; every emitted prediction contributes to precision. See
[methodology.md](methodology.md) for definitions.

An explicit `pooled_groups` mapping selects additional spectrum-weighted
comparisons. The current non-tryptic group is:

```yaml
pooled_groups:
  five_deleaked:
    non_tryptic: [chromera_velia, oryzias_latipes]
```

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

Species rendering also consumes the curated `digest_profile_five_deleaked.csv`
beside the scored products. The composite centers its shared legend at the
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

Render existing completed nine-species products without rerunning inference,
scoring or bootstrap draws:

```bash
uv run python -m experiments.benchmark.nine_species_products \
  outputs/benchmark/figures/nine_species --config experiments/benchmark/config/nine_species.json
```

The [current acquisition campaign](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/README.md)
holds the selected scientific products. Existing species/HLA bootstrap bundles
use `bootstrap/results/spectrum` and `bootstrap/results/regime`; when reusing
them, set `BENCHMARK_BOOTSTRAP_ROOT` and `BENCHMARK_BOOTSTRAP_REGIME_ROOT` to those
directories. Newly scored products use `bootstrap/results` and
`bootstrap/regimes`. Paths are trusted; explicitly refresh caches after changing
scientific inputs at the same paths.

## AlphaNovo inference

Configure curated label-free spectra, the checkpoint and output directory in
[`run_alphanovo.yaml`](run_alphanovo.yaml).
Inspect a submission with:

```bash
uv run python -m alphanovo.cli.submit benchmark/run_alphanovo --dry-run \
  --override options.checkpoint=/shared/model.ckpt
```

Remove `--dry-run` to submit. HLA recipes are
`immunopeptidomics/hla_1/inference` and `immunopeptidomics/hla_2/inference`,
both with explicit `options.run`. Validate acquisition
precursors, blank reference labels and required isolation windows without
modifying the HDF:

```bash
uv run python -m experiments.benchmark.curated_inputs "$INFERENCE_HDF" \
  --precursor-match-mode window
```

Keep labelled references separate from inference inputs. Regenerate whole files
through the private preparation workflow when acquisition inputs change.
Existing frozen sources, predictions and receipts remain on the pool.

## Rebuild acquisition-charge inputs

One command rereads the original RAW/mzML acquisitions, regenerates complete
reference and native files, and validates the resulting HDF/MGF pair:

```bash
uv run python -m experiments.benchmark.rebuild_inputs \
  experiments/benchmark/config/rebuild_inputs.yaml \
  --output-dir outputs/benchmark/rebuilt_inputs
```

The included recipe selects the current N. crassa and Phaeodactylum reference
populations. Run complete acquisition workloads through `sbatch` on the cluster.
Each benchmark follows the same fixed sequence: load its declared references,
join acquisition identities, recover charge, write fresh files, validate.
The script does not modify sources or overwrite an existing output directory.

Configuration paths resolve against their YAML or CSV file. Each acquisition
manifest has the declared `acquisition_keys` and an `acquisition_source` path.
`source_index_column` must hold the original **zero-based acquisition index**:
Thermo native scan number minus one, or the ordinal spectrum index in mzML.
Benchmark spectrum IDs are not acquisition indices. `charge_reference_column`
selects the original search charge, including `charge` in an untouched labelled
library or `charge_reference` in an already prepared reference.

The reference HDF must contain its declared acquisition m/z in
`precursor_mz_observed`, retention time in minutes, and complete matching peaks.
Those measured m/z values and the reference population remain unchanged. The
script verifies acquisition identity through retention time and exact peak
agreement, then obtains charge and isolation windows directly from the acquisition.
It fails when the source scan cannot reproduce the reference spectrum. This
preserves an established precursor-m/z convention while removing search charge
from model inputs; it does not reconstruct missing acquisition m/z from peptide
labels. Select `window` or `ppm` explicitly for each configured population.

Each output benchmark directory contains:

- `reference.hdf`: every reference spectrum entry and its original annotations,
  with search charge preserved as `charge_reference` and acquisition charge in
  `charge`/`charge_observed`. Original library m/z is preserved as
  `precursor_mz_reference`; `precursor_mz` uses the curated measured value.
  AlphaBase recomputes charge-dependent peptide hashes.
- `input.hdf` and `input.mgf`: the same charge-known spectra in the same order,
  with empty HDF reference annotations and dense native spectrum IDs. MGF includes
  `SCANS` and omits `SEQ`, as required by the baseline readers. MGF retention
  times are seconds; HDF retention times are minutes.
- `input.*.availability.json`: native positions mapped to full reference
  positions, including reference entries with unknown acquisition charge.
- `charges.csv`: charge comparison and original acquisition identities.

Unknown acquisition charge remains zero in references and never receives a
search-derived replacement. Native files exclude those spectrum entries;
downstream scoring must restore them as abstentions using the availability map.
An entirely unavailable population produces empty native files and a complete
availability map; skip native inference when `native_spectra` is zero.
The root `summary.json` counts reference/native spectrum entries, unavailable
charges and known-charge disagreements. Logs go to stdout and `rebuild.log`.

The control script runs in the ordinary `uv` environment. Thermo reading runs
in the explicitly configured AlphaRaw/Mono environment via
[`read_thermo.py`](read_thermo.py); the included recipe uses the existing Pixi
runtime. Configure another installed runtime through `raw.python` and
`raw.library_dir`, with a positive per-acquisition `raw.timeout_seconds`.
Use `raw: null` for mzML-only preparation. The script neither installs runtimes
nor changes existing campaign artifacts. Cohort construction and model-specific
prediction formatting remain in the private baselines repository.
