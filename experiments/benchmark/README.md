# De novo peptide sequencing benchmark

Shared input preparation, saved-output scoring, uncertainty estimation, figures
and AlphaNovo inference live here. Native baseline code, environments, input
policies and launchers live in the private
[BorgwardtLab/alphanovo_baselines](https://github.com/BorgwardtLab/alphanovo_baselines)
repository. Public scoring does not require that repository.

See the [evaluation methods](../../docs/benchmark_methodology.md) for token
interpretation, mass matching, denominators and bootstrap definitions.

## Latest results

The [current acquisition benchmark](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/README.md)
contains the selected results:

- Species/HLA composite: [PDF](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/figures/species_hla/benchmark_composite.pdf)
  and [PNG](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/figures/species_hla/benchmark_composite.png).
- PTM comparison: [figures](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/figures/ptm/)
  and [primary recall/precision panel](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/figures/ptm/main/rows/head_to_head/ptm_holdout_v083_rows_head_to_head.pdf).

Within that root, `results/` holds metrics, scored PSMs and bootstrap products;
`figures/` holds artwork; `config/` and `inputs/` select the data and models;
`runs/` holds execution logs. Use those configured paths when rebuilding.

## Configuration and cohorts

[Datasets](config/datasets.yaml) define references and cohorts;
[models](config/models.yaml) define checkpoints, saved-output routes,
applicability and AlphaNovo settings. `BENCHMARK_CONFIG_ROOT` selects an alternate
registry directory; `BENCHMARK_SUITE_ROOT` selects its benchmark products.

| Comparison | Reference population |
|---|---|
| Species (`five_deleaked`) | MetaPTCM v0.8.3 Arrow validation split: Chromera velia, Oryzias latipes, Neurospora crassa and Phaeodactylum tricornutum. Monodelphis is validation-only and excluded from all test summaries. |
| HLA-I/HLA-II | PXD006939 held-out references within declared run lists. HLA-I length panels use reference lengths 8–11 aa. |
| PTM (`ptm_holdout`) | Overlapping modification strata; a spectrum can contribute to several strata. The primary display requires at least 200 PSMs per stratum; the complete display includes strata with at least 3. |
| Nine species | The balanced release and its strict sequence-isolated subset, `nine_species_deleaked`, share native predictions and use the four-species AlphaNovo decoding profile. |

Training exclusions are configured in [training_exclusions.yaml](config/training_exclusions.yaml).
They use unmodified sequences with I/L collapsed. Build the source caches with
`build_training_exclusions build`, then use `deleak build-registered
nine_species_deleaked` for the registered subset. Rescore and bootstrap that
subset; source-cohort metrics do not describe its filtered population.

HLA run lists are selected before inference. Every registered model needs a
prediction directory or an `unavailable_models` reason. Missing runs are
unavailable, rather than completed zero-performance runs.

## Model inputs and reference separation

Every model receives the same acquisition m/z and charge. Labelled Arrow/HDF
inputs require finite, positive `precursor_mz_observed` and integer
`charge_observed >= 0`. Unknown charge is zero: omit those spectra from native
inference, then restore them as abstentions in the full scoring denominator.
Backfill from raw/mzML metadata using project, raw filename and original scan;
benchmark `spec_idx` is a separate index. Search-assigned charge and theoretical
precursor mass do not supply acquisition inputs.

AlphaNovo uses acquisition isolation-window targets and offsets. Missing window
metadata stops window-mode inference. The source-specific PTM ppm exception is
listed in the [methods](../../docs/benchmark_methodology.md#acquisition-inputs).

Keep labelled references separate from inference inputs. Baseline MGFs contain
only spectrum identities, acquisition headers and peaks; AlphaNovo uses an
acquisition-only HDF with empty reference fields and native reference metrics
disabled. Score against the independent labelled HDF. Named reference
modifications retain their residue and terminal sites.

### Prepare acquisition inputs

Run from the repository root. Extract raw metadata in the prepared AlphaRaw Pixi
project, then join it to the labelled source:

```bash
pixi run --frozen --no-install --manifest-path "$ALPHARAW_MANIFEST" \
  python -m experiments.benchmark.acquisition_native extract \
  "$RAW_FILE" "$ACQUISITION_METADATA"

uv run python -m experiments.benchmark.acquisition_backfill \
  "$ARROW_SOURCE" "$ACQUISITION_MANIFEST" "$OBSERVED_ARROW" \
  --scan-column "$SOURCE_SCAN_COLUMN" --scan-offset "$SOURCE_SCAN_OFFSET"
```

The CSV manifest maps source identities to extracted Parquet files:

```csv
metadata_project_name,metadata_partition_name,metadata_raw_name,acquisition_metadata,source_mz_kind
project,partition,raw_name,acquisition/run.parquet,isolation-center
```

Relative metadata paths resolve against the manifest. Declare `source_mz_kind`
as `monoisotopic`, `isolation-center` or `thermorawfileparser-2.0`; verify the scan
offset against the source. Backfill requires unique scan matches and retention-time
agreement at source precision. It preserves reference chemistry and spectrum order.
`acquisition_native extract --selection SELECTION.parquet` limits extraction to
unique zero-based acquisition `spec_idx` values. Without it, extraction includes
all acquisition positions, including MS1.

Prepare aligned species inputs and reference HDFs with:

```bash
uv run python -m experiments.benchmark.build_species_benchmark \
  "$SOURCE_ARROW_ROOT" "$SOURCE_MGF_DIR" "$OUTPUT_ROOT" \
  --cohort-config experiments/benchmark/config/cohorts/five_v083.yaml

uv run python -m experiments.benchmark.preprocess_cell_hdf \
  "$MGF_DIR" "$HDF_DIR" "$LOG_DIR" \
  --override "compute.submitit.partition=$CPU_PARTITION" --dry-run
```

The species builder preserves matched source-MGF order, appends Arrow-only
spectra and writes aligned MGF/Arrow/HDF inputs. Arrow supplies all spectra and
reference annotations. PTM preparation uses `build_ptm_holdout_cell build` with
the declared sampling settings; HLA preparation is documented
[here](../immunopeptidomics/shared/PXD006939/README.md).

For isolation-window backfills, use `backfill_isolation_windows RAWISO LOG_DIR
--override compute.submitit.partition=PARTITION --dry-run`. Resources are defined
in `config/compute/isolation_backfill.yaml` and `benchmark_preprocess.yaml`.
Remove `--dry-run` to submit.

For nine-species references, run `prepare_nine_species_references SPECIES
NATIVE_HDF SOURCE_REFERENCE_MGF OUTPUT_ROOT`. It preserves acquisition fields,
peaks and original labels while normalizing reference chemistry. Validate with
`precursor_inputs validate-reference HDF --precursor-match-mode window` before
inference. Changed inference inputs require new predictions.

## Baseline execution source

Use the private repository's model READMEs for pinned upstream sources, local
patches, setup and native decoding. Its
[RNoVA](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/rnova),
[InstaNovo-P](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/instanovo_p)
and [HLA](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/hla)
workflows provide campaign launch and recovery commands. Weights, data and
installed environments stay outside Git.

That repository owns label-free observed-MGF export and baseline-native output
conversion. AlphaNovo's `alphanovo.utils.converters.speclib_to_mgf` converts
labelled spectral libraries using `precursor_mz` and `charge`; it is a separate
input policy. Supply canonical saved outputs to this repository for evaluation.

AlphaNovo's [runner](model_runners/alphanovo/run.sh) remains here. Use its
registered joint-decoder checkpoint, save the ordered alphabet and best-beam IDs,
and score against the labelled reference with the shared scorer.

RNoVA uses native `USE_UNIMOD=true`, `TOPK_PTM=10`, greedy decoding and SeqFiller
batch size one. Discovery uses a deduplicated, sequence-blind pool chosen
independently of reference PTM labels, then restores per-stratum scoring order.
Keep its internal discovery quality filter and score raw stage-five predictions
before final peptide-FDR filtering. Supplied-chemistry sequencing is a separate
conditional analysis; the reported benchmark uses no search-assisted calibration.

Checkpoint vocabularies determine PTM capability. Keep
`ptm_checkpoint_capabilities.csv`, `ptm_population_availability.csv` and
`ptm_estimand_sensitivity.csv` with PTM figures. InstaNovo-P comparisons belong in
the supplement; they do not replace the selected main InstaNovo baseline.

## Score and rebuild

Run commands from the repository root after `uv sync --extra dev`.

| Stage | Entry points |
|---|---|
| Score saved predictions | `score_cell`, `score_alphanovo_subset`; HLA uses `experiments.immunopeptidomics.shared.eval_model`. |
| Estimate uncertainty | `bootstrap_metrics`, `ptm_holdout_bootstrap`. Preserve paired model sets and the configured reference population. |
| Render species/HLA | `compositing.render_benchmark`. |
| Render PTM | `ptm_holdout_panels`, `ptm_holdout_rows`, `ptm_holdout_composite`; choose `head_to_head` or `capability` explicitly. |
| Render nine species | `nine_species_composite --runtag NAME`. |

Benchmark modules in the table have the `experiments.benchmark` prefix unless
stated otherwise. Use each module's `--help` for arguments.

### Scheduled work

The [shared Submitit runner](../../config/jobs/README.md) uses recipes under
`config/jobs/benchmark/` and hardware presets under `config/hydra/launcher/`:

```bash
uv run python -m alphanovo.cli.submit benchmark/rescore --dry-run -- "$RESCORE_MANIFEST"
uv run python -m alphanovo.cli.submit benchmark/build_ptm --dry-run -- \
  "$OBSERVED_ARROW" "$NEW_BENCHMARK" --cap 5000
```

Remove `--dry-run` to submit. Use `--launcher PRESET` for hardware,
`--override resources.KEY=VALUE` for allocations and `--override options.KEY=VALUE`
for workflow paths or selection. Put independent inputs in arrays; size resources
from measured use and the cluster/account limits.

### Rebuild from configuration

[rebuild.yaml](config/rebuild.yaml) selects current registries, benchmark data,
HLA inputs, output paths and ordered commands. Relative paths resolve against
that configuration file. Rerun in place with:

```bash
uv run python -m experiments.benchmark.repair_products \
  --config experiments/benchmark/config/rebuild.yaml
```

Use `--phase composite` or `--phase panels` for one phase. Logs go under the
configured output directory.

After reference, parser or scoring changes, re-export PSMs and rebuild affected
metrics, bootstrap caches and figures. Use `--refresh-data` for the species/HLA
renderer; layout-only changes can reuse prepared data. If HLA normalization
changes, refresh it first:

```bash
uv run python -m experiments.immunopeptidomics.shared.warm_prediction_cache --refresh
```

Configured paths are trusted. Caches require explicit refresh when their inputs
change at the same path. Reference-only annotation repairs must be explicitly
selected through `DatasetCell.reference_repair` or `--reference-repair` and
preserve acquisition inputs, spectrum order and saved predictions.

Inspect figures visually. The species/HLA composite centers its shared legend
at the bottom, with RF above CT and MD above RN, and exports no separate model
legend. Use the shared plotting style and export editable PDF plus PNG.
Automated checks cover scientific calculations, populations and data contracts;
see [tests](../../tests/README.md).

## What the results support

Reported accuracy is PTM-aware mass agreement on the declared reference spectra.
It does not establish exact chemical identity or experimental localization.
Motifs describe paired, binding-predictor-conditioned populations.

Training exclusions establish isolation from the enumerable corpora. Complete
checkpoint-linked training, initialization, augmentation and selection histories
are unavailable, including for the registered AlphaNovo checkpoint; test-set
independence remains unverified. See the [methods](../../docs/benchmark_methodology.md)
for metric definitions and interpretation.
