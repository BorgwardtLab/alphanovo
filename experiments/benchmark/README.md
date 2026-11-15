# Benchmark execution

Prepare a common cohort, run models independently, format their native predictions,
score the configured comparison, then render saved results. The
[overview](../../docs/benchmark-overview.md) explains entry identities and repository
responsibilities; [methods](methodology.md) define matching and uncertainty.
External model execution and all native prediction adapters live in the private
[baselines repository](https://github.com/BorgwardtLab/alphanovo_baselines).

For the current main figure and Nine Species supplement, use the
[checkpoint 861759 reproduction recipe](checkpoint_861759.md), which identifies
the retained campaign inputs and exact rendering commands.

Run public commands from this repository root after `uv sync --extra dev`. The
examples use absolute campaign paths and separate native, formatted and scored
outputs:

```bash
export ALPHANOVO_CHECKOUT="$PWD"
export BASELINES_CHECKOUT=/path/to/alphanovo_baselines
export CAMPAIGN_ROOT=/shared/benchmark/campaign_name
mkdir -p "$CAMPAIGN_ROOT/logs"
```

## Preparation

Declare source spectra, exclusions, output names and retention-time units in
`$CAMPAIGN_ROOT/config/prepare.yaml`, with a fresh `output_dir`. Run:

```bash
uv run python -m experiments.benchmark.prepare "$CAMPAIGN_ROOT/config/prepare.yaml"
```

This writes equivalent labeled HDF/MGF inputs, `references.parquet`,
`input_mapping.parquet`, `references.yaml` and a population summary. Preparation
selects the cohort once; distinct labels for one acquisition remain separate PSM
entries. Follow the [preparation guide](preparation.md) for the YAML schema,
acquisition reconstruction, Nine Species and PTM construction.

## Model inference

Inference defaults use ten beams per direction, twenty returned candidates, constrained
decoding with `model.use_constraints=false`, precursor-window matching, and
`preprocessing.min_intensity=0`. Formatting selects one prediction per reference
PSM using the existing candidate-selection rule. Checkpoint vocabulary determines
token decoding.

AlphaNovo consumes the prepared HDF. Select the checkpoint, one prepared file and
its native output directory through [`run_alphanovo.yaml`](run_alphanovo.yaml):

```bash
uv run python scripts/inference.py +benchmark=run_alphanovo \
  inference.model.checkpoint=/shared/model.ckpt \
  "inference.peak_path=$CAMPAIGN_ROOT/prepared/five_deleaked/chromera_velia/chromera.hdf" \
  "inference.output_path=$CAMPAIGN_ROOT/native/AlphaNovo/five_deleaked/chromera_velia/chromera" \
  --cfg job
```

Remove `--cfg job` for direct execution, or replace it with `--multirun` for the
preset's SLURM launcher. Each prepared file runs separately;
its output contains `<name>_predictions.csv` with native token IDs and confidence.
The preset disables reference metrics and prediction annotation, finishing after
saving candidate CSVs while retaining complete labels in the prepared files.
Set `inference.annotate_predictions=true` to add fragment bags and precursor
metrics; spectral-library export (`inference.save_speclib=true`) requires this
option. General inference keeps annotation enabled by default.
Validate window-mode acquisition inputs with
`uv run python -m experiments.benchmark.curated_inputs /path/to/prepared.hdf --precursor-match-mode window`.

For HLA, select `+immunopeptidomics/hla_1=inference` or
`+immunopeptidomics/hla_2=inference` with the corresponding checkpoint, prepared
HDF and output path. Their settings remain in their experiment configurations.

External models consume the equivalent prepared MGF. Follow the private
[model execution guide](https://github.com/BorgwardtLab/alphanovo_baselines/blob/main/integration/experiments/benchmark/README.md#prepared-populations-and-native-execution)
and its model-specific commands. Models can run concurrently after preparation;
AlphaNovo has no dependency on another model finishing.

## Prediction formatting

Every model, including AlphaNovo, passes through the private
[formatter](https://github.com/BorgwardtLab/alphanovo_baselines/blob/main/integration/experiments/benchmark/FORMATTING.md).
Its `datasets.yaml` selects prepared references and mappings; `models.yaml`
selects native prediction paths, columns, vocabulary and candidate selection.
Configure those files under `$CAMPAIGN_ROOT/config/native` so they point to the
outputs above. From the private checkout's `integration/` directory:

```bash
(
  cd "$BASELINES_CHECKOUT/integration"
  uv run --project .. --no-sync python -m experiments.benchmark.format_predictions species \
    "$CAMPAIGN_ROOT/config/native" five_deleaked \
    "$ALPHANOVO_CHECKOUT/experiments/benchmark/config/analysis.yaml" \
    --model AlphaNovo --output "$CAMPAIGN_ROOT/formatted/AlphaNovo"
)
```

Repeat for each completed model, changing `--model` and its output directory.
This writes `<output>/five_deleaked/predictions/<model>/` Parquet shards and a
per-model `scoring.yaml`. For HLA, use the formatter's `hla` command with its
explicit held-out references and completed binding annotations; the
[private guide](https://github.com/BorgwardtLab/alphanovo_baselines/blob/main/integration/experiments/benchmark/FORMATTING.md)
documents the required configuration and options.

Formatted predictions carry `(dataset, species, input_file, input_entry_id)`,
producer `pred_masses` and optional native `score`. The mapping retains acquisition
identity as metadata. Public scoring does not import private adapters or infer
prediction masses from peptide spellings.

## Scoring

Create one comparison configuration at `$CAMPAIGN_ROOT/config/scoring.yaml`.
Select every reference cohort and formatted model together; the per-model
formatter configurations can supply the paths. Paths resolve beside this YAML.
For example:

```yaml
references:
  - {path: ../prepared/references.parquet, dataset: five_deleaked, species: chromera_velia}
  - {path: ../prepared/references.parquet, dataset: five_deleaked, species: oryzias_latipes}
  - {path: ../prepared/references.parquet, dataset: five_deleaked, species: n_crassa}
  - {path: ../prepared/references.parquet, dataset: five_deleaked, species: phaeodactylum_tricornutum}
models:
  AlphaNovo: ../formatted/AlphaNovo/five_deleaked/predictions/AlphaNovo
  Casanovo: ../formatted/Casanovo/five_deleaked/predictions/Casanovo
output_root: ../scored/species
bootstrap:
  num_replicates: 5000
  seed: 42
  resampling_unit: backbone
curves:
  n_points: 400
  workers: 1
  bootstrap:
    num_replicates: 5000
    confidence_level: 0.95
    seed: 42
pooled_groups:
  five_deleaked:
    non_tryptic: [chromera_velia, oryzias_latipes]
```

Take scientific settings from [`config/analysis.yaml`](config/analysis.yaml), or
[`config/analysis_ptm.yaml`](config/analysis_ptm.yaml) for the PTM campaign. Use a
fresh `output_root` for each analysis. Once all selected formatted predictions
are complete, run from the public checkout:

```bash
uv run python -m experiments.benchmark.score "$CAMPAIGN_ROOT/config/scoring.yaml"
```

This writes `master_table.csv`, per-model `psm/` tables, paired bootstrap products
under `bootstrap/results/`, and saved `curves/` and `regime_curves/` with settings
and reference PSM denominators. The scorer includes missing predictions as recall
misses; duplicate or unexpected predictions and invalid references fail. It uses
`alphanovo.utils.mass_metrics`. See [methods](methodology.md) for emission,
precision and uncertainty definitions.

To analyze one declared cohort with the same configuration, add
`--dataset five_deleaked --species chromera_velia`. Its products go under
`output_root/species/five_deleaked/chromera_velia`; use the complete comparison
for pooled figures.

## Figures

Rendering reads saved analysis products. Figure 2 uses the existing Figure 6
settings; Figure 6 stays unchanged. System-installed Arimo (`fonts-croscore`) is
required. The [model registry](config/models.yaml) selects displayed models;
`BENCHMARK_CONFIG_ROOT` selects a campaign-specific registry directory.

For the species/HLA composite, configure [hla.json](config/hla.json) with full and
held-out references, standardized predictions, inference-population membership,
binding annotations and fresh `eval_dir` paths. The `pred_dirs` and
`input_spectra` maps select the same canonical model names. The cohort JSON names
the full prepared reference and acquisition runs; reference HDF sample and allele
annotations are retained. The private HLA formatter normalizes model names,
including the `set` field in HLA-II binding annotations.

Save both HLA accuracy products before rendering:

```bash
export HLA_CAMPAIGN_CONFIG="$CAMPAIGN_ROOT/config/hla.json"
uv run python -m experiments.immunopeptidomics.shared.novor hla1_pxd6939
uv run python -m experiments.immunopeptidomics.shared.novor hla2_pxd6939
```

These commands write `psm/<model>.parquet`, `metrics.csv` and `deleaked/` products
from the configured full cohort. Generate the digest description from the same
prepared references, beside the species analysis products:

```bash
uv run python -m experiments.benchmark.digest_profile \
  "$CAMPAIGN_ROOT/prepared/species/references.parquet" \
  "$CAMPAIGN_ROOT/scored/species/digest_profile_five_deleaked.csv"
```

Render the main and supplementary figures through separate Typer entry points:

```bash
export BENCHMARK_SUITE_ROOT="$CAMPAIGN_ROOT/scored/species"
export BENCHMARK_CONFIG_ROOT="$CAMPAIGN_ROOT/config/figures"
export ALPHANOVO_BENCHMARK_OUTPUT_DIR="$CAMPAIGN_ROOT/figures/species_hla"

uv run python -m experiments.benchmark.compositing.render_benchmark --refresh-data

uv run python -m experiments.benchmark.compositing.render_regime_curves \
  --figure-data "$CAMPAIGN_ROOT/figures/species_hla/cache/base_figure_data.zip" \
  --psm-root "$CAMPAIGN_ROOT/scored/species" \
  --output-dir "$CAMPAIGN_ROOT/figures/supplementary"
```

The main entry point writes `benchmark_composite.pdf` and a 300 dpi PNG. Its
single benchmark row contains PSM counts at 5% pseudo-FDR and precision–coverage
curves, followed by the HLA-I and HLA-II panels. `--pseudo-fdr` changes the count
threshold; the layout is fixed. Omit `--refresh-data` when reusing the campaign's
validated cache, or pass `--figure-data` to use a saved plot-data ZIP.

For each model and pooled benchmark group, pseudo-FDR selection ranks nonempty
predictions with finite native scores, then retains the largest complete tied-score
prefix with cumulative peptide mass precision at least 95%, using
`MassRecallAtFDR.find_recall_at_fdr`, the same cutoff implementation as
`alphanovo.cli.pseudo_fdr`. Benchmark mass-match flags are supplied directly;
the cutoff does not re-encode reference chemistry. Earlier below-target
dips remain in that prefix. Counts represent PSMs, including repeated peptides.
Cutoffs are selected and evaluated on the same reference cohort; this does not
establish out-of-sample error control. `statistics.csv` records counts, achieved
precision, cutoffs and paired reference-backbone bootstrap intervals conditional
on the selected cutoff. `score_intervals.csv` records the inclusive score bounds.

Optional `--peptide-identities <csv>` adds unique modified predicted-peptide counts
to the statistics. The CSV supplies one canonical `predicted_peptide_id` per model
and prepared entry, equates I/L and preserves modification identities and positions.
Displayed counts remain PSMs. Precision–coverage curves retain their saved
pointwise precision intervals at fixed coverage. HLA accuracy and motif panels
reuse the prepared populations, saved scores and binding annotations.

The supplementary entry point independently writes `regime_curves.pdf` and PNG
with nine panels: precision–recall, precision–coverage and recall–coverage for
three benchmark regimes. It uses every distinct native-score threshold from the
saved PSM tables, including complete score ties and precision dips. Scored
emissions include infinite scores, matching the curve population. Precision uses
retained predictions as its denominator; recall and coverage use all reference
PSMs. These empirical curves have no confidence bands or artificial endpoints.
`plotted_curves.csv` contains every operating point; `curve_summary.csv` records
population counts and final operating points. A reproduction note and draft
caption accompany the outputs.

Both entry points share the model roster, cohort definitions and figure styling.
`ALPHANOVO_HLA_OUTPUT_DIR` selects standalone HLA panels and defaults to
`outputs/benchmark/hla`.

PTM scoring also writes `metrics/ptm_holdout_bootstrap.parquet` with shared
backbone draws across overlapping strata. Render that analysis and its curated
stratum manifest with:

```bash
BENCHMARK_SUITE_ROOT="$CAMPAIGN_ROOT/scored/ptm" \
  uv run python -m experiments.benchmark.ptm_holdout_composite \
  --cell-root "$CAMPAIGN_ROOT/prepared/ptm" --family head_to_head \
  --out-dir "$CAMPAIGN_ROOT/figures/ptm"
```

Use `--family all --min-psms 0` for the manuscript's complete PTM supplement,
including sparsely sampled strata. Keep the 200-PSM floor for the training-support
relationship and its median-recall summary.

For Nine Species, set `scored_root` and `registry_root` in a copy of
[nine_species.json](config/nine_species.json), relative to the JSON file:

```bash
uv run python -m experiments.benchmark.nine_species_composite \
  --config "$CAMPAIGN_ROOT/config/nine_species.json" \
  --output-dir "$CAMPAIGN_ROOT/figures/nine_species"
```

Both full and strict cohorts must have saved analysis products. Rendering does
not generate missing scores, curves or bootstrap draws. Keep completed campaign
artifacts in place and use fresh destinations for new analyses and figures.
Both composites preserve the manuscript canvas and center the artwork without
scaling; a separate PDF padding step is unnecessary.

The PTM training-support relationship uses the same current scores and display
floor, joined to an explicitly configured census for the producing checkpoint:

```bash
BENCHMARK_SUITE_ROOT="$CAMPAIGN_ROOT/scored/ptm" \
  uv run python -m experiments.benchmark.ptm_support_performance \
  "$CAMPAIGN_ROOT/prepared/ptm" /shared/checkpoint_training_support.csv \
  --out-dir "$CAMPAIGN_ROOT/figures/ptm_support"
```

It saves the plotted modification strata, descriptive Spearman correlations and
PDF/PNG relationship panels. Overlapping strata are described without treating
them as independent observations.

The [training-proximity workflow](training_proximity/README.md) compares AlphaNovo
and InstaNovo+ peptide precision and recall for the supplement's training-relative
subsets and minimum edit-distance bins, pooling distances greater than 8, with
paired backbone-bootstrap intervals and gray reference-PSM count bars.

## SLURM submissions and dependencies

Submit ordinary CLIs with `sbatch --wrap`; use the existing Hydra/Submitit
launcher for AlphaNovo inference. The examples below use Hyde queues and explicit
resource requests. Select the appropriate site/partition and size the requests
for the cohort. Run submissions from the public checkout; `--chdir` fixes each
job's working directory and every job has its own log path.

Submit preparation and retain the returned job ID:

```bash
preparation_job=$(sbatch --parsable --chdir="$ALPHANOVO_CHECKOUT" \
  --job-name=benchmark-prepare --partition=p.hpcl94c --cpus-per-task=4 --mem=32G \
  --time=02:00:00 --output="$CAMPAIGN_ROOT/logs/%j_prepare.out" \
  --wrap="uv run --no-sync python -m experiments.benchmark.prepare '$CAMPAIGN_ROOT/config/prepare.yaml'")
```

Inspect AlphaNovo's composed job with `--cfg job`, or its launcher with
`--cfg hydra`. Submit after preparation by adding a SLURM dependency:

```bash
uv run --no-sync python scripts/inference.py +benchmark=run_alphanovo \
  inference.model.checkpoint=/shared/model.ckpt \
  "inference.peak_path=$CAMPAIGN_ROOT/prepared/five_deleaked/chromera_velia/chromera.hdf" \
  "inference.output_path=$CAMPAIGN_ROOT/native/AlphaNovo/five_deleaked/chromera_velia/chromera" \
  hydra.launcher.name=benchmark-alphanovo-chromera \
  "hydra.sweep.dir=$CAMPAIGN_ROOT/logs/alphanovo/chromera" \
  "+hydra.launcher.additional_parameters.dependency=afterok:${preparation_job}" \
  --multirun
```

Copy the job ID reported by Hydra into `alphanovo_job`. Submit other models with
their private inference commands after the same preparation job, and record each
returned ID. For example, after recording `alphanovo_job` and `casanovo_job`,
submit their formatting independently. For multiple prepared files, include all
of that model's inference job IDs in its formatting dependency:

```bash
format_alpha_job=$(sbatch --parsable --chdir="$BASELINES_CHECKOUT/integration" \
  --job-name=benchmark-format-alphanovo --partition=p.hpcl94c --cpus-per-task=2 --mem=16G \
  --time=02:00:00 --dependency="afterok:${alphanovo_job}" \
  --output="$CAMPAIGN_ROOT/logs/%j_format_alphanovo.out" \
  --wrap="uv run --project .. --no-sync python -m experiments.benchmark.format_predictions species \
    '$CAMPAIGN_ROOT/config/native' five_deleaked \
    '$ALPHANOVO_CHECKOUT/experiments/benchmark/config/analysis.yaml' \
    --model AlphaNovo --output '$CAMPAIGN_ROOT/formatted/AlphaNovo'")
format_casanovo_job=$(sbatch --parsable --chdir="$BASELINES_CHECKOUT/integration" \
  --job-name=benchmark-format-casanovo --partition=p.hpcl94c --cpus-per-task=2 --mem=16G \
  --time=02:00:00 --dependency="afterok:${casanovo_job}" \
  --output="$CAMPAIGN_ROOT/logs/%j_format_casanovo.out" \
  --wrap="uv run --project .. --no-sync python -m experiments.benchmark.format_predictions species \
    '$CAMPAIGN_ROOT/config/native' five_deleaked \
    '$ALPHANOVO_CHECKOUT/experiments/benchmark/config/analysis.yaml' \
    --model Casanovo --output '$CAMPAIGN_ROOT/formatted/Casanovo'")
```

Scoring the comparison depends on **both** formatted models. List every selected
formatting job in `afterok`, separated by colons:

```bash
scoring_job=$(sbatch --parsable --chdir="$ALPHANOVO_CHECKOUT" \
  --job-name=benchmark-score-species --partition=p.hpcl94c --cpus-per-task=4 --mem=32G \
  --time=04:00:00 --dependency="afterok:${format_alpha_job}:${format_casanovo_job}" \
  --output="$CAMPAIGN_ROOT/logs/%j_score_species.out" \
  --wrap="uv run --no-sync python -m experiments.benchmark.score '$CAMPAIGN_ROOT/config/scoring.yaml'")
```

Submit each HLA accuracy command above through the same CPU `sbatch --wrap`
pattern after its formatted inputs complete, and record the IDs as `hla1_job`
and `hla2_job`. With the rendering environment variables above exported, the
composite depends on species scoring and both HLA products:

```bash
sbatch --chdir="$ALPHANOVO_CHECKOUT" --job-name=benchmark-render-species-hla \
  --partition=p.hpcl94c --cpus-per-task=2 --mem=16G --time=01:00:00 \
  --dependency="afterok:${scoring_job}:${hla1_job}:${hla2_job}" \
  --output="$CAMPAIGN_ROOT/logs/%j_render_species_hla.out" \
  --wrap='uv run --no-sync python -m experiments.benchmark.compositing.render_benchmark --refresh-data'
```

These are explicit job dependencies for independently submitted commands; keep
the IDs with the campaign notes. The benchmark workflow does not discover jobs
or manage restarts. DIA and entrapment retain their existing orchestration.

The [selected acquisition campaign](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/README.md)
contains the completed scientific products and artwork.
