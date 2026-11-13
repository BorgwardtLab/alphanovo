# Benchmark execution

Prepare a common cohort, run models independently, format their native predictions,
score the configured comparison, then render saved results. The
[overview](../../docs/benchmark-overview.md) explains entry identities and repository
responsibilities; [methods](methodology.md) define matching and uncertainty.
External model execution and all native prediction adapters live in the private
[baselines repository](https://github.com/BorgwardtLab/alphanovo_baselines).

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
The preset disables reference metrics during prediction while retaining complete
labels in the prepared files. Validate window-mode acquisition inputs with
`uv run python -m experiments.benchmark.curated_inputs /path/to/prepared.hdf --precursor-match-mode window`.

For HLA, select `+immunopeptidomics/hla_1=inference` or
`+immunopeptidomics/hla_2=inference` with the corresponding checkpoint, prepared
HDF and output path. Their settings remain in their experiment configurations.

External models consume the equivalent prepared MGF. Follow the private
[model execution guide](https://github.com/BorgwardtLab/alphanovo_baselines/blob/fix/hla-acquisition/integration/experiments/benchmark/README.md#prepared-populations-and-native-execution)
and its model-specific commands. Models can run concurrently after preparation;
AlphaNovo has no dependency on another model finishing.

## Prediction formatting

Every model, including AlphaNovo, passes through the private
[formatter](https://github.com/BorgwardtLab/alphanovo_baselines/blob/fix/hla-acquisition/integration/experiments/benchmark/FORMATTING.md).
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
[private guide](https://github.com/BorgwardtLab/alphanovo_baselines/blob/fix/hla-acquisition/integration/experiments/benchmark/FORMATTING.md)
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

Then render:

```bash
export BENCHMARK_SUITE_ROOT="$CAMPAIGN_ROOT/scored/species"
export BENCHMARK_CONFIG_ROOT="$CAMPAIGN_ROOT/config/figures"
export ALPHANOVO_BENCHMARK_OUTPUT_DIR="$CAMPAIGN_ROOT/figures/species_hla"
uv run python -m experiments.benchmark.compositing.render_benchmark --refresh-data
```

The output is `benchmark_composite.pdf` plus a 300 dpi PNG. Accuracy panels reuse
saved counts and uncertainty; motif panels consume standardized backbones and
binding annotations. After a layout-only change, omit `--refresh-data` to reuse
prepared figure data. Refresh explicitly when scientific inputs change.
`ALPHANOVO_HLA_OUTPUT_DIR` selects standalone HLA panels and defaults to
`outputs/benchmark/hla`.

For an exploratory native-score variant, reuse an existing composite plot-data
ZIP and select the same campaign's scored PSM directory with
`BENCHMARK_SUITE_ROOT`:

```bash
uv run python -m experiments.benchmark.compositing.render_benchmark \
  --figure-data /path/to/cache/benchmark_composite_data_<id>.zip \
  --native-score-threshold 0.9 \
  --log-probability-model 'InstaNovo+' \
  --output-dir outputs/benchmark/native_score_threshold
```

The upper bars show mass precision among nonempty predictions with finite native
scores strictly above the effective threshold; lower bars count those benchmark entries,
including repeated peptides. Grouped species are pooled before calculation.
`--log-probability-model` compares a named model's natural log scores against
`ln(0.9)`, equivalent to `exp(score) > 0.9`; repeat the option for additional log
score models. IN+ requires this conversion in the selected campaign. Other
models retain the native cutoff. RNoVA's summed Q-score has no defined probability
conversion. The CSV records each model's transform and effective native cutoff.
Precision uses paired backbone-bootstrap 95% intervals (5,000 replicates, seed
42); counts have no intervals, and empty selections have unavailable precision.
Native score units differ across models. The output directory contains the PDF,
PNG, statistics CSV, reproduction note and isolated data/replicate cache. Curves,
HLA panels and the model roster reuse the supplied composite data. Omitting the
threshold retains the standard composite.

For a separate 10% pseudo-FDR variant, replace the score-threshold options with
`--pseudo-fdr 0.1 --output-dir outputs/benchmark/pseudo_fdr`. For each model and
pooled benchmark group, sort native scores descending and find the last complete
tied-score group whose cumulative mass precision is ≥90%. Retain the entire
prefix through that endpoint, including earlier below-target dips. This selects
the most entries at one native cutoff, using inclusive `score >= cutoff`. It
checks every score group, without plot interpolation or downsampling.

The upper bars recompute precision on the selected entries; the lower bars count
those entries, including repeated peptides, on independently scaled linear
count axes for each regime. Empty selections have count zero
and unavailable precision. `statistics.csv` records native cutoffs, counts,
achieved error fractions and confidence intervals. `score_intervals.csv` records
the selected prefix's inclusive score bounds and ranks, starting at one among
eligible predictions.

These cutoffs are selected and evaluated on the same reference cohort. The
pseudo-FDR describes that benchmark; it does not establish out-of-sample error
control. Precision intervals keep the selected cutoffs fixed during the paired
backbone bootstrap and omit cutoff-selection uncertainty.

Use `--pseudo-fdr 0.05 --counts-only --output-dir outputs/benchmark/pseudo_fdr_counts`
to show three identification-count panels at 5% pseudo-FDR, followed by three precision–coverage curves
in a single benchmark row, with regime/species/reference-count headings above
each panel. This removes precision bars and precision–recall curves and shortens the
canvas, preserving the remaining panel dimensions and HLA content. Precision
statistics remain available in the CSV. The right panels reuse the saved
pointwise precision bounds at fixed coverage, with coverage measured over all
reference PSMs and precision over retained predictions.

The figure shows PSM counts at the selected pseudo-FDR cutoffs. Add
`--peptide-identities <csv>` to record unique modified predicted peptides at
the same cutoffs in the statistics for Results and Abstract reporting. The CSV
must contain one record per model and scored benchmark entry, with a nonempty
`predicted_peptide_id` for every prediction retained at the requested cutoffs,
using the prepared entry keys or the selected campaign's `species,spectrum_id`.
Canonical identities distinguish modification forms and positions and treat I/L
as equivalent. Repeated predictions count once within each pooled regime.
The renderer preserves entry counts, precision and uncertainty and adds
`retained_unique_peptides` to the statistics. The displayed counts remain PSMs;
the additional statistic does not estimate peptide-level FDR. Reference `backbone_id` identifies the
target peptide and cannot substitute for predicted peptide identity.

HLA motif headings show the allele and sample count on one line. Both HLA
title bands use the recovered space to shorten the canvas. All HLA length-panel
markers remain visible at the axes borders without changing limits or panel sizes.
Panel letters a–d identify the benchmark bars, benchmark curves, HLA-I and HLA-II.

Export precision–recall, precision–coverage and recall–coverage curves for the
supplement in a separate nine-panel figure, grouped by the same three regimes
(C. velia and O. latipes pooled):

```bash
uv run --no-sync python -m experiments.benchmark.compositing.render_regime_curves \
  --figure-data outputs/benchmark/pseudo_fdr_counts/cache/base_figure_data.zip \
  --psm-root /fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/results/species/figure_data \
  --output-dir outputs/benchmark/regime_curves
```

All three curve types use every distinct native-score threshold from the saved
PSM tables, retaining complete score ties, precision dips, the model roster and
reference populations. Precision divides mass-matched retained predictions by
retained predictions; recall and coverage divide matched and retained predictions
by all reference PSMs. These empirical curves have no confidence bands, sampled
points or artificial origins. Scored emissions include infinite scores, matching
the existing curve population. `plotted_curves.csv` provides every operating point;
`curve_summary.csv` records population counts and final operating points. The
output directory also contains a reproduction note and draft caption.

Use `--pseudo-fdr-sweep 0.2 --output-dir outputs/benchmark/pseudo_fdr_sweep`
to replace the three count bars with count curves over 0–20% pseudo-FDR. Each
curve shows the largest qualifying complete score prefix, including earlier
dips, at every target where the retained count changes. Counts increase
monotonically as the allowed error increases. Each regime keeps its own linear
count scale. The right panels show peptide mass recall versus coverage from the
saved curves: correct retained predictions and all retained predictions,
respectively, divided by the full reference PSM count. Pointwise bands multiply
the saved coverage-conditioned precision bounds by coverage, preserving their
support and interpolation convention. HLA panels and compact dimensions are preserved.
Markers and dashed lines identify 10% by default; `--pseudo-fdr` changes that
reference target. The CSV includes all plotted targets, counts, achieved
precision and native cutoffs. No bootstrap intervals are calculated for counts.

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
