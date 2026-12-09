# Benchmark execution

Prepare a common cohort, run models independently, format their native predictions,
score the configured comparison, then render saved results. The
[overview](../../docs/benchmark-overview.md) explains entry identities and repository
responsibilities; [methods](methodology.md) define matching and uncertainty.
External model execution and all native prediction adapters live in the private
[baselines repository](https://github.com/BorgwardtLab/alphanovo_baselines).

For the current main figure and Nine Species supplement, use the
[paper figure recipe](paper_figures.md), which identifies
the retained campaign inputs and exact rendering commands.

Start in the repository root after `uv sync --extra dev`. The
examples use absolute campaign paths and separate native, formatted and scored
outputs:

```bash
export ALPHANOVO_CHECKOUT="$PWD"
export BASELINES_CHECKOUT=/path/to/alphanovo_baselines
export CAMPAIGN_ROOT=/shared/benchmark/campaign_name
mkdir -p "$CAMPAIGN_ROOT/logs"
```

## Preparation

Declare source spectra, exclusions, label-confidence filters, output names and
retention-time units in `$CAMPAIGN_ROOT/config/prepare.yaml`, with a fresh
`output_dir`. Run:

```bash
uv run python -m experiments.benchmark.prepare "$CAMPAIGN_ROOT/config/prepare.yaml"
```

This writes equivalent labeled HDF/MGF inputs, `references.parquet`,
`input_mapping.parquet`, `references.yaml` and a population summary. See the
preparation guide for the [label-confidence filter](preparation.md#label-confidence),
the [PSM selection rule](preparation.md#psm-selection),
YAML schema, acquisition reconstruction, Nine Species and PTM construction.

## Model inference

The [AlphaNovo inference settings](methodology.md#alphanovo-inference) describe
beam search, precursor matching and candidate selection.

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
and reference PSM denominators. See the [evaluation methods](methodology.md#matching-and-denominators)
for how missing predictions affect recall and precision.

To analyze one declared cohort with the same configuration, add
`--dataset five_deleaked --species chromera_velia`. Its products go under
`output_root/species/five_deleaked/chromera_velia`; use the complete comparison
for pooled figures.

## Figures

Rendering requires system-installed Arimo (`fonts-croscore`). The
[model registry](config/models.yaml) selects the displayed models. Set
`BENCHMARK_CONFIG_ROOT` to the registry directory for the scored campaign.

For Figure 2, configure the HLA cohorts, full and held-out references, model
predictions, binding annotations and fresh score destinations in the campaign's
[HLA configuration](config/hla.json).
Run HLA scoring and rendering from the suite root because reference paths in
`cohort.json` resolve from the working directory.

Save both HLA accuracy products before rendering:

```bash
export HLA_CAMPAIGN_CONFIG="$CAMPAIGN_ROOT/config/hla.json"
for cohort in hla1_pxd6939 hla2_pxd6939; do
  uv run python - "$cohort" <<'PY'
import os
import typer
from experiments.immunopeptidomics.shared.novor import save_scores

os.chdir(os.environ["CAMPAIGN_ROOT"])
typer.run(save_scores)
PY
done
```

These commands write `psm/<model>.parquet`, `metrics.csv` and `deleaked/` products
from the configured full cohort. Generate the digest description from the same
prepared references, beside the species analysis products:

```bash
uv run python -m experiments.benchmark.digest_profile \
  "$CAMPAIGN_ROOT/prepared/species/references.parquet" \
  "$CAMPAIGN_ROOT/scored/species/digest_profile_five_deleaked.csv"
```

Render Figure 2 and its supplements from the scored species and HLA cohorts.

```bash
export BENCHMARK_SUITE_ROOT="$CAMPAIGN_ROOT/scored/species"
export BENCHMARK_CONFIG_ROOT="$PWD/experiments/benchmark/config"
figure_dir="$CAMPAIGN_ROOT/figures/species_hla"

export render_hla='
import os
from experiments.benchmark.compositing.render_benchmark import app

os.chdir(os.environ["CAMPAIGN_ROOT"])
app()
'
uv run python -c "$render_hla" --refresh-data --output-dir "$figure_dir"

uv run python -m experiments.benchmark.compositing.render_unfiltered_bars \
  --figure-data "$figure_dir/cache/base_figure_data.zip" \
  --output-dir "$CAMPAIGN_ROOT/figures/four_species_unfiltered"

uv run python -m experiments.benchmark.compositing.render_regime_curves \
  --figure-data "$figure_dir/cache/base_figure_data.zip" \
  --psm-root "$CAMPAIGN_ROOT/scored/species" \
  --output-dir "$CAMPAIGN_ROOT/figures/supplementary"

uv run python -m experiments.benchmark.compositing.render_score_densities \
  --before AlphaNovo --after AlphaNovo-head \
  --psm-root "$CAMPAIGN_ROOT/scored/species" \
  --output-dir "$CAMPAIGN_ROOT/figures/score_densities"
```

Figure 2 shows accepted PSM counts at ≤5% pseudo-FDR, precision–coverage curves
and HLA accuracy, recovery and motif panels. See the
[selection rule](methodology.md#matching-and-denominators).
`--pseudo-fdr` sets the target. The renderer writes `benchmark_composite.pdf`,
its PNG preview and plot data at `<output-dir>/cache/base_figure_data.zip`.
Omit `--refresh-data` to reuse that ZIP, or pass another with `--figure-data`.
The renderer reads scored PSMs from `BENCHMARK_SUITE_ROOT` for the acceptance
statistics on every run. `--peptide-identities` adds unique modified-peptide
counts to `statistics.csv`.

`render_unfiltered_bars` shows peptide recall and precision before score filtering.
`render_regime_curves` plots precision–recall, precision–coverage and
recall–coverage at every native-score threshold for each of the three regimes.
`render_score_densities` scores the same AlphaNovo predictions by the beam score and by
the confidence head. For each regime it draws the score histograms of correct and
incorrect PSMs and the calibration curve of both scores.

The PTM supplement shows peptide recall for the head-to-head and capability
comparisons. Run the renderer once per family with `--min-psms 0` to include sparsely
sampled strata.

```bash
for family in head_to_head capability; do
  BENCHMARK_SUITE_ROOT="$CAMPAIGN_ROOT/scored/ptm" \
    uv run python -m experiments.benchmark.ptm_holdout_rows \
    --cell-root "$CAMPAIGN_ROOT/prepared/ptm" --family "$family" \
    --min-psms 0 --out-dir "$CAMPAIGN_ROOT/figures/ptm_rows"
done
```

The Nine Species renderer requires `--config`. The suite supplies
`config/nine_species/figure.json`, with paths to the scored cohorts and model
registry relative to the JSON file.

```bash
uv run python -m experiments.benchmark.nine_species_composite \
  --config "$CAMPAIGN_ROOT/config/nine_species/figure.json" \
  --output-dir "$CAMPAIGN_ROOT/figures/nine_species"
```

Both the full and strict Nine Species cohorts require saved curves and bootstrap
draws.

The PTM training-support analysis uses strata with at least 200 PSMs and
the training census for the producing checkpoint.

```bash
BENCHMARK_SUITE_ROOT="$CAMPAIGN_ROOT/scored/ptm" \
  uv run python -m experiments.benchmark.ptm_support_performance \
  "$CAMPAIGN_ROOT/prepared/ptm" /shared/checkpoint_training_support.csv \
  --out-dir "$CAMPAIGN_ROOT/figures/ptm_support"
```

It saves the plotted modification strata, descriptive Spearman correlations and
PDF/PNG relationship panels. Overlapping strata are described without treating
them as independent observations.

For AlphaNovo and InstaNovo+ precision and recall by proximity to AlphaNovo
training peptides, see the [training-proximity workflow](training_proximity/README.md).

To reproduce the vocabulary tables, supply the alphabet and identifier of the
evaluated AlphaNovo checkpoint alongside the comparator vocabularies.

```bash
uv run python -m experiments.benchmark.vocabulary_inventory \
  --alphanovo-alphabet "$CAMPAIGN_ROOT/config/alphabet.json" \
  --alphanovo-checkpoint "1009357/model-epoch07-step115000-peprecall0.6207-shared-mass-basis.ckpt" \
  --comparator-vocab-dir "$CAMPAIGN_ROOT/config/vocabularies" \
  --output-dir "$CAMPAIGN_ROOT/tables/vocabulary_inventory"
```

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
`--cfg hydra`. If the site requires a QoS, append `+hydra.launcher.qos=<qos>`
with the site value. The `+` prefix is required because the preset omits QoS.
Submit after preparation by adding a SLURM dependency.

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

After preparation, submit each model independently. Submit its
[prediction formatting](#prediction-formatting) command with `sbatch --parsable`
and an `afterok` dependency on all of that model’s inference jobs. For the
two-model example below, save the returned formatting job IDs in
`format_alpha_job` and `format_casanovo_job`.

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
  --wrap='uv run --no-sync python -c "$render_hla" --refresh-data --output-dir "$CAMPAIGN_ROOT/figures/species_hla"'
```

The [canonical benchmark suite](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/README.md)
contains the inputs, results and reproduction commands for the manuscript benchmarks.
