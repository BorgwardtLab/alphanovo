# Benchmark scoring and figures

Start with the [benchmark overview](../../docs/benchmark-overview.md) for the
complete flow, repository responsibilities and the files connecting each stage.

AlphaNovo scores standardized model predictions against separate curated
references, estimates uncertainty and renders species/HLA, PTM and nine-species
comparisons. Common cohort preparation and acquisition reconstruction live alongside this
workflow. Baseline execution and model-specific preparation and prediction
formatting belong to the private
[baselines repository](https://github.com/BorgwardtLab/alphanovo_baselines).
The scorer uses the existing mass metrics in `alphanovo.utils.mass_metrics`.

Run commands from this repository root after `uv sync --extra dev`. Figure
rendering requires system-installed Arimo (`fonts-croscore`). Model weights and
native baseline environments are needed for inference, not scoring or rendering.

## Model inputs

The [preparation workflow](preparation.md) writes equivalent labeled HDF/MGF
inputs, `references.parquet` and `input_mapping.parquet`. It retains the first
exact PSM occurrence within each dataset/species, using acquisition identity and
complete peptide annotations. Different labels for one physical spectrum remain
separate entries. Each model predicts each retained entry.

The private [prediction formatter](https://github.com/BorgwardtLab/alphanovo_baselines/blob/fix/hla-acquisition/integration/experiments/benchmark/FORMATTING.md)
uses the mapping to write `dataset`, `species`, `input_file`, `input_entry_id`
and required `pred_masses`; public scoring does not infer prediction masses from peptide labels. Acquisition `source_file` and `source_spectrum_id` are
metadata. The AlphaNovo adapter selects the configured beam and derives exact
residue masses from native token IDs and the saved checkpoint vocabulary.

Tables may be CSV, Parquet or Parquet shard directories; masses are JSON arrays
in CSV. Optional `score` supplies native confidence. Empty mass lists are
abstentions; null masses retain unresolved emitted residues as precision errors.
Missing predictions remain recall misses. Duplicate or unexpected entry
predictions fail. Scoring keeps the reference table's order and population.

Prediction excludes reference peptide columns from dataset loading and bypasses
target length and coverage filtering. Labels stay in the input files for scoring.
Training and evaluation with metrics require and tokenize the target columns.

Use canonical model names, such as `AlphaNovo`, `InstaNovo+` and `RNoVA`, in
scoring and figure configurations for consistent display names and colours.
Model identities come from configuration keys; native filenames may retain
their original names because their paths are explicit.

For example, `scoring.yaml` selects:

```yaml
references:
  - path: inputs/references.parquet
    dataset: nine_species
    species: apis_mellifera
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

The private formatter takes an explicit public analysis settings file:
[`config/analysis.yaml`](config/analysis.yaml), or
[`config/analysis_ptm.yaml`](config/analysis_ptm.yaml) for the PTM campaign seed.
It supplies reference/prediction paths without changing those scientific settings.
Include any `pooled_groups` in the selected analysis file.

Paths resolve against the configuration file. Choose a fresh `output_root` for
each analysis so products from different calculations cannot mix. Use a separate
configuration for a different shared population or model selection. Run:

```bash
uv run python -m experiments.benchmark.score /path/to/scoring.yaml
```

To score one declared species cohort with the same inputs and metrics:

```bash
uv run python -m experiments.benchmark.score /path/to/scoring.yaml \
  --dataset nine_species --species mus_musculus
```

This runs the same analysis for the selected cohort under
`output_root/species/nine_species/mus_musculus`.
The reference table fixes the cohort, including entries with no model prediction.
Invalid references stop scoring. Use the complete-suite command for comparisons
that pool several species.

The analysis writes `master_table.csv`, per-model `psm/` tables, paired bootstrap
products under `bootstrap/results/`, and precision curves with their uncertainty
under `curves/<dataset>/<model>/`. Curve settings, availability and PSM
denominators are saved with the products. Every reference entry contributes to
recall; every emitted entry prediction contributes to precision. Reports distinguish
PSM counts from unique acquisition-spectrum counts. See
[methodology.md](methodology.md) for definitions.

An explicit `pooled_groups` mapping selects additional PSM-weighted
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

Rendering uses the shared Figure 6 typography and artwork checks. Each workflow
selects its canvas height: PTM composites use a local page size, HLA motif atlases
use fixed facet counts per page, and precision atlases grow with their panel grid.

The [model registry](config/models.yaml) selects model identities and applicability.
Species identities and reference PSM counts come from the saved analysis products.
`BENCHMARK_CONFIG_ROOT` selects another registry directory. HLA additionally uses
[hla.json](config/hla.json), selected with `HLA_CAMPAIGN_CONFIG`: curated full and
held-out references, standardized predictions, inference-population membership
and prepared binding annotations. Its paths resolve against that JSON file.
The `pred_dirs` and `input_spectra` maps must select the same canonical model
names. The private HLA formatter converts native model names once, including
the `set` field in HLA-II binding annotations. Pass `--binding-annotations` to
that formatter and use the resulting `binding_annotations.parquet` in this
configuration; `GT` and the scientific annotation fields are preserved.
HLA references retain sample and allele annotations from the prepared HDF.
Length scores and paired motifs align by prepared entry IDs, preserving distinct
labels for one acquisition. The cohort JSON names the full prepared reference;
held-out references select entries from it without changing their labels.

Save HLA accuracy once before rendering, using fresh `eval_dir` paths in the
selected HLA configuration:

```bash
HLA_CAMPAIGN_CONFIG=/path/to/hla.json uv run python -m experiments.immunopeptidomics.shared.novor hla1_pxd6939
HLA_CAMPAIGN_CONFIG=/path/to/hla.json uv run python -m experiments.immunopeptidomics.shared.novor hla2_pxd6939
```

This writes `psm/<model>.parquet` and `metrics.csv` for the full cohort and its
`deleaked/` subset. Both use the common entry alignment and mass-match counts.
Prediction identities and masses are checked against the full cohort before
held-out selection. HLA length and recovery panels read these saved counts;
discovery and binding populations remain independently configured.

Point the renderer at the scored products and normalized HLA inputs:

```bash
export BENCHMARK_SUITE_ROOT=/path/to/scored/species
export HLA_CAMPAIGN_CONFIG=/path/to/hla.json
export ALPHANOVO_BENCHMARK_OUTPUT_DIR=outputs/benchmark/figures/species_hla
uv run python -m experiments.benchmark.compositing.render_benchmark --refresh-data
```

Species rendering reads reference PSM counts from saved curve availability,
alongside the saved curves and bootstrap products. It does not recalculate
them when layout changes. It also consumes the curated
`digest_profile_five_deleaked.csv` beside the scored products. The composite centers its shared legend at the
bottom, stacks RF above CT and MD above RN, and emits no separate model legend.
HLA accuracy figures consume saved match counts; motif analyses consume standardized backbones and binding annotations.
`ALPHANOVO_HLA_OUTPUT_DIR` selects standalone HLA panel outputs; it defaults to
`outputs/benchmark/hla`.
After migrating an existing HLA configuration and binding annotations, rebuild
the figure data with `--refresh-data`; caches with native model names are rejected.

For the `ptm_holdout` dataset, scoring also writes
`metrics/ptm_holdout_bootstrap.parquet` with one shared backbone draw stream
across overlapping strata. It uses the configured bootstrap settings. The PTM
renderer requires this saved product and the curated stratum manifest:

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

Configure complete labeled spectra, the checkpoint and output directory in
[`run_alphanovo.yaml`](run_alphanovo.yaml).
Inspect a submission with:

```bash
uv run python scripts/inference.py +benchmark=run_alphanovo \
  inference.model.checkpoint=/shared/model.ckpt \
  inference.peak_path=/shared/prepared/mouse.hdf --cfg job
```

Replace `--cfg job` with `--multirun` to submit through the selected Hydra launcher.
Run each prepared file separately so native acquisition identifiers can repeat
across files while the formatter retains the prepared filename.
For HLA inference, use the matching experiment configuration:

```bash
uv run python scripts/inference.py +immunopeptidomics/hla_1=inference \
  inference.model.checkpoint=/shared/hla_model.ckpt \
  inference.peak_path=/shared/hla_run.hdf --cfg job
```

Use `hla_2` for class II. Supply each acquisition through `inference.peak_path`.
Validate acquisition precursors and isolation windows without
modifying the HDF:

```bash
uv run python -m experiments.benchmark.curated_inputs "$INFERENCE_HDF" \
  --precursor-match-mode window
```

Use the same labeled cohort for inference and scoring. Regenerate complete files
through the preparation workflow when acquisition inputs change.
Existing frozen sources, predictions and receipts remain on the pool.

## Acquisition preparation

Use the maintained [preparation workflow](preparation.md) for trusted labeled
cohorts and acquisition reconstruction. Common preparation owns exclusions,
complete labels and native-format mappings. Private runners consume the resulting
files without further cohort selection. HLA discovery inputs remain separate
from labeled benchmark cohorts.

Regenerate complete files when acquisition fields or reference chemistry change.
Recompute scores, uncertainty estimates and figures for changed references.
Preserve existing campaign artifacts in their current locations.
