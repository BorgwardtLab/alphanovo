# De novo peptide sequencing benchmark

This benchmark compares AlphaNovo with native de novo sequencing baselines on a
common spectrum population using shared, PTM-aware mass matching. It supports two
main products: **Figure 2**, the species and PXD006939 HLA comparison, and the **PTM
benchmark**, which contrasts fixed-vocabulary sequencing with RNoVA's
modification-discovery-and-sequencing workflow.

This repository contains shared input preparation, saved-output adapters,
scoring, uncertainty estimation, figure producers and AlphaNovo inference.
Baseline environments, setup recipes, launchers, execution helpers and their tests
live in the [shared baseline runtime](#baseline-execution-source).
Large inputs, checkpoints, licensed predictors and generated results also live on
shared storage; a checkout or figure download alone is not a reproduction bundle.

## Model inputs and reference separation

Headline comparisons use the same acquisition m/z and charge for every model.
AlphaNovo uses isolation-window constrained decoding with complete window metadata
from the original acquisition. Decoding in ppm mode is a separately declared condition.
Setting the mode does not prepare these inputs: the observed-input registry roots
do not supply isolation windows. Stage fresh native HDFs with all three instrument
window fields and their acquisition receipts; retain the labelled references separately.
Missing window metadata stops inference, without a ppm fallback or a row drop.
Labelled Arrow/HDF tables must carry `precursor_mz_observed` and `charge_observed`;
precursor m/z must be finite and positive, and charge must be an explicit
nonnegative integer. Charge zero marks a common-unavailable reference row.
Never copy the spectral-library `precursor_mz` or search-assigned `charge` into
these fields. The builders write acquisition charge into the HDF model's `charge`
column and use the same values for MGF `PEPMASS` and `CHARGE`.

MetaPTCM's annotation path can combine raw m/z with PSM-derived charge; a column
named `charge` is not evidence of an acquisition measurement. Backfill from the
original raw/mzML selected-ion metadata, joining project, raw filename, and the
original source scan. Reindexed benchmark `spec_idx` is not a source scan. Retain
every reference opportunity; missing acquisition metadata needs an explicit
experimental decision, never a search-derived substitute or an implicit row drop.

Reference MGFs retain `SEQ` for scoring. The competitor runner stages a separate
MGF containing only spectrum identities, acquisition headers, and peaks before
native inference; reference sequences, protein hits, and search scores are absent.
AlphaNovo receives a separate acquisition-only HDF with empty reference fields,
so reference tokenization and length/coverage filters cannot change inference
opportunities. Native reference metrics are disabled; scoring uses the original
labelled HDF. Reference parsing failures stop scoring and conversion instead of changing denominators.

The `*_observed` registry paths identify fresh inputs that require preparation.
Earlier theoretical-mass/search-charge predictions and published figures are
historical: rebuild inputs, rerun inference, then rescore and regenerate caches,
bootstraps, cores, motifs, and figures. A fresh rendering cannot repair old model
inputs. Every campaign requires acquisition source evidence; checkpoint-linked
training independence remains unverified.

### Rebuild acquisition inputs

Run from the repository root. Extract each original acquisition in a prepared
AlphaRaw Pixi environment; submit extraction through `sbatch` with the site's CPU
partition and a capped array for independent files. These commands create fresh
outputs; choose approved destinations before running them on shared storage.

```bash
pixi run --frozen --no-install --manifest-path "$ALPHARAW_MANIFEST" \
  python -m experiments.benchmark.acquisition_native extract \
  "$RAW_FILE" "$ACQUISITION_METADATA"

uv run --no-sync python -m experiments.benchmark.acquisition_backfill \
  "$ARROW_SOURCE" "$ACQUISITION_MANIFEST" "$OBSERVED_ARROW" \
  --scan-column "$SOURCE_SCAN_COLUMN" --scan-offset "$SOURCE_SCAN_OFFSET"
```

The extraction output contains acquisition `spec_idx`, `rt`,
`precursor_mz_observed`, and `charge_observed`, without peptide assignments.
Thermo extraction enables DDA trailer metadata to recover charge and monoisotopic
m/z, retaining the instrument reader's isolation-center fallback when mono m/z
is absent. The CSV manifest maps exact source identities to those Parquet files:

```csv
metadata_project_name,metadata_partition_name,metadata_raw_name,acquisition_metadata,source_mz_kind
project,partition,raw_name,acquisition/run.parquet,isolation-center
```

Use the literal identity strings from the source Arrow; relative metadata paths
resolve against the manifest directory. Verify the original scan column and its
offset from producer evidence. Declare each identity's original m/z convention
in `source_mz_kind`: `monoisotopic`, `isolation-center`, or
`thermorawfileparser-2.0` for that converter's documented selected-ion rule;
backfill checks existing observed m/z against that declared acquisition field.
It requires complete, unique scan matches and retention-time parity at source
float precision, and never chooses a nearby scan or tries both conventions.
The new observed m/z always comes from acquisition DDA/selected-ion metadata.
Original reference fields, row order, and search
charge remain intact for source matching. The builders then assign acquisition
charge to the model-facing HDF and MGF fields. Explicit charge zero retains an
unknown-charge reference row. Every model receives only the same charge-known
subset; scoring restores unknown rows as blank predictions with NaN confidence
in the full denominator, including PTM stratum aliases. They count as recall
misses and do not add emitted predictions to the precision denominator. No search
charge replaces them. Negative, missing or nonintegral charge metadata still
fails validation. Entirely unknown-charge HDF inputs stop before inference; the
generic MGF wrapper can still invoke a model on an empty staged input. Current
affected PTM strata all contain charge-known spectra.

For selected scans, `acquisition_thermo_native` and `acquisition_mzml_native`
accept `SOURCE SELECTION.parquet OUTPUT.parquet`. The selection contains unique
zero-based acquisition `spec_idx` values. Both extract metadata without decoding
fragment arrays. `acquisition_hdf SOURCE METADATA DESTINATION --scan-offset N
--source-mz-kind KIND` preserves an existing unlabelled peak HDF while replacing
its precursor fields from independently extracted acquisition metadata.

Rebuild the species cohort with `build_five_v083_deleaked` and the PTM cohort with
`build_ptm_holdout_cell build`, preserving the declared sampling settings and
full stratum inventory. An existing declared cohort may instead be refreshed in
place in its original row order into a fresh destination, without drawing a new
sample. Retain its original source scans and reference chemistry. MGF retention
times convert the Arrow/HDF minute values to seconds. Use the registry's fresh `*_observed` roots or a separate
campaign registry. Rebuild HLA HDFs from the corresponding acquisition-backed
references before exporting MGFs. The input staging commands are invoked by the
native benchmark launchers; scoring continues to read the labelled references.

The prepared Figure 2 window generation is in shared storage at
`/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/plans/figure2_window_20261018T073853Z`.
Its `inputs/completion.json` binds the new native HDFs and window receipts.
With validated scoring and uncertainty products present, resume the current
publication with:

```bash
bash /fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/plans/figure2_digest_recovery_20261018T103557Z/render_v4/run_figure2.sh
```

The current publication excludes RNoVA results produced with scientific pipeline
modifications and omits checkpoints inapplicable to the species/HLA comparison.
The launcher reuses completed scoring and uncertainty products and rebuilds fresh
plot data with the declared model selection.

This generation covers Figure 2 only. The separate PTM generation is documented in
[the shared PTM plan](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/plans/ptm_window_ppm_20261018T094513Z/README.md).
It uses window mode except for the eleven explicitly approved Heymann acquisition
sources, which use 50 ppm mode while their missing isolation widths remain unresolved.
Routing follows the exact source allowlist, including within mixed-source strata.

## Comparisons and cohorts

[Datasets](config/datasets.yaml) define input cells; [models](config/models.yaml)
define checkpoints, native settings, output adapters, and applicable cells.
Campaign-specific registries take precedence through `BENCHMARK_CONFIG_ROOT`.

| Comparison | Population and interpretation |
| --- | --- |
| Figure 2 species panels | The `five_deleaked` cell originates from the official MetaPTCM v0.8.3 Arrow validation split. Test products contain **Chromera velia, Oryzias latipes, Neurospora crassa, and Phaeodactylum tricornutum**. **Monodelphis is validation-only**, excluded from test metrics, aggregates, bootstrap populations, and figures. |
| Figure 2 HLA panels | PXD006939 HLA-I and HLA-II, using declared run lists and the existing reference holdout. HLA-I length panels use reference lengths 8–11 aa. Run lists must not be inferred from successful predictions. |
| PTM benchmark | `ptm_holdout`: 75 materialized modification strata, each with at least 3 PSMs and at most 5,000. The primary display uses the 58 strata with at least 200 PSMs; the complete inventory retains all 75. A display floor is not an inference eligibility rule. |
| Additional registered comparisons | `five_leaked` and the re-released `nine_species` benchmark ([Wen & Noble, 2024](https://doi.org/10.1038/s41597-024-04068-4)). These are distinct populations, not substitutes for the Figure 2 test cohort. |

For an incomplete HLA model cohort, declare the model and its failure reason in
`unavailable_models` in the campaign configuration. Every registered model must
have either a prediction directory or an explicit unavailability reason. Preserve
the common reference cohort; absent native runs do not become zero-valued results.

A PTM spectrum can belong to several strata. Reference annotations define those
groups and the scoring targets; they must not supply discovery candidates or guide
candidate revisions. Grouping therefore enriches discovery inputs for known
reference modifications—it is not an unselected open-discovery experiment.

Other HLA studies, augmented-FASTA searches, extra predictor comparisons, and
standalone motif atlases are outside this worktree's active scope. Their source is
archived under
`/fs/pool/pool-mann-borgwardt/alphanovo/source-archives/hla-extras-20260923T184902Z/`
and `hla-extra-workflows-20260923T184902Z.zip`. The shared FASTA-extension CLI is
also outside this benchmark's scope; its behavior follows `main`.

## Models and native inference

The registry includes AlphaNovo, Casanovo, InstaNovo, InstaNovo+, PiPrimeNovo,
AdaNovo, PiHelixNovo, PiHelixNovo2, RefineNovo, ContraNovo, ModaNovo, and RNoVA.
InstaNovo-P and PrimeNovo-PTM are PTM-specific baselines. Registration does not imply
inclusion in every panel: applicability, decoder capability, and task completion
are recorded separately.

### Baseline execution source

Use each model's native adapter and declared settings. Baseline setup and execution
are maintained in the
[shared source release](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/README.md):

```bash
BASELINE_SOURCE=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/source
(
  cd "$BASELINE_SOURCE"
  unset PYTHONPATH
  uv sync --frozen --extra dev
  uv run --frozen python -m experiments.benchmark.repair_campaign --help
)
```

The shared source preserves the original package layout, model runners, setup
recipes, Pixi manifest and lockfile, native compatibility patches, configuration,
and execution tests. Its `experiments/benchmark/README.md` and `envs/README.md`
describe preparation and execution. Native source checkouts, weights and installed
environments remain separate artifacts; the export does not duplicate them.
Run baseline commands from that source directory, with its own prepared runtime,
without this checkout's `PYTHONPATH`. The repository does not import shared
execution code when preparing inputs, loading saved predictions or making figures.
Existing campaigns retain their recorded frozen sources and runtimes; the release
above is the maintained execution-code location, not a replacement producer for
completed runs.

[`models.yaml`](config/models.yaml) retains scoring routes, checkpoint and decoder
metadata. Its baseline `run_cmd` paths are relative to the shared source root.
AlphaNovo's own [runner](model_runners/alphanovo/run.sh) and `submit` CLI remain
in this repository; `submit` selects AlphaNovo only.

Important execution constraints:

- **AlphaNovo:** run the registered joint-decoder checkpoint in its pinned source
  checkout. Persist the ordered alphabet, export best-beam predictions without
  native reference metrics, and score them with the shared scorer.
- **Casanovo:** use 5.2.1 or later within the pinned range and the declared beam-10
  configuration. Version 5.2.0 mishandled N-terminal modification placement.
- **InstaNovo / InstaNovo+:** preserve native knapsack decoding; refinement also
  requires the base transformer checkpoint. Prepare caches explicitly before
  frozen runs; changed inputs or cache producers require a fresh cache.
- **PiPrimeNovo / RefineNovo:** retain beam 40 and precursor-mass control at 0.1 Da.
  Use private working directories for native fixed-name outputs. RefineNovo loads
  a separately prepared imputer library, not a shared inference-time JIT cache;
  see [the CTC setup](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/source/experiments/benchmark/envs/ctc/README.md).
- **PiHelixNovo / PiHelixNovo2:** these are separate sources and checkpoints. The
  pinned `helixnovo` Torch/CUDA stack requires compatible hardware such as L40S;
  do not run it on H100 merely because the job starts. See
  [V1](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/source/experiments/benchmark/envs/helixnovo/README.md) and [V2](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/source/experiments/benchmark/envs/helixnovo2/README.md).
- **ModaNovo:** retain the pinned v1.0.0 release and packaged greedy decoding.
  The runner enables Numba bounds checks so invalid peak arrays fail through the
  native parser instead of unsafe buffer reads. Do not discard or renormalize
  signed precursor-penalized confidence scores.

### Checkpoint capability evidence

Decoder representability is not training independence or proof of chemical
identification. Audit the actual saved vocabulary when replacing a checkpoint;
model-family names and observed benchmark scores are not capability evidence.

AlphaNovo's registered alphabet represents the materialized PTM strata, so its
endpoint is sequencing with supported modifications—not discovery of previously
unknown chemistry. Other fixed-vocabulary models have narrower, checkpoint-specific
support. InstaNovo-P supplies phospho S/T/Y tokens; PrimeNovo-PTM's `B` token is a
mass-only 79.9663-Da token, not a residue-specific phosphosite annotation. RNoVA's
candidate inclusion is a discovery outcome, never guaranteed support.

[ptm_holdout_panels.py](ptm_holdout_panels.py) defines the pinned capability mappings
and exports `ptm_checkpoint_capabilities.csv`, alongside
`ptm_population_availability.csv` and `ptm_estimand_sensitivity.csv`. Keep these
companions with the figures, including unavailable outcomes and distinct estimands.

### RNoVA author protocol

Use the author's supported native workflow and checkpoint, with the
[upstream worked example](https://github.com/zqq66/RNovA#quick-start-end-to-end)
settings: `USE_UNIMOD=true`, `TOPK_PTM=10`, native greedy decoding, and SeqFiller
batch size one. These replace the historical custom top-three profile; new pins
record the settings, and old pins are rejected. Unsupported named candidates or
insufficient native discovery evidence fail explicitly; do not narrow the
vocabulary after inspecting test recall to rescue selected strata.

The [native directory workflow](https://github.com/zqq66/RNovA/blob/master/RNovA.sh)
shares one discovered candidate list across its input MGFs. Prepare a deduplicated,
sequence-blind mixed discovery input before scoring by reference PTM. Define the
run/study population before looking at outcomes; reference PTM names must not
partition discovery, supply per-spectrum candidates, or choose a winning protocol.
The shared runtime's `rnova_discovery_pool` and `rnova_pool_scatter` commands retain
exact spectrum mapping and restore per-stratum scoring order. Historical independent
per-stratum discovery is a separate sensitivity condition, not the new baseline.
The refreshed Arrow/HDF carries the canonical `acquisition_metadata` path and
original `acquisition_spec_idx` after the declared source offset. Together they identify the physical spectrum for
deduplication, including file aliases across studies. All aliases must agree on
acquisition m/z, charge, retention time and peaks; conflicting inputs fail.

After building the observed-input PTM cohort and preparing the native runtime,
the benchmark dispatcher runs one pooled task. Its equivalent command is:

```bash
(
  cd "$BASELINE_SOURCE"
  unset PYTHONPATH
  uv run --frozen python -m experiments.benchmark.rnova_ptm \
    ptm_holdout "$NEW_RNOVA_PREDICTION_DIR" --model RNoVA
)
```

Submit native inference through `sbatch`. Both the selected output directory and
its sibling `.pooled` workspace must be new. The command stages label-free input,
runs native discovery and sequencing, checks the UniMod/top-ten settings, and
restores each stratum's scoring order. Per-stratum PTM dispatch is rejected.

Keep the native internal target/decoy path-quality filter. Evaluate all raw
stage-five predictions with the shared accuracy endpoint; final peptide-FDR
selection is a separate native diagnostic. Do not publish a shared RNoVA
`fdr_recall` statistic. Missing discovery or partial inference is unavailable,
while a completed base-vocabulary run may have zero recall.

The authors also describe SeqFiller with supplied PTM amino acids and optional
routine-search spectrum calibration in the
[preprint](https://assets-eu.researchsquare.com/files/rs-6950964/v1_covered_71fcfe6c-c662-499a-90c0-12573ecb24cb.pdf).
A known-chemistry candidate condition must use an independently specified
experiment-level vocabulary and be labelled conditional sequencing. Search-based
calibration needs its actual producer, inputs, and settings; it does not authorize
replacing individual precursor masses or charges with their reference assignment.
No search-assisted calibration condition is implemented or validated here.

Historical per-stratum and pooled results are excluded from this comparison;
the revised settings do not repair their inputs or inference provenance. The
[fresh acquisition campaign status](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/README.md)
and its [job ledger](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/plans/session_jobs.json)
record current runs and pending checks. See [runtime instructions](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/source/experiments/benchmark/envs/rnova/README.md).

## Scoring and uncertainty

The [methodology and alphabet-fairness guide](../../docs/benchmark_methodology.md)
details native-token interpretation, spectrum alignment, metric boundaries, and
the focused regression-test commands.

The evaluation unit is a spectrum with an authoritative reference. AlphaNovo uses
saved best-beam IDs and the **saved alphabet**, aligned by `spec_idx`; its saved
`truth` field is not the scoring reference. Competitor adapters preserve native
output semantics and raw input-row identity. Equal row counts alone do not prove
alignment: chemistry, localization, charge, and precursor identities must agree.

[The prediction parser](../../external_model_evals/peptide.py) preserves numeric,
named, and UniMod annotations independently of the model's training vocabulary.
The evaluation alphabet includes reference-only and prediction-only masses.
Stacked modifications are summed at their declared site; terminal deltas attach
to the adjacent residue rather than adding an amino acid. Unresolved reference
chemistry raises. Unresolved emitted predictions remain incorrect emissions;
missing predictions remain recall misses. Neither may silently shrink the cohort.

[The shared metric](../../alphanovo/utils/metrics.py) uses NOVOR cumulative-mass
alignment: **less than 0.5 Da cumulative deviation and less than 0.1 Da per aligned
residue**. A peptide match requires equal, nonzero lengths and every residue to
match. This measures mass-consistent sequence recovery, not unique PTM chemistry,
isomer identity, or experimentally established localization.

- **Peptide recall:** matching PSMs / all reference-labelled spectra.
- **Peptide precision:** matching PSMs / emitted predictions in the evaluated cohort.
- **Amino-acid recall and precision:** matched residues / reference and predicted
  residues, respectively, using the same mass representation.
- **HLA reference recovery:** unique reference backbones recovered by a matching
  prediction on a corresponding labelled spectrum. This is distinct from PSM recall
  and is not an augmented-database search.
- **HLA motifs:** paired search/prediction populations, using NetMHCpan-4.2 binder
  membership for class I and NetMHCIIpan-4.3 cores for class II. Figure 2's `N` is the
  contributing paired spectrum count; population accounting is unchanged by omitting
  eligible totals and retention percentages from titles.

Raw accuracy does not use a favorable confidence cutoff. Precision–recall curves
use native model rankings. Missing confidence is not invented; AUC is undefined
when no predictions have ranked confidence. Where reported, recall at empirical
FDR is retrospectively calibrated on the evaluated labels, not a prospective FDR
guarantee. RNoVA is excluded from that endpoint by policy.

Primary estimates are **spectrum weighted**. Default uncertainty uses 5,000 paired
bootstrap replicates with seed 42, resampling I/L-normalized peptide-backbone
clusters. Shared backbones receive the same weights across overlapping strata.
Report spectra and distinct backbones together; fewer than 32 backbones is a
low-effective-sample warning, not an inference exclusion. Spectrum resampling and
equal-backbone weighting are separately named sensitivities.

Macro comparisons require the same explicitly declared stratum cohort across
models and joint backbone draws. Do not silently intersect available strata or
permute independent stratum replicates. Undefined or insufficiently supported
intervals remain NaN with a reason; completed zero performance remains zero.
Percentile bounds are not clipped to include the point estimate. PR bands are
pointwise, not simultaneous guarantees. Training-support correlations are
descriptive because strata share spectra and backbones.

### Reference repairs and refreshes

[repair_ptm_references.py](repair_ptm_references.py) makes explicit annotation-only
repairs to derived references. Stratum assignment may use modified-residue mass
equivalence, but must not rename a modification while leaving an incompatible
backbone unchanged. Internal-M shifts mislabelled as terminal Met→Hse retain their
site and the explicit `MassShift:-29.992806@M` annotation, without a chemical-identity
claim. Spectra, precursors, input MGFs, saved predictions, and row order stay intact.

Select repair evidence explicitly through `DatasetCell.reference_repair` or
`--reference-repair`. Unclaimed rows retain strict chemistry checks. Original or
explicitly repaired HDF annotations—not historical MGF `SEQ` labels—define scoring
truth. Changes to inputs, parsing, scoring, or producer semantics require explicit
rescoring and rebuilding of bootstrap and plot caches. Same-path changes are not
automatically detected.

## What the results support

Scientific input validation, training independence, model selection, calibration,
and biological validation are different claims. A passing execution or scoring
check establishes neither the others nor historical file-content authenticity.

The registered joint AlphaNovo checkpoint lacks a complete checkpoint-linked
training, initialization, augmentation, and selection history. Its metadata records
validation-based checkpoint selection, which does not establish test-set leakage.
Construction-time peptide exclusions and a training-corpus
census do not establish independence of those particular weights. **Held-out
independence remains unverified**, including for PXD006939. Keep validation and
test evidence separate; `--require-held-out` cannot certify missing lineage.

The primary AlphaNovo species, PTM and HLA comparisons use isolation-window
constrained decoding with independently acquired precursor m/z, charge, window
target and offsets. Missing window metadata must not be inferred from reference
labels. Decoding in ppm mode remains a separate condition; changing the mode requires
fresh inference and downstream products. Native decoding settings differ by model.
The current PTM generation declares the source-specific ppm exception above; it
does not infer isolation widths or switch whole mixed-source strata to ppm mode.
Predictor agreement is computational plausibility, not measured binding or
independent sequence confirmation.

## Running and reproducing the benchmark

Run commands from the repository root. Install the project with `uv sync --extra dev`
and prepare the required named external environments. Existing configured worktrees
may use `uv run --no-sync`. Do not install or modify runtimes inside active frozen
campaigns. Submit cluster work with `sbatch`, capped arrays, private scratch, and
resources sized from measured CPU/GPU use; preserve failed-run logs.

The fresh acquisition-input rerun lives in the
[shared campaign](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/README.md).
Its source snapshots, inputs, model weights, vocabularies, native runtimes,
configuration, regeneration commands, and outputs are shared together. Figure 2
and PTM use separate scoring generations with their declared cohorts.

| Stage | Entry points and required contract |
| --- | --- |
| Prepare inputs | [build_five_v083_deleaked.py](build_five_v083_deleaked.py), [build_ptm_holdout_cell.py](build_ptm_holdout_cell.py), and [HLA reference preparation](../immunopeptidomics/shared/PXD006939/README.md). Preserve authoritative row identities, chemistry, cohorts, and test exclusions. |
| Freeze, stage, infer | [shared repair_campaign.py](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/source/experiments/benchmark/repair_campaign.py): `freeze-source`, `stage`, `plan`, `submit`, `status`. Supply declared HLA run lists/references, prepared runtimes, and one session ledger; plan and validate smoke tasks before full runs. |
| Select native outputs | [repair_products.py](repair_products.py): `declare-native`. Declare replacements before execution; preserve predecessors. Missing selected outputs must never fall back to superseded predictions. |
| Score and build products | `repair_products plan` and `run`, using an explicit native selection, HLA reference subsets, and a fresh product root. Supply a PTM cell root only when PTM is selected. Unselected cells do not enter scoring or panels. Scientific native-method limitations may be declared; infrastructure failures and partial outputs block publication. |
| Quantify uncertainty | [bootstrap_metrics.py](bootstrap_metrics.py), [ptm_holdout_bootstrap.py](ptm_holdout_bootstrap.py), and the grouped bootstrap launchers. Retain population, estimand, seed, resampling unit, and model availability with the intervals. |
| Render and publish | `repair_products run` executes dependency-ordered phases. Keep producer commands, configuration, input paths, and companions with every publication; write only to an explicitly approved shared destination. |

The command interfaces are available without submitting work:

```bash
uv run --no-sync python -m experiments.benchmark.repair_products --help
uv run --no-sync python -m experiments.benchmark.validate_cells --help
uv run --no-sync python -m experiments.benchmark.figures catalog --help
```

Benchmark products contain scientific tables and figure bundles. The panel stage
calls `figures catalog` directly; there is no separate HTML report.

For AlphaNovo, this checkout's `submit run` uses the Submitit Slurm executor.
Baseline submissions use `submit` or `repair_campaign` from the shared source.
These commands accept explicit `--job-name`, `--concurrency`, `--cpus`,
`--memory-gb`, `--minutes`, `--partition`, `--gres`, repeated `--dependency` job
IDs, and `--hold`. `submit run --dry-run` prints the parameters and argv.
The frozen source's `.venv/bin/python` and import path are used on compute nodes.
Submitit writes its scripts, serialized calls, and logs under the run's log directory;
there is no separately maintained generated launcher.

Repair submissions remain held until their plan selection and local-to-canonical
task mapping are recorded in the campaign ledger. Singleton jobs use local index
zero and retain their original selected task ID. Native failures remain explicit;
timeout and preemption never trigger an automatic requeue. Retry through a fresh
declared plan, preserving the failed attempt. Device guards in the native runners
remain authoritative; resource admission and representative memory probes are
required before changing hardware placement.

Source snapshots and run records describe what was selected. They are not a
recursive content-hash authentication system. Preserve native settings, ordinary
logs, input inventories, saved alphabets, and scientific checks; do not treat old
inference or per-file figure receipts as current prerequisites. Fresh rendering
does not retroactively establish fresh inference or checkpoint independence.

### Render from a selected product generation

Use the generation's configuration and inputs, not whichever defaults happen to
exist on the machine. The following stages Figure 2 locally and leaves shared
publications unchanged. `PRODUCT_ROOT` must identify an existing, completed
product generation with scoring, digest-profile, binding, and core products:

```bash
: "${PRODUCT_ROOT:?Set the completed product generation directory}"
export BENCHMARK_CONFIG_ROOT="$PRODUCT_ROOT/config"
export BENCHMARK_SUITE_ROOT="$PRODUCT_ROOT/benchmark"
export HLA_CAMPAIGN_CONFIG="$PRODUCT_ROOT/config/hla_config.json"
export HLA_GT_ALLELE_BINDERS="$PRODUCT_ROOT/binding/hla1/binders.parquet"
export HLA_NMII_CORES="$PRODUCT_ROOT/binding/hla2/cores.parquet"
export MPLBACKEND=Agg
export ALPHANOVO_FIGURE2_OUTPUT_DIR=outputs/figure2

uv run --no-sync python -m experiments.benchmark.compositing.render_fig2 --refresh-data
```

Both cached and refreshed normal renders run the scientific evidence audit.
Layout-only iteration may omit `--refresh-data`; changed upstream data or scoring
requires it. Refresh HLA normalization separately with
`uv run --no-sync python -m experiments.immunopeptidomics.shared.warm_prediction_cache --refresh`
when those inputs or adapters change. The output override controls both renderer
and repair-publication destinations, backups, and records; relative paths resolve
from the repository root in repair workers.

PTM plots additionally require the built stratum manifest, current master table,
and backbone-bootstrap parquet with its metadata sidecar. With the same selected
benchmark environment and `PTM_CELL_ROOT` pointing to the original built PTM cell:

```bash
: "${PTM_CELL_ROOT:?Set the built PTM cell directory}"
uv run --no-sync python -m experiments.benchmark.ptm_holdout_panels \
  --cell-root "$PTM_CELL_ROOT" --min-psms 200 --out-dir outputs/ptm/main
uv run --no-sync python -m experiments.benchmark.ptm_holdout_panels \
  --cell-root "$PTM_CELL_ROOT" --min-psms 3 --out-dir outputs/ptm/all-strata
```

| Figure family | Producer module under `experiments.benchmark` |
| --- | --- |
| Figure 2 species, HLA recovery/lengths, paired motifs | `compositing.render_fig2` |
| PTM single panels | `ptm_holdout_panels` |
| PTM row and composite layouts | `ptm_holdout_rows`, `ptm_holdout_composite`; select `head_to_head` or `capability` explicitly |
| Training-support relationships | `ptm_support_performance`; the census comes from `census_ptm_training_support` and requires the separate training corpus |
| Catalog and pooled-sensitivity outputs | `publication_figures`, `gallery_figures`; pooled RNoVA preparation is in the shared runtime’s `rnova_sensitivity_publish` |

Use installed Arimo and the shared plotting style. Outputs retain editable vector
text, 5–7 pt lettering, 0.25–1 pt strokes, at most 183 × 170 mm, and 300-dpi PNGs.
Panels retain sample-size and rate-denominator labels. Oversized race plots
paginate without dropping strata; publish the full page set and companions.

`repair_products reproduce --bundle PATH/producer_map.json --out-dir outputs/reproduction`
reruns catalog/motif producers from a published bundle. It requires the recorded
source, selected configs, inputs, and licensed runtimes at their recorded paths;
it does not rerun inference. Figure 2 has its own command and environment in the
producer map. An image-only download is not sufficient.

## Published outputs and checks

The current isolation-window Figure 2 bundle is under
`/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/product_generations/figure2_window_20261018T073853Z/publication_author_pipeline_memoized/`:
[PDF](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/product_generations/figure2_window_20261018T073853Z/publication_author_pipeline_memoized/fig2.pdf),
[PNG](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/product_generations/figure2_window_20261018T073853Z/publication_author_pipeline_memoized/fig2.png),
and [producers and regeneration command](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/product_generations/figure2_window_20261018T073853Z/publication_author_pipeline_memoized/README.md).
It includes the returned species/HLA baseline results for nine applicable current
variants. PTM-only checkpoints are omitted from this figure. RNoVA is explicitly
unavailable under the unchanged author protocol; selected historical predictions
used scientific pipeline modifications and are excluded. The earlier
`figure2_acquisition_20261016T193500Z/publication/` ppm bundle is historical.
The September release under `figure_data/benchmark/validation_holdout/repair_20260916T221101Z_full/`
and the top-level `figure_data/benchmark/fig2.pdf` are historical copies.

The completed PTM window/ppm bundle is under
`/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/product_generations/ptm_window_ppm_20261018T094513Z/publication/`:
[all figures](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/product_generations/ptm_window_ppm_20261018T094513Z/publication/index.md),
[primary recall/precision comparison](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/product_generations/ptm_window_ppm_20261018T094513Z/publication/main/rows/head_to_head/ptm_holdout_v083_rows_head_to_head.pdf),
and [inputs, qualifications and regeneration command](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/product_generations/ptm_window_ppm_20261018T094513Z/publication/README.md).
Metrics cover 13 methods across all 75 PTM strata; figures show the 11 current
variants, with 58 strata in the primary display and all 75 in the complete display.
All 140,343 reference spectrum entries remain (one spectrum appearance within
one stratum), including 708 unavailable because their acquisition charge is unknown.
RNoVA is explicitly unavailable under the approved unchanged author protocol;
historical results using formula-table
extensions are excluded.

The default suite root for shared dependencies and older campaigns is
`/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/`.
Its older campaign outputs live under `repair_campaigns/`; the current
acquisition-input campaign and publications use `suite_20261015_acquisition/`
as linked above. Each product generation keeps its own configuration, metrics,
caches, and producer records. The separate
`figure_data/benchmark/ptm_holdout/` release is historical: its presence is not proof
that a later repair or pooled comparison has been published. Read the selected
generation's availability and producer records rather than inferring status from
a filename. Older execution narratives remain available in Git history.

For source changes, run `make test` and the relevant native/CLI smoke checks;
GPU-dependent tests use `make test-cluster`. For a publication refresh, exercise the
actual producers, inspect the emitted artwork, verify populations and companions,
and update both shared PDF and PNG only after approval. Keep generated artifacts
and local planning notes out of commits.
