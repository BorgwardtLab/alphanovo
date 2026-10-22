# De novo peptide sequencing benchmark

This benchmark compares AlphaNovo with native de novo sequencing baselines on a
common spectrum population using shared, PTM-aware mass matching. It includes the
species and PXD006939 HLA comparison and the PTM benchmark. The PTM benchmark
compares fixed-vocabulary sequencing with RNoVA's modification discovery and
sequencing workflow.

This repository contains shared input preparation, saved-output adapters,
scoring, uncertainty estimation, figure producers and AlphaNovo inference.
Baseline input policies, native-output conversion, environments, launchers and
their runtime tests are maintained in the private [baseline source repository](https://github.com/BorgwardtLab/alphanovo_baselines).
Its [GitHub CI](https://github.com/BorgwardtLab/alphanovo_baselines/actions/workflows/tests.yml)
checks the integration tests, current RNoVA CPU fixtures and every upstream pin and patch.
Installed campaign snapshots remain on shared storage as described below.
Reproduction also requires the inputs, checkpoints, licensed predictors and
generated intermediate products on shared storage.

## Model inputs and reference separation

The comparisons use the same acquisition m/z and charge for every model.
AlphaNovo uses isolation-window constrained decoding with complete window metadata
from the original acquisition. Decoding in ppm mode is a separate condition.
Prepare native HDFs with all three instrument window fields and their acquisition
records; retain the labelled references separately. Window metadata requires
separate preparation for the observed-input registry roots. Missing window
metadata stops inference.
Labelled Arrow/HDF tables require `precursor_mz_observed` and `charge_observed`;
precursor m/z must be finite and positive, and charge must be an explicit
nonnegative integer. Charge zero marks a spectrum with unknown acquisition charge.
These fields require acquisition measurements. The builders write acquisition
charge into the HDF model's `charge` column and use the same values for MGF
`PEPMASS` and `CHARGE`.

MetaPTCM's annotation path can combine raw m/z with PSM-derived charge. Backfill
from the original raw/mzML selected-ion metadata, joining project, raw filename,
and original source scan. The benchmark `spec_idx` is a separate index. Retain
every reference-labelled spectrum and record how missing acquisition metadata is
handled.

Reference MGFs retain `SEQ` for scoring. The competitor runner stages a separate
MGF containing only spectrum identities, acquisition headers, and peaks before
native inference; reference sequences, protein hits, and search scores are absent.
AlphaNovo receives a separate acquisition-only HDF with empty reference fields,
so reference tokenization and length/coverage filters cannot change inference
opportunities. Native reference metrics are disabled; scoring uses the original
labelled HDF. Reference parsing failures stop scoring and conversion.

Reference `SEQ` annotations retain complete named modifications, including their
residue or terminal sites. This preserves distinct isobaric labels and Q/E
pyro-Glu residues when the common reader aligns the MGF to its labelled HDF.
Regenerate earlier numeric-only reference MGFs from their authoritative HDFs.
Digest and spectral-quality profiling accept the same named annotations, folding
terminal shifts into the end residues. Digest profiling fails on an invalid
reference rather than reducing the sampled peptide population. Regenerate
digest/quality and sequence-coverage metadata at schema 2; older generations can
have omitted named modified peptides.

The `*_observed` registry paths identify inputs that require preparation.
Replacing earlier theoretical-mass/search-charge inputs requires new inference,
scoring, caches, bootstraps, cores, motifs, and figures. Retain acquisition source
records with each campaign.

### Rebuild acquisition inputs

Run from the repository root. Extract each original acquisition in a prepared
AlphaRaw Pixi environment; submit extraction through Submitit with the site's CPU
partition and a capped array for independent files. Write the new outputs to a
separate destination on shared storage.

```bash
pixi run --frozen --no-install --manifest-path "$ALPHARAW_MANIFEST" \
  python -m experiments.benchmark.acquisition_native extract \
  "$RAW_FILE" "$ACQUISITION_METADATA"

uv run --no-sync python -m experiments.benchmark.acquisition_backfill \
  "$ARROW_SOURCE" "$ACQUISITION_MANIFEST" "$OBSERVED_ARROW" \
  --scan-column "$SOURCE_SCAN_COLUMN" --scan-offset "$SOURCE_SCAN_OFFSET"
```

The extraction output contains acquisition `spec_idx`, `rt`,
`precursor_mz_observed`, `charge_observed`, and isolation-window fields, without
peptide assignments. Both formats are read without decoding fragment peaks.
Thermo extraction uses DDA trailer metadata to recover charge and monoisotopic
m/z, retaining the instrument reader's isolation-center fallback when mono m/z
is absent. Missing mzML isolation fields remain null. The CSV manifest maps exact
source identities to those Parquet files:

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
float precision. The new observed m/z comes from acquisition DDA/selected-ion
metadata. Original reference fields, spectrum order, and search charge remain
intact for source matching. The builders then assign acquisition charge to the
model-facing HDF and MGF fields. Charge zero retains a spectrum with unknown
acquisition charge. Every model receives the same charge-known subset; scoring
restores unknown-charge spectra as blank predictions with NaN confidence in the
full denominator, including repeated appearances across PTM strata. They count as
recall misses and add no emitted predictions to the precision denominator.
Negative, missing or nonintegral charge metadata fails validation. Entirely
unknown-charge HDF inputs stop before inference; the
generic MGF wrapper can still invoke a model on an empty staged input. Current
affected PTM strata all contain charge-known spectra.

Use `acquisition_native extract SOURCE OUTPUT.parquet --selection SELECTION.parquet`
to read selected scans. The selection contains unique zero-based acquisition
`spec_idx` values; requesting an MS1 spectrum fails. Without `--selection`, every
acquisition position is retained, including MS1 spectra. The Thermo and mzML
modules contain only the format readers, with one shared CLI and output writer.
`acquisition_hdf SOURCE METADATA DESTINATION --scan-offset N
--source-mz-kind KIND` preserves an existing unlabelled peak HDF while replacing
its precursor fields from independently extracted acquisition metadata. It
validates the metadata before copying and updating the destination directly.
A write failure logs an error, removes the incomplete destination, and permits
retrying the same command.

Submit isolation-window backfills from the prepared Pixi project with:

```bash
uv run python -m experiments.benchmark.backfill_isolation_windows \
  "$RAWISO" "$LOG_DIR" --override "compute.submitit.partition=$CPU_PARTITION" --dry-run
```

Remove `--dry-run` to submit. CPU, memory, time and concurrency defaults live in
`config/compute/isolation_backfill.yaml`; select the CPU partition explicitly.
Repeat `--override` to change resources or select species, for example
`--override 'species=[Monodelphis_domestica,N_crassa]'`. Each task runs the
prepared project's existing backfill script with its original inputs and outputs.

Submit labelled MGF conversion to AlphaNovo reference HDFs with:

```bash
uv run python -m experiments.benchmark.preprocess_cell_hdf \
  "$MGF_DIR" "$HDF_DIR" "$LOG_DIR" \
  --override "compute.submitit.partition=$CPU_PARTITION" --dry-run
```

Resources come from `config/compute/benchmark_preprocess.yaml`. Remove
`--dry-run` to submit. A failed conversion stops the job and removes its new
incomplete HDF; submitting again skips the HDFs already written successfully.

Rebuild the species cohort from its authoritative Arrow split with:

```bash
uv run python -m experiments.benchmark.build_species_benchmark \
  "$SOURCE_ARROW_ROOT" "$HISTORICAL_MGF_DIR" "$OUTPUT_ROOT" \
  --cohort-config experiments/benchmark/config/cohorts/five_v083.yaml
```

The cohort profile declares species, expected spectrum counts and processing
bounds. The builder preserves historical MGF order for matched spectra, appends
every Arrow-only spectrum, and writes aligned MGF, Arrow and HDF inputs. Its
manifests map historical spectra to the output cohort; separate Arrow-only MGFs
support missing-spectrum inference. All output spectra and reference annotations
come from Arrow, with acquisition-observed precursor m/z and charge. This step
does not exclude training peptides; the source Arrow split defines the cohort.
Historical predictions cannot be reused when the model inputs have changed.

Rebuild the PTM cohort with `build_ptm_holdout_cell build`, preserving the declared
sampling settings and full stratum inventory. An existing cohort can be refreshed into a new destination
in its original spectrum order. Retain its original source scans and reference
chemistry. MGF retention times convert the Arrow/HDF minute values to seconds. Use
the registry's fresh `*_observed` roots or a separate campaign registry. Rebuild
HLA HDFs from the corresponding acquisition-backed references before exporting
MGFs. The input staging commands are invoked by the
native benchmark launchers; scoring continues to read the labelled references.

The reviewed species/HLA and PTM products are indexed in
[the acquisition campaign](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/README.md).
Its `results/{species,ptm,hla}/figure_data/` views bind validated reference exports,
scoring and uncertainty products. Selected artwork lives under `figures/`;
source bindings, original failed and successful receipts, and rebuild commands
remain under `review/` and `runs/`.

The species/HLA comparison includes the admitted RNoVA condition and omits
checkpoints inapplicable to this comparison. Historical RNoVA predictions using
scientific pipeline modifications remain excluded. Both comparisons reuse native
predictions with named reference chemistry and source-backbone uncertainty
identities. The PTM comparison
uses window mode except for the eleven selected Heymann acquisition
sources, which use 50 ppm mode while their missing isolation widths remain unresolved.
Routing follows the exact source allowlist, including within mixed-source strata.

## Comparisons and cohorts

[Datasets](config/datasets.yaml) define input cells; [models](config/models.yaml)
define checkpoint metadata, output adapters, applicability and AlphaNovo inference settings.
Campaign-specific registries take precedence through `BENCHMARK_CONFIG_ROOT`.

| Comparison | Population and interpretation |
| --- | --- |
| Species panels | The `five_deleaked` cell originates from the official MetaPTCM v0.8.3 Arrow validation split. Test products contain **Chromera velia, Oryzias latipes, Neurospora crassa, and Phaeodactylum tricornutum**. **Monodelphis is validation-only**, excluded from test metrics, aggregates, bootstrap populations, and figures. |
| HLA panels | PXD006939 HLA-I and HLA-II, using declared run lists and the existing reference holdout. HLA-I length panels use reference lengths 8–11 aa. Run lists must not be inferred from successful predictions. |
| PTM benchmark | `ptm_holdout`: 75 materialized modification strata, each with at least 3 PSMs and at most 5,000. The primary display uses the 58 strata with at least 200 PSMs; all 75 remain eligible for inference and appear in the complete inventory. |
| Additional registered comparisons | `five_leaked` and the re-released `nine_species` benchmark ([Wen & Noble, 2024](https://doi.org/10.1038/s41597-024-04068-4)), each with its own population. |
| Nine Species v2 leakage comparison | `nine_species` is the complete balanced release and leaked control. `nine_species_deleaked` is its strict, model-aware sequence-isolated subset, with predictions derived from the same native runs. |

Both Nine Species v2 variants use the four-species Figure 2 protocol: the same
AlphaNovo joint bidirectional checkpoint/source/alphabet, constrained beam 10,
top 1, batch 32, and acquisition isolation-window decoding. The model field is
AlphaNovo, AdaNovo, Casanovo, ContraNovo, InstaNovo+, ModaNovo, PiHelixNovo2,
PiPrimeNovo and RefineNovo. Campaign registries bind the executed four-species
checkpoints, auxiliary weights and scientific settings. Campaign registry
generation, scheduling, transfers and hardware tuning live in the benchmarking
archive on the pool, outside this repository.

Fresh acquisition-backed inputs are required at the configured
`nine_species_observed` paths. The historical balanced MGF release has 779,879
spectra; its legacy converted HDFs contain 769,849 spectra according to the
[existing allowlist audit](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/audit/allowlist/nine_species.json).
Those HDFs also lack independently verified precursor/charge and window fields.
Recover the original acquisition/scan mapping from the per-run source files,
join extracted RAW/mzML metadata, and rebuild the complete reference population.
Neither MGF conversion nor a decoding override can supply missing windows.
Given a complete acquisition-only native HDF and its aligned labelled source
MGF, prepare fresh scoring references for each species:

```bash
uv run python -m experiments.benchmark.prepare_nine_species_references \
  Mus-musculus "$NINE_SPECIES_NATIVE_HDF" "$NINE_SPECIES_SOURCE_REFERENCE_MGF" \
  outputs/nine_species_references
```

The command writes `hdf/`, `mgf/`, `labels/` and `summaries/` beneath the output root.
It preserves strict-accepted source annotations. Rejected numeric annotations
are represented as explicit literal mass shifts only when their backbone and
annotated masses survive a strict-parser round trip. Original labels remain in
the per-spectrum label table. Only reference chemistry and residue counts change in the
HDF; every acquisition field, fragment peak and attribute is verified unchanged.
All non-`SEQ` MGF content is retained. These references require the complete
source population, including spectra omitted by the historical conversion.

Point the campaign registries at these fresh reference directories, then check
the prepared references before inference or subset preparation:

```bash
uv run python -m experiments.benchmark.precursor_inputs validate-reference \
  "$NINE_SPECIES_OBSERVED_HDF" --precursor-match-mode window
```

The de-leaked subset excludes the union of canonical AlphaNovo capped20,
MassIVE-KB, and every configured training/validation corpus associated with these
models, including the nine-species-v1 corpus for AdaNovo/ContraNovo. Exclusion
uses unmodified peptide sequences with I/L treated as equivalent. Isolation is
established for those enumerable corpora; unavailable checkpoint lineage remains
an evidence gap. Build the configured caches with `build_training_exclusions build`
in a scheduled job, then build the registered subset:

```bash
uv run python -m experiments.benchmark.deleak build-registered nine_species_deleaked
```

The `build-registered` command takes paths and model applicability from the
registries. It refuses incomplete training-source
manifests or parser-rejected references that would shrink the source population
beyond the training exclusions. Alternate campaign registries
use `BENCHMARK_CONFIG_ROOT` or worker arguments `--datasets` and `--models`.
It writes aligned MGF/HDF references and the source-spectrum mapping at
`$SUITE/manifests/nine_species_deleaked/manifest.csv`. Source references stay intact.
HDF subsetting preserves acquisition windows, observed precursor/charge, reference
chemistry and fragment peaks. Unknown-charge spectra remain in both reference
denominators; only native inference excludes them and scoring restores blank
predictions. Derived native prediction IDs follow this availability map for every
model.

Run native inference only on `nine_species`, then use `benchmark/derive_subsets`
with one applicable model name per line. Rescore the derived predictions and
rebuild their PSM exports and registered bootstrap products; source metrics and
intervals do not describe the filtered spectrum population. Render precision–recall,
precision–coverage, peptide mass recall and peptide mass precision with:

```bash
uv run python -m experiments.benchmark.nine_species_composite --runtag "$RUNTAG"
```

The generic CLI reads the selected `BENCHMARK_CONFIG_ROOT` and
`BENCHMARK_SUITE_ROOT`. It requires paired backbone-bootstrap bundles under
`bootstrap/results/backbone/<benchmark>/<species>/bootstrap`, with 5,000
replicates, seed 42, spectrum-weighted direct points and 95% percentile intervals.
Curve bands use the separate species-stratified spectrum bootstrap with 5,000
replicates, seed 42 and up to 400 tied confidence thresholds. Missing predictions
remain misses in the full reference spectrum denominator; precision uses its
declared prediction denominator.

Each condition receives one complete, unlettered composite with all nine species:
recall and precision bars on the left, precision–coverage and precision–recall
curves on the right, and one integrated model legend. The PNGs are
`nine_species_composite_leaked.png` and `nine_species_composite_deleaked.png`,
with editable PDF/SVG companions.
The renderer reconciles every model/species/metric spectrum count and bootstrap
interval against the prepared evidence. Campaign producers can call
`render_composites(catalog, evidence, counts, models, output_dir)` with validated
peptide-only `BootstrapEvidence`; amino-acid statistics are not required.
The canonical [preparation and render workflow](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261019_nine_v2_20261019T095044Z/publication/nine_species_composite/README.md)
records the acquisition-backed inputs, scored PSMs, uncertainty and final figures.

For an incomplete HLA model cohort, declare the model and its failure reason in
`unavailable_models` in the campaign configuration. Every registered model must
have either a prediction directory or an explicit unavailability reason. Missing
native runs are marked unavailable within the common reference cohort.

A PTM spectrum can belong to several strata. Reference annotations define those
groups and the scoring targets. Discovery candidates and revisions must be chosen
independently of these labels. The PTM-grouped inputs are enriched for the known
reference modifications, which limits conclusions about unselected open discovery.

Other HLA studies, augmented-FASTA searches, extra predictor comparisons, and
standalone motif atlases are archived under
`/fs/pool/pool-mann-borgwardt/alphanovo/source-archives/hla-extras-20260923T184902Z/`
and `hla-extra-workflows-20260923T184902Z.zip`. The shared FASTA-extension CLI is
also outside this benchmark's scope; its behavior follows `main`.

## Models and native inference

The registry includes AlphaNovo, Casanovo, InstaNovo, InstaNovo+, PiPrimeNovo,
AdaNovo, PiHelixNovo, PiHelixNovo2, RefineNovo, ContraNovo, ModaNovo, and RNoVA.
InstaNovo-P and PrimeNovo-PTM are PTM-specific baselines. Applicability, decoder
capability, and task completion determine each model's inclusion in a panel.

### Baseline execution source

Use each model's native adapter and declared settings. The private
[BorgwardtLab/alphanovo_baselines](https://github.com/BorgwardtLab/alphanovo_baselines)
repository stores each upstream commit as a submodule, its local patches, and one
shared integration tree with environments and tests. Weights, data and installed
runtimes remain external artifacts. RNoVA stores the pristine author source and
helpers used by the current reported workflow. Superseded local RNoVA patch
variants are omitted.

The [RN acquisition campaign](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/rnova)
stores native decoding, recovery, scoring and result integration. The
[InstaNovo-P campaign](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/instanovo_p)
stores its inference and comparison workflow. Predictions, checkpoints,
installed environments and execution receipts remain on the pool.

The private integration tree owns label-free MGF staging, observed-precursor
exports, HelixNovo/RefineNovo text conversion, and ContraNovo ordering repair.
Its model READMEs give the native preparation commands. Convert native text
outputs there before supplying their canonical CSVs to this repository's
subsetting and scoring commands. No private baseline package is required to
load and evaluate those saved CSVs.

AlphaNovo's `alphanovo.utils.converters.speclib_to_mgf` remains a labelled
spectral-library converter: it writes `precursor_mz` and `charge` and preserves
modification identities. The private
[`experiments.benchmark.speclib_to_mgf`](https://github.com/BorgwardtLab/alphanovo_baselines/blob/main/integration/experiments/benchmark/speclib_to_mgf.py)
requires `precursor_mz_observed` and `charge_observed`, removes reference labels,
and records excluded unknown-charge spectra for restoration during scoring.

The deployed campaign snapshot remains available in the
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
environments are stored separately.
Reproduce completed campaigns from their recorded frozen sources and runtimes,
without this checkout's `PYTHONPATH`. For new runs, use the maintained private
checkout and each model's README. Shared CPU preparation commands run from its
root with `PYTHONPATH=.:integration`; the HLA preparation commands are documented
in its `campaigns/acquisition/hla/README.md`. Public saved-output evaluation and
figures do not import private execution code.

[`models.yaml`](config/models.yaml) retains scoring routes, result paths,
checkpoint metadata and AlphaNovo decoding settings. Baseline execution commands
and environments belong to the private registry. AlphaNovo's own
[runner](model_runners/alphanovo/run.sh) and `submit` CLI remain here;
`submit` selects AlphaNovo only.

Execution requirements:

- Run AlphaNovo's registered joint-decoder checkpoint in its configured source
  checkout. Persist the ordered alphabet, export best-beam predictions without
  native reference metrics, and score them with the shared scorer.
- Use Casanovo 5.2.1 or later within the pinned range and the declared beam-10
  configuration. Version 5.2.0 mishandled N-terminal modification placement.
- Preserve native knapsack decoding for InstaNovo and InstaNovo+; refinement
  also requires the base transformer checkpoint. Prepare caches before
  frozen runs; changed inputs or cache producers require a fresh cache.
- Retain beam 40 and precursor-mass control at 0.1 Da for PiPrimeNovo and RefineNovo.
  Use private working directories for native fixed-name outputs. RefineNovo loads
  a separately prepared imputer library; prepare it before inference as described
  in [the CTC setup](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/source/experiments/benchmark/envs/ctc/README.md).
- PiHelixNovo and PiHelixNovo2 have separate sources and checkpoints. The pinned
  `helixnovo` Torch/CUDA stack requires compatible hardware such as L40S; H100 is
  excluded for this stack. See
  [V1](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/source/experiments/benchmark/envs/helixnovo/README.md) and [V2](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/source/experiments/benchmark/envs/helixnovo2/README.md).
- Retain ModaNovo's pinned v1.0.0 release and packaged greedy decoding.
  The runner enables Numba bounds checks so invalid peak arrays fail through the
  native parser. Preserve signed precursor-penalized confidence scores.

### Checkpoint capability evidence

Audit the saved vocabulary when replacing a checkpoint. AlphaNovo's registered
alphabet represents the materialized PTM strata, so its endpoint is sequencing
with supported modifications. Other fixed-vocabulary models have narrower,
checkpoint-specific support. InstaNovo-P supplies phospho S/T/Y tokens;
PrimeNovo-PTM's `B` token represents a 79.9663-Da mass shift without specifying a
phosphorylated residue. RNoVA must discover a modification before sequencing it.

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
insufficient native discovery evidence stop the workflow. Specify the vocabulary
before inspecting test recall.

The [native directory workflow](https://github.com/zqq66/RNovA/blob/master/RNovA.sh)
shares one discovered candidate list across its input MGFs. Prepare a deduplicated,
sequence-blind mixed discovery input before scoring by reference PTM. Define the
run/study population and discovery protocol independently of reference PTM labels.
The shared runtime's `rnova_discovery_pool` and `rnova_pool_scatter` commands retain
exact spectrum mapping and restore per-stratum scoring order. Historical independent
per-stratum discovery is a separate sensitivity condition. The refreshed Arrow/HDF
contains the canonical `acquisition_metadata` path and original
`acquisition_spec_idx` after the declared source offset. Together they identify
the physical spectrum for deduplication, including file aliases across studies.
All aliases must agree on acquisition m/z, charge, retention time and peaks;
conflicting inputs fail.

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

Submit native inference through the shared runtime's Submitit launcher. Both the selected output directory and
its sibling `.pooled` workspace must be new. The command stages label-free input,
runs native discovery and sequencing, checks the UniMod/top-ten settings, and
restores each stratum's scoring order. Per-stratum PTM dispatch is rejected.

Keep the native internal target/decoy path-quality filter. Evaluate all raw
stage-five predictions with the shared accuracy endpoint; final peptide-FDR
selection is a separate native diagnostic. Missing discovery or partial inference
is marked unavailable. A completed base-vocabulary run may have zero recall.

The authors also describe SeqFiller with supplied PTM amino acids and optional
routine-search spectrum calibration in the
[preprint](https://assets-eu.researchsquare.com/files/rs-6950964/v1_covered_71fcfe6c-c662-499a-90c0-12573ecb24cb.pdf).
A known-chemistry candidate condition must use an independently specified
experiment-level vocabulary and be labelled conditional sequencing. Search-based
calibration requires a recorded producer, inputs, and settings, with acquisition
precursor masses and charges retained for each spectrum. This benchmark has no
search-assisted calibration condition.

Historical per-stratum and pooled results are excluded from this comparison. The
[fresh acquisition campaign status](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/README.md)
and its [job ledger](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/plans/session_jobs.json)
record current runs and pending checks. See [runtime instructions](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/source/experiments/benchmark/envs/rnova/README.md).

## Scoring and uncertainty

The [evaluation guide](../../docs/benchmark_methodology.md)
details native-token interpretation, spectrum alignment, metric boundaries, and
the focused regression-test commands.

The evaluation unit is a spectrum with a labelled reference. AlphaNovo uses saved
best-beam IDs and the saved alphabet, aligned by `spec_idx`, and scores against
the labelled HDF. Any nonempty saved `truth` is checked as a diagnostic. Competitor
adapters preserve native output semantics and original spectrum identities.
Alignment checks compare chemistry, localization,
charge, and precursor identities as well as spectrum counts.

[The prediction parser](../../external_model_evals/peptide.py) preserves numeric,
named, and UniMod annotations independently of the model's training vocabulary.
The evaluation alphabet includes reference-only and prediction-only masses.
Stacked modifications are summed at their declared site, and terminal deltas
attach to the adjacent residue. Unresolved reference chemistry raises an error.
Unresolved emitted predictions count as incorrect emissions; missing predictions
count as recall misses. Both remain in the evaluated cohort.

[The shared metric](../../alphanovo/utils/metrics.py) uses NOVOR cumulative-mass
alignment: less than 0.5 Da cumulative deviation and less than 0.1 Da per aligned
residue. A peptide match requires equal, nonzero lengths and every residue to
match. The resulting mass-consistent sequence matches cannot uniquely identify
PTM chemistry, isomers, or localization.

| Metric or analysis | Definition |
| --- | --- |
| Peptide recall | Matching PSMs / all reference-labelled spectra. |
| Peptide precision | Matching PSMs / emitted predictions in the evaluated cohort. |
| Amino-acid recall and precision | Matched residues / reference and predicted residues, respectively, using the same mass representation. |
| HLA reference recovery | Unique reference backbones recovered by a matching prediction on a corresponding labelled spectrum. The unit is a backbone; multiple matching PSMs for that backbone count once. |
| HLA motifs | Paired search/prediction populations, using NetMHCpan-4.2 binder membership for class I and NetMHCIIpan-4.3 cores for class II. The composite's `N` counts contributing paired spectra. |

Raw accuracy includes all emitted predictions. Precision–recall curves use native
model rankings. AUC is undefined when no predictions have ranked confidence.

Primary estimates are **spectrum weighted**. Default uncertainty uses 5,000 paired
bootstrap replicates with seed 42, resampling I/L-normalized peptide-backbone
clusters. Identities come from original aligned reference sequences before mass or
SMILES token aliases: deamidated N/Q stay N/Q, distinct from D/E; I/L collapse to L.
Shared backbones receive the same weights across overlapping strata.
Report spectra and distinct backbones together. Fewer than 32 backbones triggers
a low-effective-sample warning while retaining the stratum for inference.
Spectrum resampling and equal-backbone weighting are separately named sensitivities.

Macro comparisons require the same explicitly declared stratum cohort across
models and joint backbone draws. Undefined or insufficiently supported
intervals remain NaN with a reason; completed zero performance remains zero.
Percentile bounds retain their calculated values even when they exclude the point
estimate. PR bands give pointwise uncertainty. Training-support correlations are
descriptive because strata share spectra and backbones.

### Reference repairs and refreshes

[repair_ptm_references.py](repair_ptm_references.py) makes explicit annotation-only
repairs to derived references. Stratum assignment may use modified-residue mass
equivalence and requires a compatible backbone. Internal-M shifts mislabelled as
terminal Met→Hse retain their site and use `MassShift:-29.992806@M` to record the
mass change. Spectra, precursors, input MGFs, saved predictions, and spectrum order
stay intact.

Select repair evidence explicitly through `DatasetCell.reference_repair` or
`--reference-repair`. Spectra outside the selected repair retain strict chemistry
checks. Original or explicitly repaired HDF annotations define scoring truth.
Changes to inputs, parsing, scoring, or producer semantics require rescoring and
rebuilding of bootstrap and plot caches. Same-path changes are not automatically
detected.

After changing reference chemistry, source backbones or scoring semantics,
re-export PSMs and rebuild the affected bootstrap caches and figures. Source
backbones come from the original unmodified annotations, before mass-equivalent
token canonicalization. Metrics and PSM tables do not require authenticity
sidecars. Existing caches are reused until an explicit rebuild or refresh.

## What the results support

The registered joint AlphaNovo checkpoint lacks a complete checkpoint-linked
training, initialization, augmentation, and selection history. Its metadata records
validation-based checkpoint selection. Test-set independence remains unverified,
including for PXD006939, because the available peptide-exclusion rules and
training-corpus census cannot be linked completely to those weights.

Native decoding settings differ by model. AlphaNovo uses the acquisition-backed
window constraints and source-specific ppm exception described above. Binding
predictors provide computational estimates; measured binding and independent
sequence confirmation require experimental evidence.

## Running and reproducing the benchmark

Run commands from the repository root. Install the project with `uv sync --extra dev`
and prepare the required named external environments. Existing configured worktrees
may use `uv run --no-sync`. Do not install or modify runtimes inside active frozen
campaigns. Submit cluster work with Submitit, capped arrays, private scratch, and
resources sized from measured CPU/GPU use; preserve failed-run logs.

### Named cluster workflows

The former batch-shell entry points use the [shared Submitit runner](../../config/jobs/README.md)
and hardware presets under `config/hydra/launcher/`. Preview commands and resources
with `--dry-run`, then remove that option to submit:

```bash
uv run python -m alphanovo.cli.submit benchmark/extract_massivekb --dry-run
uv run python -m alphanovo.cli.submit benchmark/rescore --dry-run -- "$RESCORE_MANIFEST"
uv run python -m alphanovo.cli.submit benchmark/build_ptm --dry-run -- \
  "$OBSERVED_ARROW" "$NEW_BENCHMARK" --cap 5000
```

Every workflow name below has the `benchmark/` prefix. Arrays cover the complete
supplied inventory and use explicit zero-based task mapping, including `rescore`'s
formerly one-based TSV lookup.

| Workflow | Inputs after `--` |
| --- | --- |
| `bootstrap_cache` | Headerless model, benchmark, species TSV |
| `bootstrap_cache_group` | Group CSV manifest |
| `bootstrap_group` | Group CSV and model-cache CSV manifests |
| `export_psm`, `rescore` | Headerless model and benchmark pairs |
| `per_species` | Headerless `benchmark\|HDF` manifest |
| `derive_subsets` | One model name per line; derives all registered subsets |
| `audit_scoring` | Frozen source, baseline audit results, new output root |
| `audit_tokenization` | Before source, after source, new output root |
| `rescore_benchmarks`, `allowlist`, `stage_raw` | Optional producer arguments; inventories are recipe options |
| `run_alphanovo` | Exact `model:benchmark[:species]` dispatcher identifier |
| `smoke_alphanovo`, `extract_massivekb`, `aggregate` | Optional producer arguments |
| `score` | Model and benchmark; optional `--force` and `--export` |
| `build_ptm` | Source Arrow and new output root; optional builder arguments |
| `census_ptm` | Training directory, manifest, metadata and output paths |
| `ptm_finalize`, `ptm_render` | Optional `--runtag` and `--workers` |
| `render`, `scratch_probe` | Optional rendering arguments, or none for scratch |
| `ablate_precursor` | Set `options.mode` and `options.species` using `--override` |

Change shared paths and task selection through `--override options.KEY=VALUE`.
CPU/memory/time and concurrency overrides use `resources.KEY=VALUE`. Multi-step
jobs stop after a failed stage: PTM build verifies before completion, and figure
bundling runs only after all panel producers succeed. PTM finalization accepts
`--dependency ID --dependency-type afterany` to report incomplete inference.

Training-exclusion corpora and their split/member selection live in
`config/training_exclusions.yaml`, linked from the benchmark dataset registry.
Build them with `python -m experiments.benchmark.build_training_exclusions`;
strict sequence isolation uses `deleak build-strict-sequence-isolation`.

The acquisition-input rerun is recorded in the
[shared campaign](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/README.md).
Its source snapshots, inputs, model weights, vocabularies, native runtimes,
configuration, regeneration commands, and outputs are shared together. The
species/HLA and PTM comparisons use separate scoring generations with their
declared cohorts.

| Stage | Entry points and required inputs |
| --- | --- |
| Prepare inputs | [build_species_benchmark.py](build_species_benchmark.py), [cohort profiles](config/cohorts/), [build_ptm_holdout_cell.py](build_ptm_holdout_cell.py), and [HLA reference preparation](../immunopeptidomics/shared/PXD006939/README.md). Preserve original spectrum identities, chemistry, cohorts, and test exclusions. |
| Native inference | The private [baseline workflow](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/rnova) runs discovery and decoding from its configured source, input and output paths. |
| Select saved predictions | Set each model's `prediction_dirs` in the model registry, and each RNoVA population's `raw` path in the baseline configuration. |
| Score | [score_cell.py](score_cell.py), [score_alphanovo_subset.py](score_alphanovo_subset.py), and [HLA evaluation](../immunopeptidomics/shared/eval_model.py) read configured predictions and references. Missing spectra remain misses; malformed or incomplete data fail. |
| Quantify uncertainty | [bootstrap_metrics.py](bootstrap_metrics.py) and [ptm_holdout_bootstrap.py](ptm_holdout_bootstrap.py) retain the configured population, estimand, seed, resampling unit and paired model set. |
| Rebuild figures | [repair_products.py](repair_products.py) executes the ordered module commands in [config/rebuild.yaml](config/rebuild.yaml), using its input, configuration and output paths. |

The command interfaces are available without submitting work:

```bash
uv run --no-sync python -m experiments.benchmark.repair_products --help
uv run --no-sync python -m experiments.benchmark.validate_cells --help
uv run --no-sync python -m experiments.benchmark.figures catalog --help
```

Benchmark products contain scientific tables and figure bundles. The panel stage
calls `figures catalog` directly.

Standalone panel bundles use `uv run python -m experiments.benchmark.export_panels export`
and `uv run python -m experiments.benchmark.export_panels check`. Staged PTM reference repairs use
`uv run python -m experiments.benchmark.repair_ptm_references apply` after `stage`.

For AlphaNovo, this checkout's `submit run` uses the Submitit Slurm executor.
Baseline submissions use `submit` or `repair_campaign` from the shared source.
These commands accept explicit `--job-name`, `--concurrency`, `--cpus`,
`--memory-gb`, `--minutes`, `--partition`, `--gres`, repeated `--dependency` job
IDs, and `--hold`. `submit run --dry-run` prints the parameters and argv.
The frozen source's `.venv/bin/python` and import path are used on compute nodes.
Submitit writes its scripts, serialized calls, and logs under the run's log directory.

The code trusts configured paths. No file-hash inventory, source seal, historical
receipt chain or producer-authentication pass is required. Scientific checks on
spectrum identity, cohort membership, chemistry, completeness and statistical
arrays remain in the producers. Existing pool deployments and historical results
are retained independently of the current Git code.

### Rebuild from configured paths

Edit [config/rebuild.yaml](config/rebuild.yaml) to select the current scientific
registries, benchmark data, HLA inputs and output directory. Relative paths are
resolved against the configuration file. Each phase contains independent Python
module commands; phases execute in their declared dependency order. The same
command can be rerun in place:

```bash
uv run --no-sync python -m experiments.benchmark.repair_products \
  --config experiments/benchmark/config/rebuild.yaml
```

Use `--phase composite` or `--phase panels` to rebuild only that phase. Command
logs live under the configured output directory. Other scientific entry points
can be added as phase commands with their existing CLI arguments.

### Render directly from selected data

Use the selected generation's configuration and inputs. The following renders the
species/HLA benchmark composite locally. `PRODUCT_ROOT` must identify a completed
generation with scoring, digest-profile, binding, and core products:

```bash
: "${PRODUCT_ROOT:?Set the completed product generation directory}"
export BENCHMARK_CONFIG_ROOT="$PRODUCT_ROOT/config"
export BENCHMARK_SUITE_ROOT="$PRODUCT_ROOT/benchmark"
export HLA_CAMPAIGN_CONFIG="$PRODUCT_ROOT/config/hla_config.json"
export HLA_GT_ALLELE_BINDERS="$PRODUCT_ROOT/binding/hla1/binders.parquet"
export HLA_NMII_CORES="$PRODUCT_ROOT/binding/hla2/cores.parquet"
export MPLBACKEND=Agg
export ALPHANOVO_BENCHMARK_OUTPUT_DIR=outputs/benchmark_composite

uv run --no-sync python -m experiments.benchmark.compositing.render_benchmark --refresh-data
```

Layout-only iteration may omit `--refresh-data`; changed upstream data or scoring
requires it. Refresh HLA normalization separately with
`uv run --no-sync python -m experiments.immunopeptidomics.shared.warm_prediction_cache --refresh`
when those inputs or adapters change. `ALPHANOVO_BENCHMARK_OUTPUT_DIR` controls
the composite output directory. New renders emit
`benchmark_composite.pdf` and `benchmark_composite.png`, with one centered model
legend inside the composite. RF stacks above CT, and MD stacks above RN.
There is no separate model-legend export. Manuscript numbering is
assigned in LaTeX. Renamed data caches rebuild on the first render. Direct renderer paths resolve from the repository root; the configured rebuild
runner resolves its paths before launching child processes.

PTM plots additionally require the built stratum manifest, current master table,
and backbone-bootstrap parquet. With the same selected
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
| Species, HLA recovery/lengths, paired motifs | `compositing.render_benchmark` |
| PTM single panels | `ptm_holdout_panels` |
| PTM row and composite layouts | `ptm_holdout_rows`, `ptm_holdout_composite`; select `head_to_head` or `capability` explicitly |
| Training-support relationships | `ptm_support_performance`; the census comes from `census_ptm_training_support` and requires the separate training corpus |
| Catalog and pooled-sensitivity outputs | `publication_figures`, `gallery_figures`; pooled RNoVA preparation uses the shared runtime's sensitivity workflow |

Use installed Arimo and the shared plotting style. Outputs retain editable vector
text, 5–7 pt lettering, 0.25–1 pt strokes, at most 183 × 170 mm, and 300-dpi PNGs.
Panels retain sample-size and rate-denominator labels. Oversized race plots
paginate without dropping strata; export the full page set and companions.
Standalone PTM data panels share one separate `_legend` artifact per family.
PTM row and composite producers also export their model/status key separately
for assembly, while retaining the legend band in assembled pages. Standalone
panels and assembled pages are unlettered.

Reproduction uses the same configured paths and producer commands. Pass
`--refresh-data` after changing upstream scoring or plot inputs; omit it for
layout work that reuses existing plot data. Upstream Git pins document the model
source choice without imposing per-file authenticity checks.

## Exported outputs and checks

The acquisition campaign keeps a stable root at
`/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/`.
Its [README](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/README.md) links to the selected outputs:

- Species/HLA composite: [PDF](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/figures/species_hla/benchmark_composite.pdf)
  and [PNG](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/figures/species_hla/benchmark_composite.png).
  The centered integrated legend stacks RF above CT and MD above RN; this
  composite has no separate legend file.
- PTM figures: [figure family](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/figures/ptm/), including the
  [primary recall/precision comparison](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/figures/ptm/main/rows/head_to_head/ptm_holdout_v083_rows_head_to_head.pdf).
- [Review findings, Misha's feedback and validation evidence](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/review/index.md).

Selected metrics, peptide-spectrum matches, bootstrap results and plot data live
under `results/`; figures under `figures/`; current configuration and references
under `config/` and `inputs/`; native execution and rendering records under
`runs/`. Closed campaigns live in `runs/history/`. Original execution receipts
remain historical artifacts; current configuration selects their associated
locations. Current path-dependent manifests are explicitly reissued.

The species/HLA composite includes ten applicable variants. PTM-only checkpoints
are omitted. The PTM metrics cover 14 methods across 75 strata; the figures show
12 current variants, with 58 strata in the primary display and all 75 in the
complete display. All 140,343 reference spectrum entries remain (one spectrum
appearance within one stratum), including 708 unavailable because their
acquisition charge is unknown.

RNoVA is complete for 75 native populations: 70 HLA acquisitions, four species
inputs and the PTM discovery pool. The [current result catalog](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/results/rnova.json)
binds all three scored families and their validated figure inputs. Reported
predictions come from 57 full-H100 populations and 18 L40S populations; none use
MIG output. Compatible completed predictions were reused after exact input,
candidate, source and completion checks. The documented frozen-UniMod lookup
patch resolves named tokens without changing discovery, candidate bytes or the
author formula table. Native stage-six FDR was not applied. Original chemistry
failures and canceled partial attempts remain preserved with their receipts.

Shared dependencies and older campaigns remain under
`/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/`.
The earlier `figure_data/benchmark/` and `figure_data/benchmark/ptm_holdout/`
releases are historical. Existing runtime prefixes and superseded source copies
are removed only after their replacements pass end-to-end verification.

For source changes, run `make test` and the relevant native/CLI smoke checks;
GPU-dependent tests use `make test-cluster`. For a publication refresh, run the
producers, inspect the emitted artwork, verify populations and companions, and
update both shared PDF and PNG. Keep generated artifacts and local planning notes
out of commits.
