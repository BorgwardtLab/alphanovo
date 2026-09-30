# De novo peptide sequencing benchmark

This benchmark compares AlphaNovo with native de novo sequencing baselines on a
common spectrum population using shared, PTM-aware mass matching. It supports two
main products: **Figure 2**, the species and PXD006939 HLA comparison, and the **PTM
benchmark**, which contrasts fixed-vocabulary sequencing with RNoVA's
modification-discovery-and-sequencing workflow.

The source includes data preparation, native runners, scoring, uncertainty
estimation, and figure producers. Large inputs, checkpoints, licensed predictors,
and generated results live on shared storage; a checkout or figure download alone
is not a self-contained reproduction bundle.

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

Use each model's native adapter and declared settings, not a common decoder
configuration imposed across models. Exact commands live in
[model_runners](model_runners/); checkpoints and overrides live in the registry.
The project uses `uv`; incompatible external stacks use named environments in the
single [Pixi workspace](envs/pixi.toml), with its tracked lockfile. Environment
setup and runtime-specific constraints remain in [envs/README.md](envs/README.md)
and the per-tool setup files.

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
  see [the CTC setup](envs/ctc/README.md).
- **PiHelixNovo / PiHelixNovo2:** these are separate sources and checkpoints. The
  pinned `helixnovo` Torch/CUDA stack requires compatible hardware such as L40S;
  do not run it on H100 merely because the job starts. See
  [V1](envs/helixnovo/README.md) and [V2](envs/helixnovo2/README.md).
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

### RNoVA discovery policy

The primary PTM comparison discovers a vocabulary **independently in each stratum**:

1. Run native stages 1–4 on the full stratum input. Retain the internal 1%
   target/decoy path-quality filter; it selects discovery evidence, not final PSMs.
2. Use `USE_UNIMOD=false` and `TOPK_PTM=3`. Preserve native base residues and numeric
   candidates, plus supported named residues observed in the same filtered
   stage-four sequences. [rnova_candidates.py](rnova_candidates.py) implements this
   local discovery-to-decoder repair without adding reference PTMs.
3. Run SeqFiller with native batch size one. Stage-five chunks may share the
   completed full-input pin; they must not rediscover different vocabularies.
4. Score every raw stage-five spectrum row. Do not run a final peptide-FDR filter
   or publish RNoVA `fdr_recall` estimates. Its summed native token Q-scores support
   ranking diagnostics, not calibrated cross-spectrum probabilities.

The top-three policy defines this comparison, not a universal author recommendation:
the [upstream workflow](https://github.com/zqq66/RNovA/blob/master/workflow.py) and
[worked example](https://github.com/zqq66/RNovA#quick-start-end-to-end) show different
candidate counts. Historical alternatives were inspected against benchmark results;
this history does not establish untouched policy selection. Candidate lists,
stage-four evidence, runtime configuration, and selection chronology must remain
available, with missing evidence labelled unverified.

Zero accepted discovery paths may produce a valid base-vocabulary run if sequencing
and output validation complete. A failed discovery or partial inference run is
**unavailable**, not zero recall. The native n-gram preparation may cap impossible
upper lengths using discovery evidence alone; it cannot manufacture evidence below
the native minimum. Preserve scientific failure reasons separately from
infrastructure failures.

Pooled discovery is a **separate sensitivity analysis**: one vocabulary is learned
from the pooled inputs and applied back to strata. Never choose the better protocol
per stratum, replace failed primary runs with pooled predictions, or select a
winning copy of a spectrum appearing in several strata. Execution packing must be
checked against serial execution for spectrum order, sequences, and token Q-scores
before deployment. [RNoVA runtime instructions](envs/rnova/README.md) cover the
pinned and resumable runners.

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
training, initialization, augmentation, and selection history. Its metadata shows
validation-based checkpoint selection; historical five-species comparisons also
influenced promotion. Construction-time peptide exclusions and a training-corpus
census do not establish independence of those particular weights. **Held-out
independence remains unverified**, including for PXD006939. Keep validation and
test evidence separate; `--require-held-out` cannot certify missing lineage.

The configured AlphaNovo `five_deleaked` decoder also uses isolation-window
metadata absent from competitor MGFs. Its window-mode result is not a strict
like-for-like input-information comparison; the ppm ablation addresses that
question separately. Native decoding settings differ by model and remain part of
the interpretation. Predictor agreement is computational plausibility, not measured
binding or independent sequence confirmation.

## Running and reproducing the benchmark

Run commands from the repository root. Install the project with `uv sync --extra dev`
and prepare the required named external environments. Existing configured worktrees
may use `uv run --no-sync`. Do not install or modify runtimes inside active frozen
campaigns. Submit cluster work with `sbatch`, capped arrays, private scratch, and
resources sized from measured CPU/GPU use; preserve failed-run logs.

| Stage | Entry points and required contract |
| --- | --- |
| Prepare inputs | [build_five_v083_deleaked.py](build_five_v083_deleaked.py), [build_ptm_holdout_cell.py](build_ptm_holdout_cell.py), and [HLA reference preparation](../immunopeptidomics/shared/PXD006939/README.md). Preserve authoritative row identities, chemistry, cohorts, and test exclusions. |
| Freeze, stage, infer | [repair_campaign.py](repair_campaign.py): `freeze-source`, `stage`, `plan`, `submit`, `status`. Supply declared HLA run lists/references, prepared runtimes, and one session ledger; plan and validate smoke tasks before full runs. |
| Select native outputs | [repair_products.py](repair_products.py): `declare-native`. Declare replacements before execution; preserve predecessors. Missing selected outputs must never fall back to superseded predictions. |
| Score and build products | `repair_products plan` and `run`, using an explicit native selection, PTM cell root, HLA reference subsets, and a fresh product root. Scientific native-method limitations may be declared; infrastructure failures and partial outputs block publication. |
| Quantify uncertainty | [bootstrap_metrics.py](bootstrap_metrics.py), [ptm_holdout_bootstrap.py](ptm_holdout_bootstrap.py), and the grouped bootstrap launchers. Retain population, estimand, seed, resampling unit, and model availability with the intervals. |
| Render and publish | `repair_products run` executes dependency-ordered phases. Keep producer commands, configuration, input paths, and companions with every publication; write only to an explicitly approved shared destination. |

The command interfaces are available without submitting work:

```bash
uv run --no-sync python -m experiments.benchmark.repair_campaign --help
uv run --no-sync python -m experiments.benchmark.repair_products --help
uv run --no-sync python -m experiments.benchmark.validate_cells --help
```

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
| Catalog and pooled-sensitivity outputs | `publication_figures`, `gallery_figures`, `rnova_sensitivity_publish` |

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

The latest shared Figure 2 pair is under
`/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/validation_holdout/repair_20260916T221101Z_full/`:
[PDF](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/validation_holdout/repair_20260916T221101Z_full/fig2.pdf)
and [PNG](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/validation_holdout/repair_20260916T221101Z_full/fig2.png).

The shared suite root is
`/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/`.
Campaign outputs live under `repair_campaigns/`; each product generation keeps its
own configuration, metrics, caches, and producer records. The separate
`figure_data/benchmark/ptm_holdout/` release is historical: its presence is not proof
that a later repair or pooled comparison has been published. Read the selected
generation's availability and producer records rather than inferring status from
a filename. Older execution narratives remain available in Git history.

For source changes, run `make test` and the relevant native/CLI smoke checks;
GPU-dependent tests use `make test-cluster`. For a publication refresh, exercise the
actual producers, inspect the emitted artwork, verify populations and companions,
and update both shared PDF and PNG only after approval. Keep generated artifacts
and local planning notes out of commits.
