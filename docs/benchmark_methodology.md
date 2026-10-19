# Benchmark evaluation

This document describes benchmark inputs, prediction parsing, mass-based metrics,
and uncertainty estimates. The dataset and model registries define the reference
populations and evaluated checkpoints.

## 1. Evaluation unit and populations

The unit of evaluation is a peptide-spectrum match (PSM). A model's selected
prediction is compared with the reference assigned to the same spectrum.

Parsers preserve the predicted sequence, modification masses, and sites across
native formats, while the scorer applies shared reference populations, match
rules, denominators, and uncertainty estimates. Comparisons also depend on each
model's inputs, training exposure, decoding settings, and PTM support. Regression
tests cover parsing and scoring; checkpoint training histories and inference
settings require separate checks.

### Evaluation populations

The registry is
[`experiments/benchmark/config/datasets.yaml`](../experiments/benchmark/config/datasets.yaml).

| Dataset key | Evaluation population |
|---|---|
| `five_deleaked` | Publication benchmark with four species. Monodelphis is reserved for validation. The dataset configuration defines the shared reference spectra. |
| `five_leaked` | Less-filtered comparison population, also excluding Monodelphis from reported test results. Its reference-overlap filtering differs from `five_deleaked`. |
| `nine_species` | Re-released, species-split version of the nine-species benchmark. |
| `nine_species_deleaked` | Strict model-aware sequence-isolated subset of `nine_species`; native predictions are derived from the same source runs. Both variants require acquisition-backed window inputs and the four-species Figure 2 model profile. |
| `ptm_holdout` | Per-modification strata that can overlap when a PSM has several modifications. |
| PXD006939 HLA-I/HLA-II | Configured run cohorts with complete or source-managed held-out references, including spectra for which a model emits no prediction. |

The publication species are *Chromera velia*, *Oryzias latipes*,
*Neurospora crassa*, and *Phaeodactylum tricornutum*. Monodelphis predictions are
used for validation and excluded from test metrics, aggregates, bootstraps,
figures, and companion tables.

The repaired `five_deleaked` campaign has 73,884 scored spectra; the pooled
non-tryptic Chromera/Oryzias population has 38,706 spectra. Scoring code derives
population sizes from the selected inputs.

## 2. From native output to one aligned prediction

```text
Declared cohort + source MGF/HDF + model/checkpoint/configuration
                         |
                   Native inference
                         |
        Native output + run record + saved alphabet
                         |
     Model-format loader and spectrum-identity alignment
                         |
   Native-token interpretation / generic peptide chemistry parser
                         |
        Shared reference and prediction mass representation
                         |
  Per-PSM correctness and counts -> aggregate metrics -> paired bootstrap
                         |
       Data/figure generation -> scientific and artwork checks
```

### Native settings and capabilities

[`models.yaml`](../experiments/benchmark/config/models.yaml) records model
checkpoints, output formats, runner commands, applicable cells, and selected
decoding controls. Additional settings are in the
[shared baseline runtime](../experiments/benchmark/README.md#baseline-execution-source)'s
model-runner scripts and pinned configurations. Baseline setup and execution code
are maintained outside this repository. Preparation, saved-output adapters,
scoring, figures, and AlphaNovo inference are maintained here. Each model uses its
configured native decoder and beam width.

All models are scored against the complete reference modifications, including
PTMs outside their prediction vocabularies. PTM support therefore contributes to
the measured performance. Unavailable model/dataset combinations are reported
separately from completed runs and zero scores.

### Loader families

The general benchmark registry currently contains these routes:

| Model | Benchmark output route |
|---|---|
| AlphaNovo | Saved integer IDs, explicit ordered alphabet contract, native prediction CSV, authoritative HDF references |
| Casanovo | mzTab through the Casanovo-family loader |
| AdaNovo | mzTab through the Casanovo-family loader |
| ModaNovo | mzTab through the Casanovo-family loader; title/precursor alignment handles its output conventions |
| InstaNovo | Configured `predictions` CSV column through the InstaNovo-family loader |
| InstaNovo+ | Configured CSV output through the InstaNovo-family loader; serialized residue lists are normalized where the native export requires it |
| PiHelixNovo | Native-to-CSV conversion, then configured `prediction` column through the InstaNovo-family loader |
| PiHelixNovo2 | Native-to-CSV conversion, then configured `prediction` column through the InstaNovo-family loader |
| RefineNovo | Converted CSV through the InstaNovo-family loader |
| ContraNovo | CSV through the InstaNovo-family loader |
| PiPrimeNovo | TSV through the PiPrimeNovo-family loader |
| RNoVA | Raw stage-five SeqFiller output through its dedicated loader |
| InstaNovo-P | PTM-specialist CSV route; cohort availability is set in the model registry |
| PrimeNovo-PTM | PTM-specialist TSV route with a mass-only phosphate token; phosphosite identity remains unresolved |

Models that share a loader can have different vocabularies, checkpoints,
confidence scales, and PTM support. HLA staging uses additional model-specific
adapters to write its common predictions CSV. Regression tests cover those
adapters and the peptide parser.

### Spectrum alignment

For native AlphaNovo, the selected prediction has `beam_rank == 0` and is aligned
to the HDF by `spec_idx`. Missing, duplicated, or inconsistent assignments raise
an error.
Native inference uses an acquisition-only HDF with empty reference annotations,
so the saved `truth` column may be absent or contain framing only. Any nonempty
saved truth is checked as a diagnostic; the independent labelled HDF remains
the scoring reference.

External outputs are aligned by their scan-index or source-spectrum keys.
Omitted predictions in indexed exports become abstentions while their references
remain in the cohort. A shortened file in spectrum order requires an alignment
key; otherwise scoring raises an error. Named-spectrum alignment also checks
available precursor information. Reference parsing and repairs apply to the
shared cohort.

The CSV/TSV and mzTab loaders preserve literal peptide sequences such as `NA`
and `NAN`, and use empty fields and `null` for missing values. RNoVA uses empty
fields for abstention and treats literal `null` as an invalid emission.
Short-sequence tests check these parsing rules.

Reference parse errors identify the affected spectra and request regeneration.
Residue-specific pyro-Glu attaches to the first residue and preserves peptide
length. Historical invalid mass encodings require regeneration from source
annotations. Train/test exclusion lookups collapse I/L in both inputs; HLA-II
binding-predictor inputs use the same convention.

Implementation:
[`prepare_file_pair`](../external_model_evals/external_model_helpers.py) and
[`prepare_alphanovo_pair`](../experiments/benchmark/score_alphanovo_subset.py).

## 3. What an alphabet token means

### AlphaNovo: IDs and replacement tokens

Native predictions are read from saved integer IDs using their saved alphabet.
The alphabet contract contains ordered amino acids, modification delta masses,
SMILES equivalences, and the ordered token list. `load_alphabet_contract`
reconstructs the alphabet and checks the token ordering. Reordering the
vocabulary changes how saved IDs are interpreted.

An AlphaNovo modified-residue token **replaces its declared residue**. For example:

```text
Native display:   FTDTSL[Oxidation@M]Y
Native backbone:  FTDTSLMY
Generic spelling: FTDTSLM[Oxidation]Y
Annotation:       Oxidation@M at residue 7
```

Parsing that display as suffix notation would attach the modification to L and
lose M. Saved IDs preserve the replacement-token meaning.

The first native EOS terminates the emitted peptide. Padding, class, and
separator tokens are removed; unknown and mask emissions retain their positions
as unresolved residues. IDs outside the saved alphabet, unsupported token
semantics, and known modification masses that disagree with the shared ontology
raise errors.
Generic terminal tokens contribute a mass delta but no extra amino acid.
Residue-specific terminal tokens already include their residue.

Implementation: [`external_model_evals/alphanovo.py`](../external_model_evals/alphanovo.py).

### External modification notation

The generic parser accepts supported bare signed deltas, parenthesized deltas,
numeric brackets, named modifications, and UniMod identifiers. For example,
`M[Oxidation]`, `M[UNIMOD:35]`, and the supported rounded `M+15.995` spelling
represent the same modified residue. Known aliases such as GlyGly/GG share their
canonical identity. The parser validates each modification's residue and
terminal placement.

Modification handling follows these rules:

- A numeric token can receive a known name when it is the known mass rounded to
  the decimal precision retained by its parsed numeric value.
- Other finite deltas retain their numerical mass and site as `MassShift:`
  annotations, including modifications absent from AlphaNovo's default alphabet.
- Named modifications retain their chemical identity, including distinct
  near-isobaric annotations such as Sulfo and Phospho.
- Multiple modifications at one site contribute their summed mass. Zero net
  shifts are omitted.
- Unrecognized syntax or unresolved names produce an unmatchable NaN-mass
  sentinel while preserving the emitted-prediction count.

Casanovo's `[Ammonia-loss]-` token represents a generic N-terminal neutral
loss. On an N-terminal Q it resolves to pyro-Glu; on other residues, the parser
preserves the loss as a terminal `MassShift:`. Other named modifications retain
their residue and site constraints.

The evaluation alphabet includes reference and prediction annotations. It starts
from the common constants and appends the required masses, including
modifications outside AlphaNovo's default vocabulary. Each model retains its
native prediction vocabulary.

Implementation: [`external_model_evals/peptide.py`](../external_model_evals/peptide.py).

## 4. Mass matching

`Alphabet.get_residue_masses()` converts each peptide into one mass per residue.
Generic N/C-terminal deltas are folded into the adjacent residue, preserving the
amino-acid count. Misplaced terminal tokens and unresolved emissions remain
unmatchable.

The shared Novor-style alignment uses:

- absolute cumulative residue-mass difference **strictly below 0.5 Da**;
- absolute aligned individual residue-mass difference **strictly below 0.1 Da**.

A peptide match requires nonempty peptides with equal residue counts and a
match at every residue. Decoder precursor constraints and this post-inference
mass comparison are separate checks.

The tolerances have these effects:

- I and L are mass-indistinguishable and receive the same mass score.
- K/Q residue masses differ by about 0.036385 Da, within the individual
  tolerance. Regression tests cover this difference and exact I/L mass equality.
- Relocating a PTM generally changes local and cumulative masses enough to fail
  the match.
- Sulfo and Phospho differ by about 0.009516 Da, within the 0.1 Da individual
  tolerance, so they can receive the same mass score.
- An open mass shift can satisfy the match rule while its chemical identity
  remains unresolved.

Mass matches establish agreement within these tolerances. PTM identification
and experimental site localization require additional evidence. Changing the
tolerances or requiring exact chemical identity would change the metric.

Implementation: [`Alphabet.get_residue_masses()`](../alphanovo/tokenizers/tokenizers.py),
[`mass_peptide_match` and
`MassPrecisionRecallBatched`](../alphanovo/utils/metrics.py).

### Metric denominators

For a fixed reference cohort, let `N` be the number of labelled spectra, `E` the
number with emitted predictions, `C` the number with matched peptides, `A` the
number of matched residues, and `T`/`P` the reference/predicted residue counts.

```text
Peptide recall    = C / N
Peptide precision = C / E
AA recall         = A / T
AA precision      = A / P
```

An abstention lowers recall and is excluded from peptide precision's
denominator. An invalid emission remains in that denominator as an error.
Invalid file or ID contracts that prevent interpretation raise an error.
Wholly unparseable external strings receive a sentinel that preserves the
emitted-peptide count. Partial amino-acid credit depends on the residues that
each format's loader can recover.

The shared metric and HLA summaries use precision 1 when a nonempty reference
cohort has no emissions; recall is zero. Empty-reference HLA rates are NaN.
Always retain the emitted count alongside precision.

## 5. HLA metrics and motifs

The HLA evaluation CLI, standalone panels, and species/HLA benchmark composite
use [`shared/novor.py`](../experiments/immunopeptidomics/shared/novor.py), which
calls the mass-matching functions in `alphanovo/utils/metrics.py`.
Registered PXD references reconstruct modifications and sites from source HDFs
and check one-to-one agreement with the declared labelled cohort. Other HLA
references require `sequence`, `mods`, and `mod_sites` columns; missing chemistry
raises an error. Spectrum Mill lowercase modifications require a source-search
modification map.

Length-bin recall uses labelled PSMs as its denominator; precision uses emitted
PSMs. Reference-backbone recall is the fraction of distinct reference backbones
with at least one same-spectrum mass match.

The backbone-only evaluator and edit-distance AA endpoint have been removed.
Reported scalar fields are `peptide_recall`, `peptide_precision`, `aa_recall`
and `aa_precision`; AA rates sum matched and reference/predicted residue counts
before division. Tables identify `metric_endpoint=ptm_aware_novor`, and
generation schema 3 rejects legacy completion markers. Regenerate tables from
older endpoints. The legacy precision-coverage AUC scalar has been removed.

A saved native SMILES equivalence can represent deamidated N/Q using the same
IDs as D/E, whereas generic annotations retain N/Q plus deamidation. The shared
mass matcher treats these representations equivalently.

Motif panels describe binding-predictor-conditioned patterns within specified
allele and length populations. Record the paired search/prediction population,
eligibility filters, and retained PSM counts with each motif. Sequencing accuracy,
PTM localization, training independence, and biological interpretation require
separate evidence.

## 6. Confidence and uncertainty

Raw peptide/AA accuracy uses all outputs. Confidence curves rank predictions by
each model's native score; score scales can differ between models.

RNoVA retains its internal path-quality filter for PTM discovery. Scoring uses
raw stage-five predictions before final peptide-FDR filtering, with native
Q-scores available for precision-recall diagnostics. If the native discovery
null is insufficient, record that limitation. Candidate support must come from
the native discovery procedure.

For uncertainty, [`bootstrap_metrics.py`](../experiments/benchmark/bootstrap_metrics.py)
caches per-spectrum matches, emissions, residue counts, reference-backbone IDs,
and confidence. Models must have identical reference alignment. The primary
bootstrap resamples reference-backbone clusters, using the **same multiplicities
for every model**. The direct point estimate remains spectrum-weighted; a
backbone-balanced diagnostic and equal-stratum macro are separately labelled.
Overlapping PTM strata share backbone multiplicities to account for repeated
PSMs. Missing, nonestimable, and degenerate intervals are marked unavailable.
The campaign records the replicate count and seed.

## 7. Inputs, training history, and regeneration

### Acquisition inputs

Species, PTM, and HLA exports require acquisition-derived
`precursor_mz_observed` and `charge_observed`. Competitor inference inputs have
reference annotations removed. Theoretical precursor masses and search-assigned
charges are excluded from decoding.

The primary AlphaNovo configuration uses isolation-window-constrained decoding,
with window targets and offsets recovered from the acquisition. Ppm decoding is
a separate condition. The PTM campaign's temporary exception of 2026-10-18 applies
to the eleven Heymann mzMLs with prefix
`20250115_Zeno1_Evo11_21min_TiHe_SA_H032_DDA_` and suffixes `CID_01`–`CID_03`,
`EAD_15eV_01`–`EAD_15eV_03`, `EAD_7eV_01`–`EAD_7eV_03`,
`EAD_7eV_CID_02`, and `EAD_7eV_CID_03`. These source files use ppm mode; other
sources retain window mode. Record the decoding condition per source and in the
comparison, preserving acquisition m/z, charge, and all reference spectra.
Missing isolation widths remain unresolved until original acquisition settings
are available.

Rebuild acquisition inputs with observed m/z and charge, then rerun native
inference before generating comparisons under these settings.

### Checkpoint training history

A training-independence assessment requires checkpoint-linked records of
training, validation, pretraining, augmentation, and model selection. Reference
overlap filtering covers the selected reference sequences. Checkpoint-history
coverage must be assessed separately.

Model vocabularies also differ. Adapters preserve emitted tokens; each model's
trained and configured vocabulary determines which PTMs it can predict.

### Regenerating derived products

After input, alphabet, parser, or scoring changes, rebuild affected caches,
metrics, bootstraps, and figures. Use the species/HLA benchmark composite
renderer's `--refresh-data` when its prepared data needs replacement. For HLA
prediction normalization, first run
`uv run --no-sync python -m experiments.immunopeptidomics.shared.warm_prediction_cache --refresh`.
Existing predictions can be reused when their inference inputs and settings
remain applicable.

### Run metadata

Run records contain model/configuration metadata, command logs, input/output
paths, and figure producer maps. The workflow checks schemas, alignment, cohorts,
denominators, and completion. Run records store file paths without content
checksums.

## 8. Regression tests and reproduction

Package-level parsing and adapter tests are in `tests/external_model_evals/`;
benchmark scoring and workflow tests are in `tests/benchmark/`.

Run the targeted tests from the repository root. For repair workspaces shared
with running jobs, these flags reuse the installed environment and suppress
bytecode writes:

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  uv run --no-sync pytest \
  tests/benchmark/test_model_alphabet_fairness.py \
  tests/external_model_evals/test_alphanovo.py \
  tests/external_model_evals/test_peptide.py \
  tests/benchmark/test_terminal_mass_scoring.py \
  tests/benchmark/test_score_alphanovo_subset.py \
  tests/external_model_evals/test_external_model_helpers.py \
  tests/test_hla_adapters.py tests/test_hla_novor.py
```

The broader CPU lane is:

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  make test PYTEST='uv run --no-sync python -m pytest'
```

### Coverage and limits

| Test file | Behavior tested |
|---|---|
| [`test_model_alphabet_fairness.py`](../tests/benchmark/test_model_alphabet_fairness.py) | Registered model routes, export converters/loaders, independently annotated HDF references, changed/mislocalized PTMs, I/L and tolerance-only matches, invalid emissions, and abstentions. Enumerates the local AlphaNovo ordinary/modification IDs under original and reordered saved alphabets, and the complete local Casanovo residue table. Exercises PTM-specialist tokens, open-mass boundaries, and literal `NA`/`NAN` peptides across external-model routes. |
| [`test_hla_adapters.py`](../tests/test_hla_adapters.py) | All registered HLA model families through their native-format adapters and persisted outputs, noncontiguous/reordered spectrum keys, full cohort denominators, terminal chemistry, saved-ID authority, and current PTM-aware versus legacy backbone outcomes. Includes the deamidated N/Q versus D/E boundary. |
| [`test_hla_novor.py`](../tests/test_hla_novor.py) | Source-managed reference chemistry, missing fields, native versus external PTM scoring, and finite deltas that can be mass-correct without being chemically resolved backbones. |
| [`test_alphanovo.py`](../tests/external_model_evals/test_alphanovo.py) | Replacement-token semantics, saved aliases, EOS, invalid IDs, unknown/mask emissions, unknown masses, and terminal placement. |
| [`test_peptide.py`](../tests/external_model_evals/test_peptide.py) | Numeric/name/UniMod aliases, generic ammonia loss, non-snapping of nearby chemistry, mass preservation, and rejection of invalid syntax/sites. |
| [`test_terminal_mass_scoring.py`](../tests/benchmark/test_terminal_mass_scoring.py) | Terminal mass folding and residue-count/match semantics. |
| [`test_score_alphanovo_subset.py`](../tests/benchmark/test_score_alphanovo_subset.py), [`test_external_model_helpers.py`](../tests/external_model_evals/test_external_model_helpers.py) | Independent HDF references, spectrum alignment, retained denominators, and saved-prediction scoring. |

Tests enumerate the local AlphaNovo and Casanovo finite alphabets. Other model
routes use representative chemistry and format cases, including boundary cases
for RNoVA's open, discovery-dependent alphabet. Specialist HLA model availability
follows the cohort registry.

Neutral-loss regression cases check that emitted masses are preserved when
compared with independently encoded references. The tests use small fixtures
and local temporary files.
