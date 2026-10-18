# Benchmark methodology and alphabet fairness

This document describes the **current worktree implementation**, not a blanket
approval of previously generated results. Benchmark production keeps ordinary
model/configuration metadata, command logs, input/output paths and figure producer
maps, without inference execution receipts, figure-generation receipts,
file-content hashing or authentication gates. These metadata do not certify
unchanged bytes. Historical frozen jobs used a different workflow; their execution
records are not requirements of the current worktree implementation.

## 1. What is being compared?

The unit of evaluation is a **peptide-spectrum match (PSM)**: a model's selected
prediction is compared with the reference assigned to the same spectrum. The
benchmark does not choose whichever beam best matches the reference, or whichever
reference happens to match a prediction elsewhere in the dataset.

There are three separate questions:

1. **Representation fairness:** do different native encodings of the same peptide
   preserve the same residue sequence, modification mass, and modification site?
2. **Metric fairness:** after conversion, do all models use the same reference
   population, match rule, denominator, and uncertainty calculation?
3. **Experimental comparability:** are input information, checkpoint exposure,
   decoding settings, and model capabilities comparable?

Tests can strongly defend the first two. They cannot establish the third simply
by demonstrating that parsers agree.

### Evaluation populations

The registry is
[`experiments/benchmark/config/datasets.yaml`](../experiments/benchmark/config/datasets.yaml).

| Regime | Interpretation |
|---|---|
| `five_deleaked` | Historical directory name. The publication benchmark uses four species; Monodelphis is validation-only. The source-managed subset defines the shared spectrum opportunities. |
| `five_leaked` | Less-filtered comparison population, also excluding Monodelphis from published test results. It is not an independent held-out test simply because scoring succeeds. |
| `nine_species` | The re-released species-split nine-species benchmark, not an interchangeable copy of the original benchmark. |
| `ptm_holdout` | Per-modification strata. A PSM carrying several modifications may occur in several strata; strata are not disjoint populations. |
| PXD006939 HLA-I/HLA-II | Declared run cohorts with complete or source-managed heldout references. Reference PSMs are retained even when a model emits no corresponding prediction. |

The four publication species are *Chromera velia*, *Oryzias latipes*,
*Neurospora crassa*, and *Phaeodactylum tricornutum*. Monodelphis must not enter
benchmark/test metrics, aggregates, bootstrap denominators, figures, or public
companion tables. Its historical predictions can remain private validation
artifacts. A folder named `five_*` does not override that exclusion.

In the current repair campaign, `five_deleaked` has 73,884 scored spectra, and
the pooled non-tryptic Chromera/Oryzias population has 38,706. These are campaign
identities, not constants to hard-code into general-purpose scoring.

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
decoding controls. Additional native settings live in the corresponding
[shared baseline runtime](../experiments/benchmark/README.md#baseline-execution-source)'s
`model_runners/` scripts and pinned native configurations. Baseline setup and
execution code is maintained outside this repository; shared preparation,
saved-output adapters, scoring, figures and AlphaNovo inference remain here.
Different recommended beam widths or a native greedy/CTC decoder are not replaced
with a common arbitrary decoder for the convenience of the benchmark.

A model need not support every PTM to be scored. Unsupported PTMs are a model
capability limitation, not permission for the evaluator to erase that PTM from
the reference or silently omit hard spectra. Recorded method-unavailable
cells are reported separately from completed predictions and zero scores.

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
| InstaNovo-P | PTM-specialist CSV route; applicable to PTM holdout, not automatically to every HLA cohort |
| PrimeNovo-PTM | PTM-specialist TSV route; its mass-only phosphate token does not establish a residue-specific phosphosite identity |

Sharing a loader means sharing an export convention. It does **not** mean sharing
a model vocabulary, checkpoint, confidence scale, or trained PTM support.
HLA staging has additional model-specific adapters before writing its common
predictions CSV; those routes must be tested as well as the final peptide parser.

### Spectrum alignment is part of correctness

For native AlphaNovo, the selected row is `beam_rank == 0`, aligned by `spec_idx`
to the HDF. Missing, duplicated, or inconsistent best-beam assignments fail.
Native inference uses an acquisition-only HDF with empty reference annotations,
so the saved `truth` column may be absent or contain framing only. Any nonempty
saved truth is checked as a diagnostic; the independent labelled HDF remains
the scoring reference.

External outputs are aligned using their actual scan-index or source-spectrum
keys. An indexed export may omit a spectrum: its missing prediction is restored
as an abstention **without removing the reference**. A shortened flat row-order
file without a trustworthy alignment key is rejected rather than shifted against
the wrong targets. Named-spectrum alignment also checks available precursor
information. Reference parsing/repair is a cohort-level operation, not a
model-specific way to improve the denominator.

Literal `NA` and `NAN` are valid peptide sequences, not missing-value markers.
The pandas-based CSV/TSV and mzTab peptide loaders disable the default
missing-string vocabulary and accept empty fields and `null` as missing instead.
RNoVA's native CSV contract uses an empty field for abstention; a literal `null`
remains an invalid emission there. The short-sequence regression tests exercise
the loader contract, not a claim about native decoding minimum lengths.

Reference parse failures raise with source-row locations and a regeneration
instruction. Do not enable malformed chemistry to force matching row counts.
Residue-specific terminal pyro-Glu attaches to residue one and preserves peptide
length; impossible historical mass encodings must be regenerated from source
annotations. Train/test exclusion lookups collapse I/L symmetrically. HLA-II
binding-predictor reference and prediction inputs use that same convention.

Implementation:
[`prepare_file_pair`](../external_model_evals/external_model_helpers.py) and
[`prepare_alphanovo_pair`](../experiments/benchmark/score_alphanovo_subset.py).

## 3. What an alphabet token means

### AlphaNovo: IDs and replacement tokens

The authoritative input is the saved integer sequence plus the alphabet used
when those IDs were generated. A contract contains the ordered amino acids,
modification delta masses, SMILES equivalences, and complete ordered token list.
`load_alphabet_contract` reconstructs that alphabet and requires exact agreement
with the declared token ordering. Reordering a vocabulary without changing its
IDs is an error, not a harmless display change.

An AlphaNovo modified-residue token **replaces its declared residue**. For example:

```text
Native display:   FTDTSL[Oxidation@M]Y
Native backbone:  FTDTSLMY
Generic spelling: FTDTSLM[Oxidation]Y
Annotation:       Oxidation@M at residue 7
```

Treating the native display as a generic suffix notation would attach the token
to L and lose M. Therefore native display/detokenized columns are not reparsed as
the authoritative prediction. Saved IDs take precedence.

The first native EOS terminates the emitted peptide. Padding/class/separator
framing is non-emitting; unknown/mask emissions are not silently removed. An ID
outside its saved alphabet, an unsupported token meaning, or a declared known
modification whose mass disagrees with the shared ontology raises an error.
Generic terminal tokens contribute a mass delta but no extra amino acid.
Residue-specific terminal tokens already include their residue.

Implementation: [`external_model_evals/alphanovo.py`](../external_model_evals/alphanovo.py).

### External models: preserve chemistry, not spelling

The generic parser accepts supported bare signed deltas, parenthesized deltas,
numeric brackets, named modifications, and UniMod identifiers. For example,
`M[Oxidation]`, `M[UNIMOD:35]`, and the supported rounded `M+15.995` spelling
represent the same modified residue. Known aliases such as GlyGly/GG share their
canonical identity. Terminal placement is validated rather than guessed from a
stripped string.

Numeric outputs are not all rounded onto the nearest familiar PTM:

- A numeric token can receive a known name when it is the known mass rounded to
  the decimal precision retained by its parsed numeric value.
- Other finite deltas retain their numerical mass and site as `MassShift:`
  annotations, including modifications absent from AlphaNovo's default alphabet.
- Named modifications preserve their chemical identity instead of being
  reassigned to a nearby mass. Sulfo and Phospho remain different annotations.
- Multiple modifications on a site retain their summed mass. Zero net shifts
  do not add a spurious residue or mass.
- Unrecognized syntax or unresolved names do not become an unmodified shorter
  peptide. Generic malformed emissions receive an unmatchable NaN-mass sentinel.

Casanovo's declared `[Ammonia-loss]-` token is a generic N-terminal neutral
loss. On an N-terminal Q it can resolve to pyro-Glu; where no residue-specific
identity is justified, the parser retains the declared loss as a terminal
`MassShift:` instead. Rejecting that supported native token would unfairly turn
a mass-correct prediction into an error. This rule does not permit arbitrary
named modifications at incompatible sites.

The shared evaluation alphabet includes both reference and prediction
annotations. Its implementation starts from the common constants and appends
required masses, but this is an **evaluation representation**, not an imposed
inference vocabulary. A competitor-only modification is not discarded because
AlphaNovo cannot emit it.

Implementation: [`external_model_evals/peptide.py`](../external_model_evals/peptide.py).

## 4. The match rule: mass correctness is not chemical identity

`Alphabet.get_residue_masses()` converts each peptide into one mass per residue. Valid generic
N/C-terminal deltas are folded into the adjacent residue, so a terminal token
does not inflate the amino-acid count. Misplaced terminal tokens and unresolved
emissions remain unmatchable.

The shared Novor-style alignment uses:

- absolute cumulative residue-mass difference **strictly below 0.5 Da**;
- absolute aligned individual residue-mass difference **strictly below 0.1 Da**.

A peptide match additionally requires nonempty peptides, equal residue counts,
and every residue matched. Equal total precursor mass alone is insufficient.
The precursor constraint used by an inference decoder is distinct from this
post-inference residue/cumulative-mass comparison.

Consequences that must not be hidden:

- I and L are mass-indistinguishable and receive the same mass score.
- K/Q substitutions can also be tolerance-correct without being chemically
  identical: their residue masses differ by about 0.036385 Da. The test matrix
  explicitly distinguishes this from exact I/L mass equality.
- A relocated PTM generally changes local/cumulative masses and fails; it is not
  rescued merely because the final peptide mass is unchanged.
- Distinct near-isobaric chemistry can still fall within the scoring tolerance.
  Sulfo and Phospho differ by about 0.009516 Da, so preserving their names does
  **not** make this metric distinguish them at a 0.1 Da residue tolerance.
- A finite open mass shift can satisfy the mass criterion without establishing
  a unique chemical identity. A mass-correct call is not proof of PTM identity
  or experimental site localization.

Changing these tolerances or replacing this endpoint with exact chemical
identity would be a scientific metric change, not a parser cleanup.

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

An abstention lowers recall but does not enter the emitted-prediction precision
denominator. An invalid **emission** enters that denominator as an error. Invalid
syntax is not a license to claim the model abstained. A corrupt file/ID contract
that prevents trustworthy interpretation is rejected instead of scored away.
For wholly unparseable external strings, the sentinel does not reconstruct how
many unknown residues the model intended; peptide-level emission accounting is
the defensible invariant, not a claim of identical partial-AA credit for all
malformed formats.

The shared metric and HLA summaries use precision 1 when a nonempty reference
cohort has no emissions; recall is zero. Empty-reference HLA rates are NaN.
Always retain the emitted count alongside precision.

## 5. HLA accuracy, backbone recovery, and motifs are different endpoints

All HLA accuracy paths—evaluation CLI, standalone panels and **Figure 2**—use
[`shared/novor.py`](../experiments/immunopeptidomics/shared/novor.py), which calls
the production mass-matching engine in `alphanovo/utils/metrics.py`.
Registered PXD references reconstruct modifications/sites from source HDFs and
check one-to-one agreement with the frozen labelled cohort. Other HLA references
must carry canonical `sequence`, `mods`, and `mod_sites` columns. Missing
chemistry is an error, not an assumption of an unmodified peptide. Spectrum Mill
lowercase modifications require an explicit source-search modification map.

Its length-bin recall/precision use labelled/emitted PSM denominators. Its
reference-backbone recall numerator is the number of distinct reference
backbones having **at least one same-spectrum mass-correct assignment**. Finding
a reference peptide on some other spectrum is not sufficient. The denominator
is the unique reference-backbone set, not all PSMs.

The backbone-only evaluator and edit-distance AA endpoint have been removed.
Published scalar fields are `peptide_recall`, `peptide_precision`, `aa_recall`
and `aa_precision`; AA rates sum matched and reference/predicted residue counts
before division. New tables identify `metric_endpoint=ptm_aware_novor`, and
generation schema 3 rejects legacy completion markers. Old tables must be
regenerated, not relabelled. The legacy precision-coverage AUC scalar is removed.

A saved native SMILES equivalence can represent deamidated N/Q using the same
IDs as D/E, whereas generic annotations retain N/Q plus deamidation. The shared
mass matcher treats these representations equivalently. Descriptive backbone
strings can differ without implying different mass correctness; they are not a
second sequencing-accuracy endpoint.

Motif panels assess binding-predictor-conditioned plausibility in explicit
allele/length populations. They are not an independent accuracy assay. Keep the
paired search/prediction population, eligibility filters, and retained counts
with each motif. A binding logo does not establish de novo correctness, PTM
localization, training independence, or biological validation.

## 6. Confidence, FDR diagnostics, and uncertainty

Raw peptide/AA accuracy uses all outputs, without selecting a favourable
confidence threshold. Confidence curves use each model's native ranking score;
scores from different models are not assumed to share a calibrated scale.

Where the shared retrospective recall-at-FDR diagnostic is permitted, thresholds
include complete confidence-tie groups. Missing confidence is excluded from
ranking, not from the recall denominator. Threshold selection on the evaluated
labels is descriptive and does not establish prospective FDR control.

**RNoVA is an explicit exception:** preserve its native internal path-quality
filter for PTM discovery, but score raw stage-five predictions without final
peptide-FDR filtering. Do not publish an RNoVA empirical-FDR metric. Native
Q-score confidence remains available for precision–recall diagnostics. An
insufficient native discovery null is a recorded method limitation; benchmark
labels must not be used to manufacture candidate support.

For uncertainty, [`bootstrap_metrics.py`](../experiments/benchmark/bootstrap_metrics.py)
caches per-spectrum matches, emissions, residue counts, reference-backbone IDs,
and confidence. Models must have identical reference alignment. The primary
bootstrap resamples reference-backbone clusters, using the **same multiplicities
for every model**. The direct point estimate remains spectrum-weighted; a
backbone-balanced diagnostic and equal-stratum macro are separately labelled.
Overlapping PTM strata share backbone multiplicities rather than pretending
their duplicated PSMs are independent. Missing/nonestimable/degenerate intervals
remain unavailable, not zero-width claims of certainty. The campaign records
its replicate count and seed; they are part of the result configuration.

## 7. What still limits a fairness claim?

1. **Acquisition inputs require rebuilding.** Species/PTM/HLA exports require
   `precursor_mz_observed` and `charge_observed`, and the native competitor
   boundary removes reference annotations. Theoretical precursor masses and
   search-assigned charges must not reach decoding. The primary AlphaNovo
   configuration uses isolation-window constrained decoding with complete window
   targets and offsets recovered independently from the original acquisition.
   Decoding in ppm mode is a separate condition.
   For the PTM campaign, the user approved a temporary source-specific ppm
   exception on 2026-10-18 for the eleven Heymann mzMLs with prefix
   `20250115_Zeno1_Evo11_21min_TiHe_SA_H032_DDA_` and suffixes `CID_01`–`CID_03`,
   `EAD_15eV_01`–`EAD_15eV_03`, `EAD_7eV_01`–`EAD_7eV_03`,
   `EAD_7eV_CID_02`, and `EAD_7eV_CID_03`. Apply ppm mode to these source files,
   rather than switching their entire PTM strata to ppm. Other sources retain
   window mode. Declare the decoding condition per source and in the resulting
   comparison; preserve acquisition m/z, charge and all reference denominators.
   Missing isolation widths remain unresolved and must not be fabricated.
   Revisit these sources when original acquisition settings become available.
   Existing predictions are not evidence of this repaired input policy. Original
   acquisition m/z and charge backfill and matching native inference are required
   before a new comparison.
2. **Training independence is not established.** Reference overlap filtering
   is not a checkpoint-linked training/validation/pretraining/augmentation audit.
   Neither plain run records nor a successful computation justify a stronger
   held-out-independence claim without that evidence.
3. **Vocabulary capacity differs.** The adapter must preserve every supported
   emitted token, but cannot give a restricted model the ability to predict a
   PTM it was not trained/configured to emit.
4. **Mass ambiguity remains.** The published mass tolerances cannot resolve all
   chemically distinct peptides. Backbone and motif endpoints are weaker still.
5. **Synthetic tests are not full-campaign receipts.** They defend parsing,
   alignment, and scoring behavior, not every future checkpoint/export or the
   completeness of every real inference run. Numeric/open vocabularies cannot
   be exhaustively enumerated with finite fixtures.
6. **Old results do not inherit a source fix.** Predictions may be reusable,
   but affected scorer-dependent caches, metrics, bootstraps, and figures need
   regeneration. Cache refresh is explicit: rebuild affected derived products
   after changing inputs, alphabets, or scoring semantics, and use the Figure 2
   renderer's `--refresh-data` when its prepared data needs replacement.
   For HLA prediction normalization, first run
   `uv run --no-sync python -m experiments.immunopeptidomics.shared.warm_prediction_cache --refresh`.
7. **Run records are not content authentication.** Benchmark code does not
   reread inputs, checkpoints, runtime trees, or outputs to compute checksums.
   It retains scientific schema, alignment, denominator, cohort, and completion
   checks. It does not detect arbitrary same-path file edits or corruption.

## 8. Regression tests and reproduction

The targeted tests should be run from the repository root. In this repair
workspace, keep using `--no-sync` and suppress bytecode writes to avoid modifying
the environment used by inherited frozen jobs:

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  uv run --no-sync pytest \
  tests/benchmark/test_model_alphabet_fairness.py \
  tests/benchmark/test_alphanovo_native.py \
  tests/benchmark/test_peptide.py \
  tests/benchmark/test_terminal_mass_scoring.py \
  tests/benchmark/test_score_alphanovo_subset.py \
  tests/benchmark/test_external_helpers.py \
  tests/test_hla_adapters.py tests/test_hla_novor.py
```

The broader CPU lane is:

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  make test PYTEST='uv run --no-sync python -m pytest'
```

### Coverage and limits

| Test file | Observable contract |
|---|---|
| [`test_model_alphabet_fairness.py`](../tests/benchmark/test_model_alphabet_fairness.py) | All registered general-benchmark routes, real export converters/loaders, independently annotated HDF references, changed/mislocalized PTMs, I/L and tolerance-only matches, invalid emissions, and abstentions. Exhausts the local AlphaNovo canonical ordinary/modification IDs under original and reordered saved contracts, and the complete local Casanovo residue table. Exercises PTM-specialist tokens, open-mass boundaries, and literal `NA`/`NAN` peptides versus missing predictions across every external-model route. |
| [`test_hla_adapters.py`](../tests/test_hla_adapters.py) | All registered HLA model families through their native-format adapters and persisted outputs, noncontiguous/reordered spectrum keys, full cohort denominators, terminal chemistry, saved-ID authority, and current PTM-aware versus legacy backbone outcomes. Includes the deamidated N/Q versus D/E boundary. |
| [`test_hla_novor.py`](../tests/test_hla_novor.py) | Source-managed reference chemistry, missing fields, native versus external PTM scoring, and finite deltas that can be mass-correct without being chemically resolved backbones. |
| [`test_alphanovo_native.py`](../tests/benchmark/test_alphanovo_native.py) | Replacement-token semantics, saved aliases, EOS, invalid IDs, unknown/mask emissions, unknown masses, and terminal placement. |
| [`test_peptide.py`](../tests/benchmark/test_peptide.py) | Numeric/name/UniMod aliases, generic ammonia loss, non-snapping of nearby chemistry, mass preservation, and rejection of invalid syntax/sites. |
| [`test_terminal_mass_scoring.py`](../tests/benchmark/test_terminal_mass_scoring.py) | Terminal mass folding and residue-count/match semantics. |
| [`test_score_alphanovo_subset.py`](../tests/benchmark/test_score_alphanovo_subset.py), [`test_external_helpers.py`](../tests/benchmark/test_external_helpers.py) | Independent HDF references, spectrum alignment, retained denominators, and saved-prediction scoring. |

**Exhaustive finite-token coverage is limited to the local AlphaNovo and Casanovo
alphabets.** The other model routes have representative chemistry/format
contracts, not a claim that every checkpoint-specific vocabulary was enumerated.
RNoVA's open/discovery-dependent alphabet is necessarily tested by boundary
examples rather than exhaustive enumeration. The specialist HLA exclusions
follow actual cohort registration, not display-name lists.

The neutral-loss regression deliberately fails with the earlier parser even
against an independently encoded, valid reference. The corrected parser retains
that emitted mass rather than weakening the match rule or dropping the row.
No test requires running a neural network, reading the large campaign datasets,
or writing to shared storage.

Test outcomes belong with the executed verification report; they are not a
permanent claim that every future revision passes.
