# Benchmark evaluation

The [benchmark guide](../experiments/benchmark/README.md) gives current result
paths and run commands. This document defines inputs, prediction alignment,
scoring and uncertainty.

## Populations

One selected prediction is evaluated against the reference peptide-spectrum
match (PSM) assigned to the same spectrum. The
[dataset registry](../experiments/benchmark/config/datasets.yaml) defines cohorts.

| Dataset | Reference population |
|---|---|
| `five_deleaked` | Chromera velia, Oryzias latipes, Neurospora crassa and Phaeodactylum tricornutum from the MetaPTCM v0.8.3 validation split. Monodelphis is validation-only. |
| `five_leaked` | Less-filtered comparison population, also excluding Monodelphis from test results. |
| `nine_species` | Re-released, species-split nine-species benchmark. |
| `nine_species_deleaked` | Strict model-aware sequence-isolated subset; predictions derive from the same native runs. |
| `ptm_holdout` | Overlapping modification strata. A spectrum can appear in several strata. |
| PXD006939 HLA-I/HLA-II | Declared run cohorts and configured held-out references, including spectra with no emitted prediction. |

Keep physical spectra, spectrum–stratum appearances and unique peptide backbones
separate when reporting sample sizes. Monodelphis is excluded from test metrics,
aggregates, bootstraps and figures. HLA-I length panels use reference lengths
8–11 aa; unavailable model/cohort combinations are distinct from zero scores.

## Acquisition inputs

All models use acquisition-derived `precursor_mz_observed` and `charge_observed`.
Theoretical masses and search-assigned charge are excluded from decoding.
Unknown-charge spectra remain in reference denominators and receive abstentions;
native inference uses the same charge-known subset for every model.

Baseline MGFs contain no reference annotations. AlphaNovo uses an acquisition-only
HDF with empty reference fields and native reference metrics disabled. Independent
labelled HDFs supply scoring truth.

AlphaNovo uses acquisition isolation-window targets and offsets. The PTM
comparison uses 50 ppm decoding for source mzMLs with prefix
`20250115_Zeno1_Evo11_21min_TiHe_SA_H032_DDA_` and suffixes `CID_01`–`CID_03`,
`EAD_15eV_01`–`EAD_15eV_03`, `EAD_7eV_01`–`EAD_7eV_03`,
`EAD_7eV_CID_02` and `EAD_7eV_CID_03`, whose isolation widths remain unresolved.
All other sources use window mode. Preserve this source-specific condition,
including within mixed-source strata.

## Prediction alignment

The [model registry](../experiments/benchmark/config/models.yaml) selects
checkpoints, saved-output formats, applicability and AlphaNovo settings. Native
baseline execution is maintained in the private
[baseline repository](https://github.com/BorgwardtLab/alphanovo_baselines).
Each model retains its configured decoder, vocabulary and confidence scale.

| Saved format | Loader route |
|---|---|
| AlphaNovo IDs and alphabet | Best beam (`beam_rank == 0`), aligned to labelled HDF by `spec_idx`. |
| Casanovo-family mzTab | Casanovo, AdaNovo and ModaNovo loaders. |
| InstaNovo-family CSV | Configured prediction columns, including converted HelixNovo/RefineNovo and ContraNovo outputs. |
| PiPrimeNovo-family TSV | Configured TSV adapter, including the PTM checkpoint. |
| RNoVA stage-five output | Dedicated native-token loader before final peptide-FDR selection. |

Indexed outputs retain omitted predictions as abstentions. A shortened file in
spectrum order requires an alignment key; ambiguous, duplicate or inconsistent
assignments raise errors. Named-spectrum alignment also checks available
precursor information. Nonempty saved AlphaNovo truth is checked diagnostically;
the independent labelled HDF remains authoritative.

CSV/TSV and mzTab loaders preserve literal peptides such as `NA` and `NAN`;
empty fields and `null` denote missing values. RNoVA uses empty fields for
abstentions and treats literal `null` as an invalid emission. Unresolved emitted
peptides count as errors; invalid references stop scoring.

Implementation: [external_model_helpers.py](../external_model_evals/external_model_helpers.py)
and [score_alphanovo_subset.py](../experiments/benchmark/score_alphanovo_subset.py).

## Token interpretation

### AlphaNovo

Saved integer IDs are decoded with the saved ordered alphabet, including its
modification masses and SMILES equivalences. Modified-residue tokens replace
their declared residue:

```text
Native display:   FTDTSL[Oxidation@M]Y
Native backbone:  FTDTSLMY
Generic spelling: FTDTSLM[Oxidation]Y
Annotation:       Oxidation@M at residue 7
```

Suffix parsing of that native display would attach oxidation to L and lose M.
Generic terminal tokens add a mass delta without a residue; residue-specific
terminal tokens include their residue. The first EOS ends the peptide. Framing
and padding are removed; unknown/mask emissions retain unresolved positions.
Invalid IDs, unsupported semantics or known-mass disagreements raise errors.

Implementation: [alphanovo.py](../external_model_evals/alphanovo.py).

### External modifications

The shared parser accepts supported signed deltas, parentheses, numeric brackets,
named modifications and UniMod IDs. `M[Oxidation]`, `M[UNIMOD:35]` and the
supported rounded `M+15.995` spelling represent the same modified residue.

- Known rounded numeric masses resolve at the precision of the parsed value;
  other finite deltas retain their mass and site as `MassShift:` annotations.
- Named modifications retain chemical identity and residue/terminal constraints,
  including near-isobaric Sulfo and Phospho.
- Stacked modifications contribute their summed site mass; zero net shifts vanish.
- Unresolved syntax or names produce unmatchable NaN masses while retaining the
  emitted-prediction count.

Casanovo's `[Ammonia-loss]-` resolves to pyro-Glu on N-terminal Q and a generic
terminal mass shift elsewhere. Residue-specific pyro-Glu preserves peptide length.
The evaluation alphabet includes reference and prediction masses beyond any one
model's vocabulary; models are scored against all reference PTMs.

Implementation: [peptide.py](../external_model_evals/peptide.py).

## Mass matching and denominators

Terminal deltas fold into the adjacent residue without changing peptide length.
Novor-style alignment requires cumulative mass difference **<0.5 Da** and aligned
residue-mass difference **<0.1 Da**. A peptide match requires equal nonzero residue
counts and every residue to match.

I/L are mass-identical. K/Q differ by about 0.036385 Da and Sulfo/Phospho by about
0.009516 Da, both within the residue tolerance. PTM relocation can change local
and cumulative masses enough to fail, but a mass match alone does not establish
chemical identity or experimental site localization.

For a reference cohort, let `N` count labelled spectra, `E` emitted predictions,
`C` matched PSMs, `A` matched residues and `T`/`P` reference/predicted residues:

```text
Peptide recall    = C / N
Peptide precision = C / E
AA recall         = A / T
AA precision      = A / P
```

Abstentions remain recall misses and contribute no emissions. Invalid emissions
remain precision errors; recoverable residues may receive partial AA credit.
A nonempty reference cohort with no emissions has precision 1 and recall 0;
empty-reference HLA rates are NaN. Retain emitted counts alongside precision.

Implementation: [Alphabet.get_residue_masses](../alphanovo/tokenizers/tokenizers.py)
and [shared mass metrics](../alphanovo/utils/metrics.py).

## HLA summaries and motifs

[shared/novor.py](../experiments/immunopeptidomics/shared/novor.py) applies the
same mass matcher to references with explicit `sequence`, `mods` and `mod_sites`.
Registered PXD references reconstruct chemistry from source HDFs and check
one-to-one cohort alignment. Spectrum Mill lowercase annotations require their
source-search modification map.

Length-bin recall divides matching PSMs by labelled spectra; precision divides
by emitted predictions. Reference-backbone recall counts each I/L-normalized
backbone once when a prediction matches a reference on the same spectrum.
AA rates sum residue counts before division. Tables identify
`metric_endpoint=ptm_aware_novor`.

Saved SMILES equivalences can encode deamidated N/Q as D/E; generic annotations
retain N/Q plus deamidation. Mass scoring treats these equivalently. Bootstrap
identities use the original reference backbone.

Motifs use paired reference/prediction spectra with predictor-defined binder
membership or usable cores. Report eligibility filters, exclusions and retained
PSM counts. Motif agreement describes binding-predictor-conditioned patterns;
sequencing accuracy is evaluated separately.

## Confidence and uncertainty

Raw accuracy uses all predictions; confidence curves rank by native model scores.
RNoVA retains its internal discovery path-quality filter, while scoring uses raw
stage-five predictions before final peptide-FDR filtering. Discovery candidates
come from a sequence-blind deduplicated input pool, independently of reference
PTM labels. Reference-grouped PTM inputs limit conclusions about unselected open
discovery. PrimeNovo-PTM's phosphate-mass token does not resolve phosphosite identity.

[bootstrap_metrics.py](../experiments/benchmark/bootstrap_metrics.py) caches
per-spectrum matches, emissions, residue counts, reference-backbone identities
and confidence. Primary points are spectrum-weighted. Paired bootstrap draws
resample original I/L-normalized reference-backbone clusters with the same
multiplicities for every model and overlapping PTM stratum. Original N/Q remain
N/Q before mass/SMILES canonicalization; I/L collapse to L.

The configured default is 5,000 replicates, seed 42 and 95% percentile intervals.
Equal-backbone weighting and spectrum resampling are separate sensitivity
analyses. Macro comparisons require the same declared strata and joint draws.
Missing, nonestimable or degenerate intervals retain NaN and a reason; completed
zero performance remains zero. Preserve percentile bounds even when they exclude
the point estimate. PR bands are pointwise. Training-support correlations are
descriptive because strata share spectra and backbones.

## Training history and refreshes

Exclusion sets establish isolation from the enumerated training/validation corpora.
They do not establish complete checkpoint independence: that requires linked
initialization, training, pretraining, augmentation and model-selection records.
Those records are incomplete for the registered AlphaNovo checkpoint, including
its PXD006939 exposure assessment. Checkpoint vocabularies also limit PTM support.

Reuse predictions when inference inputs and settings remain applicable. After
reference, alphabet, parser or scoring changes, re-export PSMs and rebuild affected
metrics, bootstraps and figures. Use the composite renderer's `--refresh-data`;
HLA normalization changes first require
`uv run python -m experiments.immunopeptidomics.shared.warm_prediction_cache --refresh`.
Paths are explicitly configured and trusted; caches require an explicit refresh
when source data changes at the same path.

Tests cover scientific calculations, alignment and data contracts in
[`tests/external_model_evals/`](../tests/external_model_evals/),
[`tests/benchmark/`](../tests/benchmark/),
[`test_hla_adapters.py`](../tests/test_hla_adapters.py) and
[`test_hla_novor.py`](../tests/test_hla_novor.py). Run `make test` for the CPU lane.
Inspect figure rendering, styling and layout visually.
