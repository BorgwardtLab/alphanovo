# Shared PXD006939 benchmark code

Shared infrastructure for the HLA-I and HLA-II comparison, using the existing search references
and construction-time holdout.

## Modules

| Module | Role |
|---|---|
| `PXD006939/build_gt.py` | Read complete/heldout reproduction HDFs, preserve `sequence`, `mods`, `mod_sites`, and map `scan = spec_idx + 1`. |
| `deleak.py` | PXD006939 registry, explicit campaign overrides, full/heldout variants and configured run declarations. `materialize` validates existing holdout parquets without rewriting them. |
| `campaign.py`, `input_evidence.py` | Configure cohorts, read selected input spectra, and require inputs for every labelled spectrum and a saved native alphabet. |
| `hdf_to_mgf.py`, `convert_slice.py` | Export selected observed spectra without peptide labels; reject missing requested spectra and stale input selections. |
| `external_to_predictions.py`, `hla_baselines.py` | Model-native adapters that preserve spectrum identity and emission/validity status. |
| `novor.py`, `eval_model.py` | PTM-aware same-spectrum peptide and micro-amino-acid precision/recall, tied-score curves and denominator accounting. |
| `search_recovery.py` | Reference-backbone recall: a unique backbone is recovered through a matching PSM on its own labelled spectrum. |
| `denovo_spectra.py` | Native prediction loading, saved alphabet interpretation and explicit cache rebuilding. |
| `binder_by_allele.py`, `nmii.py`, `predictor_envs.py` | Separately installed NetMHCpan/NetMHCIIpan support for reference binder membership and motif cores. |
| `motifs.py`, `logo.py`, `panel_style.py` | Paired motif populations, logos, model styling and publication-sized panels. |
| `atomic_io.py` | Atomic table and configuration writes. |

## Native formats and scoring

Decode native IDs with each model's saved inference vocabulary, including residue replacement and
terminal semantics. AlphaNovo display strings can lose this information. Convert decoded predictions
to canonical sequence/modification/site annotations using the shared chemistry registry, retaining
unresolved predictions for denominator accounting.

The shared PTM-aware Novor matcher uses reference modifications and sites to score mass equivalence
at the configured tolerances. Mass-equivalent matches can differ in chemical identity or PTM
localization. Unmodified-backbone agreement is a separate diagnostic.

Reference-backbone recall divides unique correctly recovered reference backbones by unique reference
backbones. Spectrum recall divides matching PSMs by labelled PSMs; spectrum precision divides matching
PSMs by emitted PSMs. Missing/blank predictions are recall misses; invalid emissions are precision
errors. Reference peptide lengths define the length bins.

Motif panels use paired reference/prediction populations and record exclusions and retained
fractions. They describe agreement with binding predictions; sequencing correctness is scored
separately.

## Reference construction

The complete reproduction is read-only at
`/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking`.
The existing strict MetaPTCM source holdout is at
`/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/PXD006939_deleaked`.

```bash
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build-deleaked
uv run python -m experiments.immunopeptidomics.shared.deleak materialize
```

The holdout removes both withheld peptide sequences and spectra that entered training under conflicting
labels. The released dataset documents its construction. Assessing checkpoint independence also
requires its training and model-selection records.

## Complete-input campaigns

Freeze the declared run list before inference, independently of prediction availability. Use a fresh
ignored output directory or a designated shared output directory.
For HLA-I, the historical reference/HDF root is `$IMMUNO/pxd6939_hla1_bench`; for HLA-II it is
`$IMMUNO/pxd6939_bench`, with the run list under `$IMMUNO/external_bench/pxd6939`.

With `GT`, `RUNS`, `HDF` and `FRESH` set to the selected reference, run list, HDF directory and fresh
output directory:

```bash
uv run --no-sync python -m experiments.immunopeptidomics.shared.campaign freeze-cohort \
  --gt "$GT" --runs "$RUNS" --output "$FRESH/input_cohort.json"
uv run --no-sync python -m experiments.immunopeptidomics.shared.convert_slice \
  "$HDF" "$FRESH/mgf" "$GT" 0 1 "$FRESH/input_cohort.json"
```

The final index/count select an array slice. Conversion fails if a requested labelled spectrum is
missing from the HDF. Reused conversions must contain the requested spectrum IDs. Refresh
conversions and caches explicitly after replacing inputs or changing scoring semantics.

`HLA_CAMPAIGN_CONFIG` maps `hla1_pxd6939` and/or `hla2_pxd6939` to explicit `gt`, `eval_dir`,
`cohort_path`, `pred_dirs`, and `inference_inputs` entries. `inference_inputs` maps each model to
an explicit list of MGF or HDF files; plotting reads only those paths. The cohort configuration
contains `reference.path` and the selected `runs`. AlphaNovo requires
`alphabet_contracts.alphanovo` pointing to its saved alphabet.
Only configured classes participate; missing required entries raise errors.

Run inference and adaptation through `campaign run`. The native command consumes `{input_dir}`
and writes `{pred_dir}`. The benchmark rebuild configuration lists the commands and paths for
scoring, binding/core preparation, and figures. Configured paths are trusted; evaluation does not
require input receipts or generated authenticity markers.

```bash
uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model \
  "$PREDICTIONS" "$GT" "$EVAL_PREFIX" --cohort-path "$COHORT"
```

For AlphaNovo, also supply `--alphabet-contract "$ALPHABET"`. Every declared run needs a schema-valid
prediction file even when all predictions abstain. Scoring checks spectrum and cohort alignment,
complete run coverage, reference chemistry, and saved alphabets directly.
