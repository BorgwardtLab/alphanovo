# Shared PXD006939 benchmark code

Shared infrastructure for the retained HLA-I and HLA-II comparison. The benchmark uses existing
search references and the existing construction-time holdout; it does not create a new training split.

## Modules

| Module | Role |
|---|---|
| `PXD006939/build_gt.py` | Read complete/heldout reproduction HDFs, preserve `sequence`, `mods`, `mod_sites`, and map `scan = spec_idx + 1`. |
| `deleak.py` | PXD006939 registry, explicit campaign overrides, full/heldout variants and frozen run declarations. `materialize` validates existing holdout parquets without rewriting them. |
| `campaign.py`, `input_evidence.py` | Freeze cohorts, inventory supplied spectra, and require complete reference input opportunity and explicit native alphabet contracts. |
| `hdf_to_mgf.py`, `convert_slice.py` | Export selected observed spectra without peptide labels; reject missing requested spectra and stale input selections. |
| `external_to_predictions.py`, `hla_baselines.py` | Model-native adapters that preserve spectrum identity and emission/validity status. |
| `novor.py`, `eval_model.py` | PTM-aware same-spectrum peptide and micro-amino-acid precision/recall, tied-score curves and denominator accounting. |
| `audit_denominators.py` | Check the declared cohort, actual supplied spectra, reference chemistry and evaluation tables before publication. |
| `search_recovery.py` | Reference-backbone recall: a unique backbone is recovered only through a matching PSM on its own labelled spectrum. No augmented search or confidence-yield workflow. |
| `denovo_spectra.py` | Native prediction loading, saved alphabet interpretation and explicit cache rebuilding. |
| `binder_by_allele.py`, `nmii.py`, `predictor_envs.py` | Separately installed NetMHCpan/NetMHCIIpan support for retained reference binder membership and motif cores. |
| `motifs.py`, `logo.py`, `panel_style.py` | Paired motif populations, logos, model styling and publication-sized panels. |
| `atomic_io.py` | Atomic table and metadata publication. |

## Native formats and scoring

Decode native IDs with the vocabulary saved for inference, including residue replacement and terminal
semantics. Do not reparse lossy AlphaNovo display strings or force competitors into AlphaNovo's native
alphabet. Canonical sequence/modification/site annotations use the shared chemistry registry.
Unresolved predictions are retained with their denominator treatment, not silently dropped.

Accuracy is the shared PTM-aware Novor mass-matching endpoint against actual reference modifications
and sites. It measures mass equivalence at the configured tolerances, not exact chemical identity or
experimental PTM localization. Unmodified-backbone agreement is diagnostic only.

Reference-backbone recall divides unique correctly recovered reference backbones by unique reference
backbones. Spectrum recall divides matching PSMs by labelled PSMs; spectrum precision divides matching
PSMs by emitted PSMs. Missing/blank predictions are recall misses; invalid emissions are precision
errors. Length bins are defined by the reference, not the predicted peptide.

Motif panels use paired reference/prediction populations. They record exclusions and retained
fractions and remain predictor-conditioned plausibility analyses, not sequencing-correctness metrics.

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
labels. Its source construction is documented in the published dataset; checkpoint-specific training
and selection independence is a separate evidence question.

## Complete-input campaigns

Freeze the previously declared run list before inference. Do not expand it implicitly or infer it
from available predictions. Use a fresh ignored or explicitly approved shared output directory.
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
missing from the HDF. Conversion metadata records declared inputs and selected IDs, not content
checksums; explicitly refresh caches after replacing inputs or changing scoring semantics.

`HLA_CAMPAIGN_CONFIG` maps `hla1_pxd6939` and/or `hla2_pxd6939` to explicit `gt`, `eval_dir`,
`cohort_path` and `pred_dirs` entries for every registered model. Native staging also needs `mgf_dir`
and `native_dirs`. AlphaNovo requires `alphabet_contracts.alphanovo` pointing to its saved alphabet.
Only configured classes participate; missing required entries are errors, not fallback paths.

Run inference and adaptation through `campaign run` so the prediction directory records its supplied
input inventory. The native command must consume `{input_dir}` or `{input_manifest}` and write
`{pred_dir}`. The main benchmark repair coordinators provide the multi-model staging, native selection,
evaluation, binding/core materialization and publication chain.

```bash
uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model \
  "$PREDICTIONS" "$GT" "$EVAL_PREFIX" --cohort-path "$COHORT"
```

For AlphaNovo, also supply `--alphabet-contract "$ALPHABET"`. Every declared run needs a schema-valid
prediction file even when all predictions abstain. Scientific validation checks spectrum/cohort
alignment, complete denominators, reference chemistry, saved alphabets and actual scoring outputs;
ordinary paths/configuration/producers are not execution attestations.
