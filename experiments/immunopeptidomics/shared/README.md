# Shared PXD006939 workflow

[Reference construction and search settings](../../../docs/pxd006939_dataset.md)
apply to both HLA classes. [Evaluation methods](../../../docs/benchmark_methodology.md)
define PTM-aware scoring, backbone recovery and paired motif populations.

## Modules

| Module | Role |
|---|---|
| `PXD006939/build_gt.py`, `deleak.py` | Reference construction, full/heldout variants and dataset registry. |
| `campaign.py`, `input_evidence.py` | Declared cohorts and input coverage. |
| `external_to_predictions.py`, `denovo_spectra.py` | Saved-output normalization, alphabet interpretation and cache refresh. |
| `novor.py`, `eval_model.py`, `search_recovery.py` | Same-spectrum mass metrics and unique-backbone recovery. |
| `binder_by_allele.py`, `nmii.py`, `predictor_envs.py` | Licensed binding predictors and core annotation. |
| `motifs.py`, `logo.py`, `panel_style.py` | Paired motif populations and figure styling. |

## Select inputs

Declare runs before inference, independently of prediction availability:

```bash
uv run python -m experiments.immunopeptidomics.shared.campaign freeze-cohort \
  --gt "$GT" --runs "$RUNS" --output "$OUTPUT_ROOT/input_cohort.json"
```

`HLA_CAMPAIGN_CONFIG` selects explicit `hla1_pxd6939` and/or `hla2_pxd6939`
entries with `gt`, `eval_dir`, `cohort_path`, `pred_dirs` and `inference_inputs`.
The cohort contains `reference.path` and `runs`. `inference_inputs` maps each
model to its supplied MGF/HDF files; include every reference-labelled spectrum.
AlphaNovo also requires `alphabet_contracts.alphanovo` for its saved IDs.

Observed-MGF export, native baseline task preparation and execution live in the
[private HLA workflow](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/hla).
Use configured paths for current inputs and outputs.

## Evaluate saved predictions

```bash
uv run python -m experiments.immunopeptidomics.shared.eval_model \
  "$PREDICTIONS" "$GT" "$EVAL_PREFIX" --cohort-path "$COHORT"
```

For AlphaNovo, add `--alphabet-contract "$ALPHABET"`. Every declared run needs a
schema-valid prediction file, including runs where every prediction abstains.
Scoring validates reference chemistry, spectrum alignment, run coverage and
alphabet semantics. Refresh normalized prediction caches explicitly after input
or adapter changes.
