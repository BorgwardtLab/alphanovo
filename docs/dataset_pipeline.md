# Canonical dataset build

The production corpus is built into a version root `$V` without deleting intermediate artifacts:

```text
$V/
├── _build/
│   ├── gathered/
│   ├── capped/
│   ├── resharded/
│   ├── observed_noise/
│   └── peptdeep/
│       ├── tto_lib.hdf
│       ├── context.json
│       ├── dropout_table.csv
│       └── stage summaries and logs
├── train/
└── validation/
    └── <species>/
```

## Stage order

1. `filter_annotate_split.py` gathers aligned precursor and fragment fields and applies the raw-file validation split.
2. `cap_psm_per_group.py` caps redundant modified-sequence/charge groups.
3. `reshard.py` globally shuffles the capped train split into balanced shards.
4. `build_observed_noise_dataset.py` tops non-K/R groups below five total PSMs up to exactly five using matched observed noise.
5. `build_tto_speclib.py` samples the annotated library used only for offline PeptDeep test-time optimization.
6. `run_tto.py` learns `project/partition/raw_name` context vectors for PeptDeep prediction.
7. `calibrate_dropout.py` samples real non-K/R spectra, predicts with those contexts, and fits the complete loss-aware dropout table.
8. `build_backbone_dataset.py` replaces synthetic backbones with context-conditioned PeptDeep predictions and writes the final root `train` split.
9. `filter_validation_arrow.py` removes normalized peptide leakage, assigns globally unique evaluation IDs, and writes species validation splits.

A 10% holdout selects evaluation raw files; bootstrap target 5 is a separate operation that makes underrepresented non-K/R modified-sequence/charge groups contain five total PSMs.

## Commands

Run from the repository root. Hardware options such as worker counts, caches, scratch paths, and shard counts may be added for the target machine.

```bash
uv run python scripts/preprocessing/filter_annotate_split.py \
  --input-root "$SOURCE" \
  --output-root "$V/_build/gathered" \
  --validation-hdf-dir "$VALIDATION_HDF"

uv run python scripts/preprocessing/cap_psm_per_group.py \
  --input "$V/_build/gathered" \
  --output "$V/_build/capped"

uv run python scripts/preprocessing/reshard.py \
  --input "$V/_build/capped" \
  --output "$V/_build/resharded"

uv run python scripts/preprocessing/build_observed_noise_dataset.py \
  --input "$V/_build/resharded" \
  --output "$V/_build/observed_noise"

uv run python scripts/preprocessing/peptdeep/build_tto_speclib.py \
  --input-root "$SOURCE" \
  --output "$V/_build/peptdeep/tto_lib.hdf"

uv run --script scripts/preprocessing/peptdeep/run_tto.py \
  --tto-speclib "$V/_build/peptdeep/tto_lib.hdf" \
  --model-dir "$PEPTDEEP_MODELS" \
  --output "$V/_build/peptdeep/context.json"

uv run --script scripts/preprocessing/peptdeep/calibrate_dropout.py \
  --train-dir "$V/_build/observed_noise/train" \
  --model-root "$PEPTDEEP_MODELS" \
  --context-path "$V/_build/peptdeep/context.json" \
  --output "$V/_build/peptdeep/dropout_table.csv"

uv run --script scripts/preprocessing/peptdeep/build_backbone_dataset.py \
  --input-root "$V/_build/observed_noise" \
  --model-root "$PEPTDEEP_MODELS" \
  --context-path "$V/_build/peptdeep/context.json" \
  --dropout-table "$V/_build/peptdeep/dropout_table.csv" \
  --output-root "$V"

uv run python scripts/preprocessing/filter_validation_arrow.py \
  --train-dir "$V/train" \
  --validation-dir "$V/_build/gathered/validation" \
  --output-dir "$V/validation" \
  --by-species
```

TTO contexts are offline PeptDeep inputs, not AlphaNovo training inputs. AlphaNovo context conditioning remains disabled.

## Validation

Before using a rebuilt corpus, verify that validation has zero overlap with every training corpus after trimming, uppercasing, and I/L normalization; validation `spec_idx` values are globally unique across species; the dropout table contains every required fragment-type/intensity-bin pair with finite probabilities; final row count equals observed rows plus planned synthetic copies; and sampled spectra preserve aligned, sorted peak and audit arrays.

Stage logs live in each stage directory. Observed-noise writes `observed_noise_summary.json`; calibration writes `dropout_table_summary.json`; backbone replacement writes `_build/peptdeep/build_backbone_summary.json`; validation writes `validation/filter_summary.json`. Dataset metadata beside each materialized split records row counts.
