---
title: "feat: AlphaNovo predictions for Winnow training splits"
type: feat
date: 2026-03-13
---

# AlphaNovo Predictions for Winnow Training Splits

## Overview

Run AlphaNovo inference on the Winnow HuggingFace parquet splits to produce
Winnow-format beam prediction CSVs. These replace the InstaNovo beam CSVs and
enable retraining the Winnow confidence calibration model with AlphaNovo as the
underlying de novo sequencer.

## Problem Statement / Motivation

The Winnow paper ships pre-processed train/val/test splits with InstaNovo beam
predictions. To retrain Winnow with AlphaNovo predictions we need equivalent
beam CSVs. The HF parquets contain the spectral data (mz_array,
intensity_array) but AlphaNovo requires HDF5 input. No converter exists.

## Proposed Solution

1. Re-index InstaNovo beam CSVs from 0-indexed to 1-indexed
2. Write a parquet-to-HDF5 converter
3. Prototype AlphaNovo inference on the smallest subset (herceptin, 616 spectra)
4. Scale to all 9 splits (~1.72M spectra total)
5. Update `compute_beam_features()` to use all available beams

## Data Inventory

### Winnow HF Splits (in `winnow_splits/`)

| Split | Rows | Purpose |
|-------|------|---------|
| general_train.parquet | 357,292 | Winnow training |
| general_val.parquet | 44,406 | Winnow validation |
| general_test.parquet | 44,784 | Winnow test |
| helaqc_labelled.parquet | 17,683 | Held-out eval (HeLa) |
| helaqc_raw_less_train.parquet | 32,263 | Held-out eval (HeLa) |
| celegans_labelled.parquet | 232,156 | Held-out eval (C. elegans) |
| celegans_raw.parquet | 883,187 | Held-out eval (C. elegans) |
| immuno2_labelled.parquet | 7,594 | Held-out eval (Immunopeptidomics) |
| immuno2_raw.parquet | 100,853 | Held-out eval (Immunopeptidomics) |
| **Total** | **1,720,218** | |

### Parquet Schema

```
spectrum_id:      "raw_filename:scan_number" (e.g. "Hela_QC:12345")
sequence:         ground truth peptide (UNIMOD notation)
precursor_charge: int
precursor_mass:   float (neutral mass)
retention_time:   float
mz_array:         list<float> (MS/MS fragment m/z values)
intensity_array:  list<float> (MS/MS fragment intensities)
source_dataset:   str (e.g. "gluc", "helaqc", "snakevenoms")
```

### Source Dataset Distribution (general_train)

| source_dataset | count |
|---------------|-------|
| PXD019483 | 234,189 |
| gluc | 90,529 |
| helaqc | 14,235 |
| sbrodae | 7,271 |
| snakevenoms | 7,018 |
| woundfluids | 2,918 |
| herceptin | 616 |
| immuno | 516 |

## Technical Approach

### Phase 0: Re-index InstaNovo Beam CSVs

**File**: `experiments/new_benchmark/01_data_preparation/reindex_instanovo_beams.py`

The HF InstaNovo beam CSVs use 0-indexed columns (`preds_beam_0` through
`preds_beam_49`). The entire calibration pipeline assumes 1-indexed columns
(`preds_beam_1` through `preds_beam_N`). This must be fixed for fair comparison.

**Transformation** (for each `*_beams.csv` in `winnow_splits/`):

```
preds_beam_0       → preds_beam_1
log_probs_beam_0   → log_probs_beam_1
token_log_probs_0  → token_log_probs_1
preds_beam_1       → preds_beam_2
log_probs_beam_1   → log_probs_beam_2
token_log_probs_1  → token_log_probs_2
...
preds_beam_49      → preds_beam_50
log_probs_beam_49  → log_probs_beam_50
token_log_probs_49 → token_log_probs_50
```

Also rename the top-level columns for consistency:
```
preds              → (keep as-is, already top-1)
log_probs          → (keep as-is, already top-1 log prob)
```

**Affected files** (9 beam CSVs):
- `general_train_beams.csv` (6.9 GB)
- `general_test_beams.csv` (866 MB)
- `general_val_beams.csv` (854 MB)
- `helaqc_labelled_beams.csv` (350 MB)
- `helaqc_raw_less_train_beams.csv` (616 MB)
- `celegans_labelled_beams.csv` (4.4 GB)
- `celegans_raw_beams.csv` (15.7 GB)
- `immuno2_labelled_beams.csv` (108 MB)
- `immuno2_raw_beams.csv` (1.3 GB)

**Implementation**: Read CSV header, rename columns via dict mapping, write back.
For the large files (up to 15.7 GB), use chunked pandas `read_csv` /
`to_csv(mode='a')` to avoid OOM, or use a streaming approach that only
rewrites the header line.

**CLI**:
```bash
uv run python experiments/new_benchmark/01_data_preparation/reindex_instanovo_beams.py \
    --input-dir winnow_splits/ \
    --output-dir winnow_splits/reindexed/
```

**Validation**: After re-indexing, confirm that:
- `log_probs_beam_1` in the re-indexed CSV matches `log_probs_beam_0` in the original
- `log_probs_beam_1` matches the `log_probs` column (both should be top-1)
- Column count: 3 columns per beam × 50 beams = 150 beam columns + metadata columns

### Phase 1: Parquet-to-HDF Converter

**File**: `experiments/new_benchmark/01_data_preparation/convert_parquet_to_hdf.py`

Convert HF parquet files into AlphaNovo-compatible HDF5 (SpecLibFlat format).

**Column mapping**:

| Parquet | HDF | Notes |
|---------|-----|-------|
| `precursor_charge` | `charge` | Direct |
| `precursor_mass` + `precursor_charge` | `precursor_mz` | `(mass + charge * 1.007276467) / charge` |
| `retention_time` | `rt` | Direct |
| — | `rt_norm` | `rt / max(rt)` per file |
| `sequence` | `sequence` | For metric computation during inference |
| — | `mods`, `mod_sites` | Empty strings (AlphaNovo doesn't use these for inference) |
| `len(sequence)` | `nAA` | Computed |
| row index | `spec_idx` | Monotonic integer |
| `mz_array` (flattened) | `fragment_df.mz` | Contiguous array |
| `intensity_array` (flattened) | `fragment_df.intensity` | Contiguous array |
| cumulative lengths | `flat_frag_start_idx`, `flat_frag_stop_idx` | Index pointers |

**spectrum_id preservation**:
- Parse `spectrum_id` as `"raw_name:scan_number"`
- Store `raw_name` as `source_file` column in HDF `precursor_df`
- Store `scan_number` as `scan_id` column in HDF `precursor_df`
- `build_spectrum_id_mapping()` in `scripts/inference.py` will reconstruct `"raw_name:scan_number"` from these

**Chunking strategy**:
- For `general_train/val/test`: split by `source_dataset` column → one HDF per source dataset
- For single-dataset splits (`celegans_raw`, `immuno2_raw`, etc.): chunk by row count (~50K spectra per HDF)
- This keeps individual HDF files under the 2-hour SLURM job limit

**CLI** (typer):
```bash
uv run python experiments/new_benchmark/01_data_preparation/convert_parquet_to_hdf.py \
    --parquet winnow_splits/general_train.parquet \
    --output-dir winnow_splits/hdf/general_train/ \
    --split-by-dataset      # or --chunk-size 50000
```

### Phase 2: Prototype (herceptin, 616 spectra)

1. Convert herceptin subset from `general_train.parquet` to a single HDF:
   ```bash
   uv run python .../convert_parquet_to_hdf.py \
       --parquet winnow_splits/general_train.parquet \
       --output-dir winnow_splits/hdf/prototype/ \
       --filter-dataset herceptin
   ```

2. Run AlphaNovo inference on compute node (interactive):
   ```bash
   srun --partition=rtx5000 --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=01:00:00 --pty bash
   uv run python scripts/inference.py \
       inference.model.checkpoint=/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/rope_best_1_3_26/model-epoch09-step036770-peprecall0.3287.ckpt \
       inference.peak_path=winnow_splits/hdf/prototype/ \
       inference.output_path=winnow_splits/predictions/prototype/ \
       inference.save_winnow=true \
       inference.save_speclib=false \
       model.dim_model=512 \
       model.n_beams=50 \
       model.num_return_sequences=50 \
       model.prediction_method=constrained \
       model.use_constraints=true \
       logs.wandb.enable=false
   ```

3. Validate output:
   - Check spectrum_id round-trip: parquet spectrum_id == winnow CSV spectrum_id
   - Check column presence: `preds`, `log_probs_beam_1..50`, `confidence`, `precursor_mz`, `precursor_charge`
   - Check row count: 616 rows in output
   - Spot-check predictions look reasonable (not all empty/identical)

### Phase 3: Full Inference

**Conversion**: Convert all 9 parquet splits to HDF.

**SLURM submission**: Adapt `submit_alphanovo_parallel_winnow.py` or write a new
`submit_alphanovo_winnow_splits.py` that:
- Iterates over all HDF files in `winnow_splits/hdf/<split>/`
- Submits one GPU job per HDF file
- Writes output to `winnow_splits/predictions/<split>/`
- Uses `--skip-existing` to allow resumption

**Estimated compute**: 50 beams is ~10x slower than 5 beams. With constrained
decoding, expect ~1.2K spectra per 2h GPU job → ~1,430 GPU-jobs total.
With 20 concurrent jobs on rtx5000, wall-clock time ~6 days. Consider
increasing `--time` to 8h to reduce job count to ~360.

**Post-processing**: Merge per-HDF winnow CSVs into per-split CSVs:
```
winnow_splits/predictions/general_train_winnow.csv    (357K rows)
winnow_splits/predictions/general_val_winnow.csv      (44K rows)
winnow_splits/predictions/general_test_winnow.csv     (44K rows)
...
```

## Key Differences from InstaNovo Beam CSVs

| Aspect | InstaNovo (HF) | AlphaNovo (ours) |
|--------|----------------|------------------|
| Beam count | 50 (beam_0..beam_49) | 50 (beam_1..beam_50) |
| Beam indexing | 0-indexed | 1-indexed |
| Confidence | `exp(log_probs_beam_0)` | `exp(log_probs_beam_1)` |
| Extra columns | — | `group`, `delta_mass_ppm`, `margin`, `entropy` |
| Decoding | Unconstrained | Constrained (mass matching) |

### Phase 4: Update `compute_beam_features()` for dynamic beam count

`common.py:470` currently hardcodes beams 1-5:
```python
beam_log_cols = [f"log_probs_beam_{i}" for i in range(1, 6)]
```

Update to dynamically detect all available `log_probs_beam_*` columns:
```python
import re
beam_log_cols = sorted(
    [c for c in df.columns if re.match(r"log_probs_beam_\d+$", c)],
    key=lambda c: int(c.split("_")[-1]),
)
```

After Phase 0 re-indexing, both InstaNovo and AlphaNovo will have 1-indexed
beams. `beam_log_cols[0]` is always the top prediction (`log_probs_beam_1`).

Feature computation remains the same:
- `confidence` = `exp(log_probs_beam_1)` — top beam (unchanged)
- `margin` = `prob(beam_1) - prob(beam_2)` — top vs second (unchanged)
- `median_margin` = `prob(beam_1) - median(beam_2..beam_N)` — now uses all
  available beams instead of just 2-5, giving a more robust signal

Also update the chimeric scoring column references in `score_prosit.py:317` and
`convert_to_ptcm.py:184` which read `preds_beam_2`. After re-indexing, this
correctly refers to the second-best prediction for both models.

## Acceptance Criteria

- [x] InstaNovo beam CSVs re-indexed: `log_probs_beam_1` == original `log_probs_beam_0` == `log_probs` (top-1)
- [x] `convert_parquet_to_hdf.py` converts any Winnow parquet to valid AlphaNovo HDF5
- [ ] Prototype: 616 herceptin spectra → HDF → AlphaNovo inference (50 beams) → winnow CSV with correct spectrum_ids
- [ ] All 9 parquet splits have corresponding winnow CSVs with AlphaNovo predictions (50 beams, 1-indexed)
- [ ] Row counts match between parquet inputs and CSV outputs (minus any skipped spectra)
- [ ] spectrum_id format preserved: `"raw_name:scan_number"` round-trips correctly
- [x] `compute_beam_features()` dynamically detects beam columns (works with both 5 and 50 beams)
- [x] Both IN and AN beam CSVs use consistent 1-indexed format before entering the calibration pipeline

## Dependencies & Risks

**Dependencies**:
- AlphaNovo checkpoint: `rope_best_1_3_26/model-epoch09-step036770-peprecall0.3287.ckpt`
- GPU partition availability (rtx5000) for inference jobs
- `alphabase` library for SpecLibFlat HDF5 writing

**Risks**:
- **precursor_mz precision**: Must use `PROTON_MASS = 1.007276467` (same as `common.py`) to avoid mass constraint violations during constrained beam search
- **Large splits may timeout**: `celegans_raw` has 883K spectra. With 50K chunks, that's ~18 HDF files × 2h = manageable with parallelism
- **Empty/malformed spectra**: Parquet may contain spectra with empty mz arrays or zero charge. Converter should skip these with warnings
- **nAA computation from UNIMOD sequences**: The parquet `sequence` column contains UNIMOD annotations (e.g. `C[UNIMOD:4]`). `nAA` must count amino acids only, not modification tags. However, this field is not critical for inference (only for logging)

## References

- `scripts/inference.py` — AlphaNovo inference entry point, `build_spectrum_id_mapping()`
- `alphanovo/model/outputs.py:358` — `to_winnow_df()` output format
- `alphanovo/dataset/spectra_utils.py` — HDF loading and column requirements
- `experiments/new_benchmark/02_model_inference/submit_alphanovo_parallel_winnow.py` — existing SLURM submission
- `experiments/new_benchmark/03_calibration/calibrate.py` — downstream consumer of winnow CSVs
- `experiments/new_benchmark/03_calibration/common.py` — `PROTON_MASS`, `DATA_ROOT`
- `scripts/preprocessing/convert_hdf_arrow.py` — existing arrow↔HDF converter (reference for format)
