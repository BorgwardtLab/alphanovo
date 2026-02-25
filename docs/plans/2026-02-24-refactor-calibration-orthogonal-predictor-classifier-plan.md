---
title: "Refactor calibration pipeline: orthogonal predictor × classifier axes"
type: refactor
date: 2026-02-24
---

# Refactor calibration pipeline: orthogonal predictor × classifier axes

## Overview

Decouple the calibration pipeline into two independent axes — **spectrum predictor** (Prosit vs PeptDeep PTCM) and **classifier** (Winnow MLP vs TabPFN) — creating a full 2×2 strategy matrix with a unified 14-feature set across all combinations.

## Problem Statement

The current architecture conflates predictor and classifier into three hardcoded strategy directories:

| | MLP (Winnow) | TabPFN |
|---|---|---|
| **Prosit** | `winnow_prosit/` (14 features) | *missing* |
| **PTCM** | `winnow_ptcm/` (10 features) | `tabpfn_ptcm/` (10 features) |

Problems:
1. **Missing combination**: No TabPFN + Prosit strategy exists
2. **Feature asymmetry**: PTCM paths lack chimeric (beam-2) and iRT features (10 vs 14)
3. **Code duplication**: ~80% identical logic across 3 `calibrate.py` files, ~90% across 3 `submit_calibration.py` files, duplicated merge/column-resolution code in scoring scripts
4. **Naming confusion**: Prosit scoring output lives in `winnow_prosit_{model}/` but is classifier-independent; PTCM scoring lives in `ptcm_{model}/` (no classifier prefix)

## Proposed Solution

### Target Architecture

```
03_calibration/
  common.py                 # Shared utilities (expanded)
  scoring/                  # Predictor backends (classifier-independent)
    score_prosit.py         # Koina MS2 + chimeric (as-is, moved)
    score_irt.py            # iRT scoring — generalized for Prosit + PTCM
    score_ptcm.py           # PTCM predict + score + chimeric (extended)
    convert_to_ptcm.py      # Alphabase HDF conversion (extended for beam-2)
  calibrate.py              # Unified: --predictor {prosit,ptcm} --classifier {mlp,tabpfn}
  submit_scoring.py         # Unified SLURM submission for scoring
  submit_calibration.py     # Unified SLURM submission for calibration
  infrastructure/           # Koina server lifecycle
    boot_koina.py
    setup_koina.sh
    submit_koina_server.sh
```

### Target 2×2 Matrix

| | MLP (Winnow) | TabPFN |
|---|---|---|
| **Prosit** | `winnow_prosit_{model}/` | `tabpfn_prosit_{model}/` |
| **PTCM** | `winnow_ptcm_{model}/` | `tabpfn_ptcm_{model}/` |

All 4 use the same 14 features. Scoring outputs are in predictor-specific directories:
- `prosit_scored_{model}/all_scored.csv` — consumed by both `winnow_prosit` and `tabpfn_prosit`
- `ptcm_scored_{model}/all_scored.csv` — consumed by both `winnow_ptcm` and `tabpfn_ptcm`

### Unified Feature Set (14 features)

These 14 features are produced by every predictor, using predictor-agnostic column names:

| # | Feature | Source | Description |
|---|---------|--------|-------------|
| 1 | `confidence` | De novo model | Raw model confidence |
| 2 | `delta_mass_ppm` | Preprocessing | Precursor mass error |
| 3 | `ion_match_rate` | Predictor (top-1) | Fraction of predicted fragment ions matched |
| 4 | `intensity_fraction` | Predictor (top-1) | Fraction of experimental intensity explained |
| 5 | `spectral_angle` | Predictor (top-1) | Normalized spectral angle (0-1) |
| 6 | `is_missing_spectral` | Predictor | Top-1 validity flag |
| 7 | `chimeric_ion_match_rate` | Predictor (beam-2) | Chimeric ion match rate |
| 8 | `chimeric_intensity_fraction` | Predictor (beam-2) | Chimeric intensity fraction |
| 9 | `is_missing_chimeric` | Predictor | Beam-2 validity flag |
| 10 | `irt_error` | iRT backend | Abs RT prediction error |
| 11 | `is_missing_irt` | iRT backend | iRT validity flag |
| 12 | `margin` | Beam features | Top beam prob − 2nd best |
| 13 | `median_margin` | Beam features | Top beam prob − median(beams 2-5) |
| 14 | `entropy` | Beam features | Shannon entropy of beam probs |

> **Note**: `z_score` is dropped — it is redundant with `margin` and `entropy` (all derived from 5 beam probabilities). Reducing from 15 to 14 features. If preliminary experiments show `z_score` adds value, add it back.

> **Column naming**: Predictor-agnostic names (e.g. `ion_match_rate` not `ptcm_ion_match_rate`). The predictor identity is encoded in the directory path, not the column name. This enables a single `FEATURE_COLUMNS` list in `calibrate.py`.

## Technical Approach

### Phase 1: Add chimeric scoring to PTCM path

The Prosit path scores beam-2 cheaply (one extra Koina API call). PTCM requires a full convert → predict → score cycle for beam-2.

**Implementation approach**: Separate HDF files per beam.

#### 1a. Extend `convert_to_ptcm.py`

`experiments/new_benchmark/03_calibration/winnow_ptcm/convert_to_ptcm.py`

- [x] Add `--beam` flag: `top1` (default, current behavior) or `beam2`
- [x] When `--beam beam2`: read `preds_beam_2` column instead of `preds`, apply same cleaning/validation, write `ptcm_input_{file_idx}_beam2.hdf` and `valid_mask_{file_idx}_beam2.npy`
- [x] Handle missing beam-2 gracefully: if `preds_beam_2` not in columns or identical to top-1, mark all as invalid in the mask

#### 1b. Extend `score_ptcm.py`

`experiments/new_benchmark/03_calibration/winnow_ptcm/score_ptcm.py`

- [x] `predict` subcommand: add `--beam` flag to select input/output HDF naming (`ptcm_input_{idx}.hdf` vs `ptcm_input_{idx}_beam2.hdf`, `predicted_{idx}.hdf` vs `predicted_{idx}_beam2.hdf`)
- [x] `score` subcommand: add `--include-chimeric` flag. When set, also load `predicted_{idx}_beam2.hdf` and `valid_mask_{idx}_beam2.npy`, compute chimeric features (`chimeric_ion_match_rate`, `chimeric_intensity_fraction`, `is_missing_chimeric`) alongside top-1 features
- [x] `score` subcommand: extract `rt_norm` from the predicted HDF's `precursor_df` and add it to the output CSV as `predicted_rt` (for iRT scoring in Phase 2)
- [x] `merge` subcommand: no changes needed (already generic)

#### 1c. Extend `submit_scoring.py` for PTCM

`experiments/new_benchmark/03_calibration/winnow_ptcm/submit_scoring.py`

- [x] Add beam-2 conversion jobs: `Convert_beam2[N]` parallel to `Convert_top1[N]`
- [x] Add beam-2 prediction jobs: `Predict_beam2[N]` dependent on `Convert_beam2[N]`
- [x] Score jobs depend on both `Predict_top1[N]` and `Predict_beam2[N]`, called with `--include-chimeric`

Updated PTCM SLURM chain:
```
Convert_top1[N] ──→ Predict_top1[N] ──┐
                                       ├──→ Score[N] (--include-chimeric) ──→ Merge
Convert_beam2[N] ──→ Predict_beam2[N] ─┘
```

### Phase 2: Add iRT scoring for PTCM path

PTCM already predicts `rt_norm` (requested at `score_ptcm.py:131`). The iRT error logic is predictor-agnostic — it maps observed RT → predicted RT via an MLP regressor and computes the absolute error.

#### 2a. Extract `rt_norm_pred` in PTCM scoring step

`experiments/new_benchmark/03_calibration/winnow_ptcm/score_ptcm.py`

The PTCM predict step already saves `rt_norm_pred` to the predicted HDF (confirmed: `requested_properties=["rt_norm", "ms2"]` at line 131, and the `PredictionAggregator` stores it as `precursor_df["rt_norm_pred"]`). The `score` subcommand just needs to also read and pass through this column.

- [x] In the `score` subcommand, read `rt_norm_pred` from `predicted_hdf["library"]["precursor_df"]["rt_norm_pred"]`
- [x] Map back to original prediction indices via `valid_mask` (same as other features)
- [x] Write `predicted_rt` column to the scored CSV (NaN for invalid/missing predictions)

#### 2b. Generalize `score_irt.py`

`experiments/new_benchmark/03_calibration/winnow_prosit/score_irt.py`

- [x] Add `--predictor {prosit,ptcm}` flag
- [x] Prosit mode (current): call `Prosit_2019_irt` via Koina → get predicted iRT values
- [x] PTCM mode (new): read `predicted_rt` column from `all_scored.csv` (already written by Phase 2a)
- [x] Rest of pipeline is identical: train MLP regressor on top-10% confident predictions, compute `|MLP(observed_RT) - predicted_RT|`, write `irt_error` and `is_missing_irt` columns

> **Scale difference**: Prosit iRT is on the Biognosys iRT kit scale. PTCM `rt_norm_pred` is 0-1 normalized. The MLP regressor learns the mapping in either case, so the absolute error magnitude differs but the **ordinal ranking** (which is what the calibrator cares about) is preserved. No normalization needed.

#### 2c. Add iRT to PTCM SLURM chain

Updated PTCM chain:
```
Convert_top1[N] ──→ Predict_top1[N] ──┐
                                       ├──→ Score[N] ──→ Merge ──→ iRT
Convert_beam2[N] ──→ Predict_beam2[N] ─┘
```

### Phase 3: Normalize scoring output columns

Both predictors should write the same column names so a single `calibrate.py` works.

#### 3a. Prosit scoring output normalization

`experiments/new_benchmark/03_calibration/winnow_prosit/score_prosit.py`

- [x] Rename output columns:
  - `ion_matches` → `ion_match_rate`
  - `ion_match_intensity` → `intensity_fraction`
  - `spectral_angle` (already correct)
  - `is_missing_prosit_features` → `is_missing_spectral`
  - `chimeric_ion_matches` → `chimeric_ion_match_rate`
  - `chimeric_ion_match_intensity` → `chimeric_intensity_fraction`
  - `is_missing_chimeric_features` → `is_missing_chimeric`
- [x] Move scoring output from `winnow_prosit_{model}/` to `prosit_scored_{model}/`

#### 3b. PTCM scoring output normalization

`experiments/new_benchmark/03_calibration/winnow_ptcm/score_ptcm.py`

- [x] Rename output columns:
  - `ptcm_ion_match_rate` → `ion_match_rate`
  - `ptcm_intensity_fraction` → `intensity_fraction`
  - `ptcm_spectral_angle` → `spectral_angle`
  - `is_missing_ptcm_features` → `is_missing_spectral`
  - (New chimeric columns already use the correct names from Phase 1b)
- [x] Move scoring output from `ptcm_{model}/` to `ptcm_scored_{model}/`

#### 3c. iRT output normalization

- [x] Prosit iRT: rename `is_missing_irt_error` → `is_missing_irt`
- [x] PTCM iRT: use same column names (`irt_error`, `is_missing_irt`)

### Phase 4: Unified calibration

#### 4a. Single `calibrate.py`

`experiments/new_benchmark/03_calibration/calibrate.py`

- [x] CLI: `--predictor {prosit,ptcm} --classifier {mlp,tabpfn} --model {alphanovo,instanovo} --dataset monodelphis`
- [x] Load scored CSV from `{predictor}_scored_{model}/all_scored.csv` (after iRT appended)
- [x] Compute beam features via `compute_beam_features(df)`
- [x] Load FASTA labels via `load_fasta_labels()`
- [x] Compute `is_missing_spectral` if not already present (for PTCM backward compat: `spectral_angle == 0`)
- [x] Build feature matrix with single `FEATURE_COLUMNS` list (14 features)
- [x] Call `train_winnow_mlp()` or `train_tabpfn()` based on `--classifier`
- [x] Save to `{classifier}_{predictor}_{model}/all_calibrated.csv`
- [x] Output column: `{classifier}_{predictor}_calibrated` (e.g. `winnow_prosit_calibrated`, `tabpfn_prosit_calibrated`)

```python
# experiments/new_benchmark/03_calibration/calibrate.py

FEATURE_COLUMNS = [
    "confidence",
    "delta_mass_ppm",
    "ion_match_rate",
    "intensity_fraction",
    "spectral_angle",
    "is_missing_spectral",
    "chimeric_ion_match_rate",
    "chimeric_intensity_fraction",
    "is_missing_chimeric",
    "irt_error",
    "is_missing_irt",
    "margin",
    "median_margin",
    "entropy",
]
```

#### 4b. Single `submit_calibration.py`

`experiments/new_benchmark/03_calibration/submit_calibration.py`

- [x] CLI: `--predictor {prosit,ptcm} --classifier {mlp,tabpfn} --model {alphanovo,instanovo} --dataset monodelphis --dependency <job_id>`
- [x] Select partition: `PARTITION_CPU` for MLP, `PARTITION_GPU` for TabPFN
- [x] Check prerequisite: `{predictor}_scored_{model}/all_scored.csv` must exist (or depend on scoring job)
- [x] Check prerequisite: FASTA mapping cache must exist

### Phase 5: Update analysis pipeline

#### 5a. Strategy registry

`experiments/new_benchmark/05_analysis/common.py`

- [x] Add `tabpfn_prosit` to `STRATEGIES`, `STRATEGY_LABELS`, `STRATEGY_COLORS`, `STRATEGY_LINESTYLES`
- [x] Update output column mapping:
  ```python
  STRATEGIES = {
      "winnow_prosit": "winnow_prosit_calibrated",
      "winnow_ptcm": "winnow_ptcm_calibrated",
      "tabpfn_prosit": "tabpfn_prosit_calibrated",
      "tabpfn_ptcm": "tabpfn_ptcm_calibrated",
  }
  ```

#### 5b. Update `_load_model_data`

- [x] Update path pattern: `{classifier}_{predictor}_{model}/all_calibrated.csv` (already matches current convention)

### Phase 6: Update pipeline orchestrator

`experiments/new_benchmark/run_full_pipeline.py`

- [x] Replace per-strategy commands with parameterized interface:
  ```
  run_full_pipeline.py score --predictor prosit --model alphanovo --dataset monodelphis
  run_full_pipeline.py score --predictor ptcm --model alphanovo --dataset monodelphis
  run_full_pipeline.py calibrate --predictor prosit --classifier mlp --model alphanovo
  run_full_pipeline.py calibrate --predictor prosit --classifier tabpfn --model alphanovo
  run_full_pipeline.py run-all --dataset monodelphis  # all 4×2 combinations
  ```
- [x] `run-all` command: submit scoring for both predictors, then all 4 calibrations, then analysis

### Phase 7: Cleanup

- [x] Delete `winnow_prosit/calibrate.py`, `winnow_ptcm/calibrate.py`, `tabpfn_ptcm/calibrate.py`
- [x] Delete `winnow_prosit/submit_calibration.py`, `winnow_ptcm/submit_calibration.py`, `tabpfn_ptcm/submit_calibration.py`
- [x] ~~Move scoring scripts from strategy dirs to `scoring/` subdirectory~~ — kept in `winnow_prosit/` and `winnow_ptcm/` (simpler, no benefit to moving)
- [x] ~~Move Koina scripts to `infrastructure/`~~ — kept in `winnow_prosit/` (co-located with the scripts that use them)

## Acceptance Criteria

### Functional

- [ ] All 4 strategy combinations produce `all_calibrated.csv` for both AlphaNovo and InstaNovo on the monodelphis dataset
- [ ] Chimeric features are non-zero for spectra with valid beam-2 predictions (both predictors, both models)
- [ ] iRT error is computed for both Prosit and PTCM paths
- [ ] Analysis pipeline discovers and plots all 4 strategies
- [ ] Single `calibrate.py` works for all 4 combinations

### Quality

- [ ] No duplicated calibration logic across files
- [ ] Feature column names are predictor-agnostic
- [ ] Scoring outputs and calibration outputs are in separate directories
- [ ] Submit scripts correctly select CPU for MLP, GPU for TabPFN

## Dependencies & Risks

### Dependencies

- Koina server must be running for any Prosit scoring
- PTCM venv with GPU required for PTCM predict steps
- FASTA mapping must run before calibration

### Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| PTCM chimeric doubles GPU time | 2× GPU cost for PTCM scoring | Accept for now; beam-2 prediction is a small fraction of total pipeline time |
| `rt_norm_pred` not in predicted HDF | iRT for PTCM fails | **Confirmed**: PTCM's `PredictionAggregator` stores `rt_norm_pred` in `precursor_df`. Model genuinely predicts RT via a dedicated `per_precursor_head`. Verify empirically by re-running predict on 1 file and inspecting HDF |
| Feature renaming breaks existing scored CSVs | Must re-run scoring | Acceptable: experimental code, no backwards compat needed |
| Column name mapping errors | Silent data corruption | Add assertion in `calibrate.py`: verify all 14 columns present and finite |

## Verification Plan

After implementation, re-run the full pipeline on monodelphis:

1. Score Prosit (AlphaNovo + InstaNovo) — verify chimeric columns non-zero
2. Score PTCM (AlphaNovo + InstaNovo) — verify chimeric + iRT columns present
3. Calibrate all 4 × 2 = 8 combinations — verify `all_calibrated.csv` produced
4. Run analysis — verify all 4 strategies appear in figures/tables
5. Spot-check: Prosit features from old pipeline vs new should be numerically identical (modulo column renames)

## References

- Current scoring: `experiments/new_benchmark/03_calibration/winnow_prosit/score_prosit.py`
- Current PTCM: `experiments/new_benchmark/03_calibration/winnow_ptcm/score_ptcm.py`
- iRT scoring: `experiments/new_benchmark/03_calibration/winnow_prosit/score_irt.py`
- Shared utilities: `experiments/new_benchmark/03_calibration/common.py`
- Analysis registry: `experiments/new_benchmark/05_analysis/common.py:49-71`
- Existing plan (bug fixes): `docs/plans/2026-02-24-fix-instanovo-calibration-feature-pipeline-plan.md`
