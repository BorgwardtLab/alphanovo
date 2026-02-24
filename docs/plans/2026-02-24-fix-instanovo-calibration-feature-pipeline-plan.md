---
title: "fix: Calibration Feature Pipeline for Comparable Winnow Scoring"
type: fix
date: 2026-02-24
---

# fix: Calibration Feature Pipeline for Comparable Winnow Scoring

## Overview

The calibration pipeline has bugs in `compute_beam_features()` that affect **both** models, plus InstaNovo-specific issues with `delta_mass_ppm` and model mixing. For InstaNovo, beam features are meaningless (mixing two incompatible models), `delta_mass_ppm` is broken (mean 20,360 ppm), and calibration quality is poor. For AlphaNovo, `z_score` double-counts beam_1 and `margin`/`median_margin` use inconsistent spaces. This plan fixes `compute_beam_features()` for both models and adds an InstaNovo preprocessing step.

## Problem Statement

### Bugs affecting BOTH models (`compute_beam_features()`)

#### Bug A: `z_score` double-counts beam_1

`compute_beam_features()` in `03_calibration/common.py:383-405` builds:

```python
all_probs = np.column_stack([top_probs, beam_probs])  # shape (N, 6)
z_score = (top_probs - mean(all_probs)) / std(all_probs)
```

For AlphaNovo, `log_probs == log_probs_beam_1` (identical — see `outputs.py:338-342`), so `all_probs` has 6 columns where beam_1 appears **twice**: `[exp(beam_1), exp(beam_1), exp(beam_2), ..., exp(beam_5)]`. This biases the mean upward and the z_score downward.

#### Bug B: `margin` is 0 without pre-computed `beam_margin`

Line 388: `margin = top_probs - beam_probs[:, 0]` = `exp(log_probs) - exp(log_probs_beam_1)`.

For AlphaNovo, these are identical, giving **margin = 0 always**. This is currently masked by the `if "margin" not in df.columns:` guard — AlphaNovo pre-computes `beam_margin` at inference time (`outputs.py:449`). But the fallback path is broken.

#### Bug C: Inconsistent feature spaces

- `margin`: pre-computed at inference time in **log-prob space** (from `beam_margin = log_prob(top1) - log_prob(top2)`)
- `median_margin`: computed by `compute_beam_features()` in **probability space** (`exp(log_probs) - median(exp(beams))`)
- `z_score`: probability space with double-counting

The MLP can learn different scales, but this is fragile and makes features harder to interpret/compare.

### Bugs specific to InstaNovo

#### Bug 1: Beam features mix two incompatible models

`compute_beam_features()` in `03_calibration/common.py:352-407` computes:

```
margin = exp(log_probs) - exp(log_probs_beam_1)
```

For InstaNovo:
- `log_probs` comes from **InstaNovo+** (refined model, mean **-0.84**)
- `log_probs_beam_{1..5}` come from **raw InstaNovo** (mean **-10.5 to -15.6**)

These are different models with incomparable log-probability scales. Result: `margin ~ confidence` (always dominates), `entropy ~ constant`, `z_score ~ confidence`. The beam features add no information.

#### Bug 2: `delta_mass_ppm` is broken

- InstaNovo: mean **20,360 ppm** (effectively random)
- AlphaNovo: mean **~0.0 ppm** (constrained decoding)

The current InstaNovo pipeline either computes mass from the wrong sequence, or InstaNovo+ does not respect precursor mass constraints.

#### Bug 3: PTCM spectral features are weaker

46% zero spectral angle for InstaNovo predictions. Likely a downstream effect of sending incorrect sequences (from the wrong model stage) to PTCM for spectrum prediction. Expected to partially resolve when `preds` consistently uses the InstaNovo+ refined sequence.

### Bugs in Prosit scoring (affecting both models)

#### Bug D: Chimeric features use wrong beam candidate (`score_prosit.py:342-346`)

```python
# Beam-2 sequence (preds_beam_1 is the 2nd best candidate in winnow format)
has_beam2 = "preds_beam_1" in df.columns
if has_beam2:
    beam2_seqs = [clean_sequence(s) for s in df["preds_beam_1"].tolist()]
```

The comment is **wrong**. `preds_beam_1` is the **top** prediction (beam_idx=0), not the 2nd best. From `outputs.py:349-361`, beam columns are 1-indexed: `preds_beam_1` = beam 0 = top prediction, `preds_beam_2` = beam 1 = second-best.

The chimeric candidate should be `preds_beam_2`.

**Impact on AlphaNovo**: Since `preds_beam_1 == preds`, the code hits `beam2_seqs[i] == top1_seqs[i]` (line 359), marking `is_missing_chimeric_features = True` for **every single row**. Three of the 14 Prosit features (`chimeric_ion_matches`, `chimeric_ion_match_intensity`, `is_missing_chimeric_features`) are completely wasted -- always 0/True.

**Impact on InstaNovo**: `preds_beam_1` differs from `preds` (different model), so the chimeric check passes, but it scores the **best** raw beam instead of the 2nd best. Wrong semantic -- chimeric features should test whether a co-eluting peptide explains remaining signal.

#### Bug E: Prosit/iRT scoring hardcode "alphanovo" output paths

`score_prosit.py:273`:
```python
output_dir = paths.root / "winnow_prosit_alphanovo"  # hardcoded!
```

`score_irt.py:282`:
```python
scored_csv = paths.root / "winnow_prosit_alphanovo" / "all_scored.csv"  # hardcoded!
```

But `winnow_prosit/calibrate.py:85` expects `winnow_prosit_{model}`:
```python
scored_dir = paths.root / f"winnow_prosit_{model}"
```

Running InstaNovo through the Prosit pipeline requires explicit `--output-dir` overrides everywhere. These defaults should be parameterized by `--model`.

#### Bug F: No per-file CSVs for InstaNovo in Prosit path

`score_prosit.py:292-298` looks for per-file prediction CSVs:
```
predictions_file_{idx}.csv  or  {raw_name}_winnow.csv  or  {raw_name}_predictions.csv
```

InstaNovo produces a single `instanovo_predictions.csv`. The PTCM path handles this in `convert_to_ptcm.py` (splits by `experiment_name`), but the Prosit path has no equivalent. The preprocessing step must also produce per-file CSVs for the Prosit scoring pipeline.

### Analysis methodology issues

#### Bug G: No spectrum-level alignment between models

The analysis pipeline (`05_analysis/common.py:260-296`) loads calibrated CSVs for each model independently. There is no join on `spectrum_id` or `spec_idx`. If the models predict on different spectra (or different counts), the comparison is across **different populations**.

This happens because:
- **AlphaNovo** reads from HDF files (mzML → HDF conversion may filter/reindex spectra)
- **InstaNovo** reads mzML files directly

Figures like "FASTA enrichment by rank" and "IDs at thresholds" are affected by *which* spectra each model attempted, not just prediction quality.

**Fix**: In `_load_model_data()` or `load_data()`, after loading both models, inner-join on `spectrum_id` to restrict to the intersection of spectra predicted by both. Discard spectra where either model has no prediction.

#### Bug H: `raw_score` scales are incomparable across models

`common.py:225` sets `raw_score = confidence` for both models. But:
- **AlphaNovo**: `confidence ≈ exp(-4.85) ≈ 0.008` (joint token probability from beam search)
- **InstaNovo**: `confidence ≈ exp(-0.84) ≈ 0.43` (sequence-level refinement score)

The "High-Confidence IDs" figure thresholds at 0.5/0.7/0.9 show near-zero AlphaNovo predictions above any threshold, while InstaNovo passes many. This reflects different score semantics, not model quality.

**Fix**: The calibrated scores (MLP output) are the fair comparison point. Either drop raw_score from cross-model comparisons, or normalize it per-model (e.g., rank-percentile) before applying shared thresholds.

## Proposed Solution

### Key Design Decision: Beam features from the 5 beam columns only

Following the Winnow paper's assumption that all beam candidates come from the **same decoding process**, beam features for **both** models should be computed exclusively from `log_probs_beam_{1..5}`. The `log_probs` column should NOT be mixed in separately, because:

- **AlphaNovo**: `log_probs == log_probs_beam_1`, so mixing them in double-counts beam_1
- **InstaNovo**: `log_probs` comes from a different model (InstaNovo+), so mixing creates incomparable scales

The fix is the same for both: use `log_probs_beam_1` as the "top" for margin/z_score calculations.

This means for both models:
- `margin = exp(log_probs_beam_1) - exp(log_probs_beam_2)` -- top beam minus second beam
- `median_margin = exp(log_probs_beam_1) - median(exp(beam_1..5))`
- `entropy` = Shannon entropy over `[beam_1, ..., beam_5]` probabilities
- `z_score` = z-score of `beam_1` vs all 5 beams (no double-counting)

Additionally, for AlphaNovo, remove the pre-computed `margin` and `entropy` guards so that all beam features are computed consistently in probability space.

For InstaNovo specifically, the refined InstaNovo+ outputs are used for:
- `preds` -- the actual predicted sequence (for PTCM/Prosit scoring and FASTA matching)
- `confidence` -- `exp(instanovo_plus_log_probs)` (model confidence feature)
- `delta_mass_ppm` -- recomputed from refined sequence mass vs precursor m/z

### Implementation Approach: Rewrite `compute_beam_features()`

Simplify the function to always use the 5 beam columns. Remove the `if "margin" not in df.columns:` and `if "entropy" not in df.columns:` guards. Remove the `log_probs` dependency entirely -- the function only needs `log_probs_beam_{1..5}`.

This ensures consistent probability-space features for both models and eliminates all three shared bugs (A, B, C).

### Fix chimeric features in Prosit scoring

Change `score_prosit.py` to use `preds_beam_2` instead of `preds_beam_1` for the chimeric candidate. This fixes bug D for both models:
- **AlphaNovo**: chimeric features become meaningful (beam_2 is a different sequence from preds)
- **InstaNovo**: chimeric features use the actual 2nd-best candidate

### Parameterize Prosit/iRT output paths by model

Add a `--model` flag to `score_prosit.py` and `score_irt.py` that sets the output directory to `winnow_prosit_{model}` (fixing bugs E and F).

### Align spectra across models in analysis

After loading calibrated CSVs for both models, inner-join on `spectrum_id` so that only spectra with predictions from **both** models are compared. Discard spectra where either model has no prediction. This ensures figures like "FASTA enrichment by rank" and "IDs at thresholds" compare the same population.

For `raw_score` (confidence), either drop it from cross-model comparison figures or normalize per-model (e.g., rank-percentile) before applying shared thresholds.

## Technical Approach

### Phase 1: Preprocessing Script

Create `experiments/new_benchmark/02_model_inference/preprocess_instanovo.py` that reads InstaNovo's raw CSV and produces a corrected `preprocessed_predictions.csv`.

#### Input

InstaNovo `--denovo --with-refinement` output at `{dataset}/predictions_instanovo/instanovo_predictions.csv`.

#### Column Mapping

First, inspect the actual InstaNovo output columns to confirm which are from InstaNovo+ vs raw InstaNovo. Based on existing code patterns:

| Column | Source | Action |
|---|---|---|
| `preds` (or equivalent) | InstaNovo+ refined | Keep as-is for `preds` |
| `log_probs` | InstaNovo+ refined | Keep; also copy to `instanovo_plus_log_probs` for clarity |
| `log_probs_beam_{1..5}` | Raw InstaNovo | Keep unchanged |
| `preds_beam_{1..5}` | Raw InstaNovo | Keep unchanged |
| `delta_mass_ppm` | Broken | **Recompute** from refined sequence mass vs precursor m/z |
| `confidence` | May be missing or wrong | **Recompute** as `exp(log_probs)` from InstaNovo+ |
| `experiment_name` | Source file identifier | Preserve for per-file filtering |
| `precursor_mz`, `precursor_charge` | Experimental | Keep unchanged |

#### delta_mass_ppm Computation

Use the same monoisotopic residue mass table as AlphaNovo. Implement a `compute_delta_mass_ppm(sequence_str, precursor_mz, charge)` function in `03_calibration/common.py` using standard monoisotopic masses:

```python
# Standard monoisotopic masses (matching AlphaNovo's Alphabet)
RESIDUE_MASSES = {
    "A": 71.03711, "C": 103.00919, "D": 115.02694, "E": 129.04259,
    "F": 147.06841, "G": 57.02146, "H": 137.05891, "I": 113.08406,
    "K": 128.09496, "L": 113.08406, "M": 131.04049, "N": 114.04293,
    "P": 97.05276, "Q": 128.05858, "R": 156.10111, "S": 87.03203,
    "T": 101.04768, "V": 99.06841, "W": 186.07931, "Y": 163.06333,
}
PROTON_MASS = 1.007276
WATER_MASS = 18.010565

def compute_theoretical_mz(sequence: str, charge: int) -> float:
    """Compute theoretical precursor m/z from amino acid sequence."""
    clean = clean_sequence(sequence)
    mass = sum(RESIDUE_MASSES.get(aa, 0.0) for aa in clean) + WATER_MASS
    return (mass + charge * PROTON_MASS) / charge

def compute_delta_mass_ppm(sequence: str, precursor_mz: float, charge: int) -> float:
    theoretical_mz = compute_theoretical_mz(sequence, charge)
    if theoretical_mz <= 0:
        return 0.0
    return (precursor_mz - theoretical_mz) / theoretical_mz * 1e6
```

#### Output

1. Single merged CSV at `{dataset}/predictions_instanovo/preprocessed_predictions.csv` with corrected columns (consumed by PTCM path via `convert_to_ptcm.py`).
2. Per-file CSVs at `{dataset}/predictions_instanovo/{raw_name}_winnow.csv` (consumed by Prosit path via `score_prosit.py`). Split by `experiment_name` column.

#### CLI Interface

```bash
uv run python experiments/new_benchmark/02_model_inference/preprocess_instanovo.py \
    --dataset monodelphis

# Or all datasets:
uv run python experiments/new_benchmark/02_model_inference/preprocess_instanovo.py \
    --dataset all
```

### Phase 2: Rewrite `compute_beam_features()` in `common.py`

Rewrite `compute_beam_features()` at `03_calibration/common.py:352-407` to use ONLY the 5 beam columns. This fixes bugs A, B, and C for both models simultaneously.

```python
def compute_beam_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute beam search features from beam log-probability columns.

    Computes ``margin``, ``median_margin``, ``entropy``, and ``z_score``
    exclusively from ``log_probs_beam_{1..5}`` columns. The ``log_probs``
    column is NOT used -- this avoids double-counting (AlphaNovo) and
    model-mixing (InstaNovo).

    All features are computed in probability space for consistency.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``log_probs_beam_{1..5}`` columns.
    """
    df = df.copy()

    beam_log_cols = [f"log_probs_beam_{i}" for i in range(1, 6)]
    missing_cols = [c for c in beam_log_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing beam columns: {missing_cols}")

    beam_probs = np.column_stack(
        [np.exp(np.clip(df[c].values, -50, 0)) for c in beam_log_cols]
    )

    # beam_1 is always the top beam candidate
    top_probs = beam_probs[:, 0]

    # margin: beam_1 - beam_2 (top vs second-best, same model)
    df["margin"] = top_probs - beam_probs[:, 1]

    # median_margin: beam_1 - median(beam_2..5) (exclude top from comparison)
    df["median_margin"] = top_probs - np.median(beam_probs[:, 1:], axis=1)

    # entropy: Shannon entropy over all 5 beam probs (normalised)
    beam_sum = beam_probs.sum(axis=1, keepdims=True)
    beam_sum = np.where(beam_sum < 1e-30, 1.0, beam_sum)
    beam_normed = beam_probs / beam_sum
    df["entropy"] = np.array([scipy_entropy(row) for row in beam_normed])

    # z_score: (beam_1 - mean(all_beams)) / std(all_beams) -- 5 values, no double-counting
    mean_all = beam_probs.mean(axis=1)
    std_all = beam_probs.std(axis=1)
    std_all = np.where(std_all < 1e-30, 1.0, std_all)
    df["z_score"] = (top_probs - mean_all) / std_all

    return df
```

Key changes from current code:
- **Removed** `log_probs` dependency entirely -- only uses `log_probs_beam_{1..5}`
- **Removed** `if "margin" not in df.columns:` guard -- always recomputes in probability space
- **Removed** `if "entropy" not in df.columns:` guard -- always recomputes in probability space
- **Fixed** `median_margin` to exclude beam_1 from the comparison set: `beam_1 - median(beam_2..5)`
- **Fixed** `z_score` to use only 5 beam values (no double-counting)
- **Consistent** probability space for all 4 features

### Phase 3: Fix Prosit scoring (`score_prosit.py`, `score_irt.py`)

#### 3a: Fix chimeric beam candidate

In `score_prosit.py:342-346`, change `preds_beam_1` to `preds_beam_2`:

```python
# Chimeric: 2nd-best beam candidate (beam columns are 1-indexed, so beam_2 = second-best)
has_chimeric = "preds_beam_2" in df.columns
if has_chimeric:
    chimeric_seqs = [clean_sequence(s) for s in df["preds_beam_2"].tolist()]
```

Also update the `is_missing_chimeric_features` logic (line 359) to compare against `preds_beam_2` instead of `preds_beam_1`.

#### 3b: Parameterize output directories by model

Add `--model` flag to both `score_prosit.py process` and `score_irt.py process`:

```python
# score_prosit.py
if output_dir is None:
    suffix = "alphanovo" if model == "alphanovo" else "instanovo"
    output_dir = paths.root / f"winnow_prosit_{suffix}"
```

```python
# score_irt.py
if scored_csv is None:
    suffix = "alphanovo" if model == "alphanovo" else "instanovo"
    scored_csv = paths.root / f"winnow_prosit_{suffix}" / "all_scored.csv"
```

#### 3c: Support InstaNovo per-file CSVs in Prosit scoring

Add InstaNovo prediction path resolution to `score_prosit.py`. After the existing AlphaNovo path checks:

```python
# Also check InstaNovo predictions directory
if not pred_path.exists():
    pred_path = paths.predictions_instanovo / f"{raw_name}_winnow.csv"
```

These per-file CSVs are produced by the preprocessing script (Phase 1).

### Phase 4: Update Callers

Callers require **no changes** to their `compute_beam_features(df)` calls -- the function signature is unchanged. The only change is that pre-computed `margin` and `entropy` columns from AlphaNovo's winnow CSVs will be overwritten with consistently-computed probability-space values.

This is intentional: inference-time beam features in log-prob space are replaced with calibration-time features in probability space, ensuring consistency across models.

### Phase 5: Pipeline Integration

Add preprocessing to `run_full_pipeline.py` as a step between InstaNovo inference and calibration scoring.

Add preprocessing to `submit_all_compute.py` as a step between InstaNovo inference (Step 4) and downstream scoring, with SLURM dependency on InstaNovo job completion.

### Phase 6: Analysis Alignment

Fix the analysis pipeline so that cross-model comparisons use the **same set of spectra**.

#### 6a: Spectrum-level inner-join

In `05_analysis/common.py`, after loading both models' calibrated CSVs in `load_data()` (or `_load_model_data()`), inner-join on `spectrum_id` to keep only spectra predicted by both models. Discard rows where either model has no prediction.

```python
# After loading both model DataFrames
common_ids = set(alphanovo_df["spectrum_id"]) & set(instanovo_df["spectrum_id"])
alphanovo_df = alphanovo_df[alphanovo_df["spectrum_id"].isin(common_ids)]
instanovo_df = instanovo_df[instanovo_df["spectrum_id"].isin(common_ids)]
logger.info(
    f"Spectrum alignment: {len(common_ids):,} common spectra "
    f"(discarded {n_alpha_before - len(alphanovo_df):,} AN, "
    f"{n_insta_before - len(instanovo_df):,} IN)"
)
```

This requires that both models' calibrated CSVs contain a `spectrum_id` column. Verify this is present in both pipelines; if not, propagate it from the prediction CSVs through calibration.

#### 6b: Handle `raw_score` comparability

In the "High-Confidence IDs" figure and the "IDs at Thresholds" table, replace absolute `raw_score` thresholds with per-model rank-percentile thresholds. For example, instead of "IDs with raw_score > 0.5", use "IDs in the top 10% by raw_score within each model".

Alternatively, drop `raw_score` from cross-model comparison plots and only use the calibrated score (MLP/TabPFN output) for cross-model figures.

### Phase 7: Validation

Add assertions to the preprocessing script:

```python
# Post-preprocessing sanity checks
assert abs(df["delta_mass_ppm"].mean()) < 500, f"delta_mass_ppm mean too large: {df['delta_mass_ppm'].mean()}"
assert df["confidence"].between(0, 1).all(), "confidence out of [0,1] range"
assert not df["log_probs"].isna().any(), "NaN in log_probs"
assert not df["log_probs_beam_1"].isna().any(), "NaN in log_probs_beam_1"

# Verify the two models produce different distributions
mean_refined = df["log_probs"].mean()
mean_beam1 = df["log_probs_beam_1"].mean()
logger.info(f"InstaNovo+ log_probs mean: {mean_refined:.2f}")
logger.info(f"Raw beam_1 log_probs mean: {mean_beam1:.2f}")
```

Add assertions to the analysis pipeline:

```python
# After spectrum alignment
assert len(alphanovo_df) == len(instanovo_df), (
    f"Spectrum count mismatch after alignment: "
    f"AN={len(alphanovo_df)}, IN={len(instanovo_df)}"
)
assert set(alphanovo_df["spectrum_id"]) == set(instanovo_df["spectrum_id"]), (
    "spectrum_id sets differ after alignment"
)
```

## Acceptance Criteria

### Functional Requirements -- Both Models

- [x] `compute_beam_features()` uses ONLY `log_probs_beam_{1..5}` -- no `log_probs` dependency
- [x] All 4 beam features (margin, median_margin, entropy, z_score) computed in probability space
- [x] `z_score` uses exactly 5 beam values (no double-counting)
- [x] `margin = exp(beam_1) - exp(beam_2)` (not 0 for AlphaNovo, not cross-model for InstaNovo)
- [x] `median_margin` excludes beam_1 from comparison set
- [x] Both models use identical feature column sets (10 for PTCM, 14 for Prosit)
- [x] Chimeric features in Prosit scoring use `preds_beam_2` (actual 2nd-best, not beam_1)
- [ ] Chimeric features are non-zero for AlphaNovo (no longer always missing)

### Functional Requirements -- InstaNovo Specific

- [x] `delta_mass_ppm` for InstaNovo is correctly computed from refined sequence (large values expected: InstaNovo+ has no constrained decoding)
- [x] `confidence` = `exp(log_probs)` from InstaNovo+ for all rows
- [x] `preds` uses InstaNovo+ refined sequence for PTCM/Prosit scoring and FASTA mapping
- [x] Preprocessing produces both merged CSV and per-file CSVs (for PTCM and Prosit paths)
- [x] Preprocessing step is idempotent (safe to re-run)
- [x] Prosit/iRT scoring defaults use `winnow_prosit_{model}` (not hardcoded "alphanovo")

### Functional Requirements -- Analysis

- [x] Cross-model comparisons use an inner-join on `spectrum_id` -- only spectra with predictions from both models are included
- [x] Number of spectra is identical for both models in all cross-model figures/tables
- [ ] `raw_score` thresholds are either per-model (rank-percentile) or dropped from cross-model comparisons
- [x] Calibrated score (MLP/TabPFN output) is the primary metric for cross-model comparison

### Quality Gates

- [ ] Before/after comparison of beam feature distributions shows non-degenerate features for InstaNovo
- [ ] AlphaNovo beam features change slightly (consistent space) but remain meaningful
- [ ] AlphaNovo chimeric features are now populated (no longer all zeros)
- [ ] Winnow calibration for InstaNovo shows improved matched/unmatched separation (visible in analysis plots)
- [ ] No NaN or infinite values in any feature column post-preprocessing

## Files to Modify

| File | Change |
|---|---|
| `experiments/new_benchmark/02_model_inference/preprocess_instanovo.py` | **NEW** -- preprocessing script (corrects delta_mass_ppm, confidence; produces per-file CSVs) |
| `experiments/new_benchmark/03_calibration/common.py` | Rewrite `compute_beam_features()` to use only beam columns; add `compute_theoretical_mz()` and `compute_delta_mass_ppm()` |
| `experiments/new_benchmark/03_calibration/winnow_prosit/score_prosit.py` | Fix chimeric to use `preds_beam_2`; add `--model` flag; parameterize output dir |
| `experiments/new_benchmark/03_calibration/winnow_prosit/score_irt.py` | Add `--model` flag; parameterize default scored_csv path |
| `experiments/new_benchmark/03_calibration/winnow_prosit/calibrate.py` | No changes needed (already uses `winnow_prosit_{model}`) |
| `experiments/new_benchmark/03_calibration/winnow_ptcm/calibrate.py` | No changes needed (compute_beam_features signature unchanged) |
| `experiments/new_benchmark/03_calibration/tabpfn_ptcm/calibrate.py` | No changes needed (compute_beam_features signature unchanged) |
| `experiments/new_benchmark/05_analysis/common.py` | Inner-join on `spectrum_id` in `load_data()`; handle `raw_score` comparability |
| `experiments/new_benchmark/05_analysis/run_all.py` | Update figures/tables to use per-model rank-percentile thresholds for `raw_score` (or drop `raw_score` from cross-model plots) |
| `experiments/new_benchmark/run_full_pipeline.py` | Add preprocessing step |
| `experiments/new_benchmark/submit_all_compute.py` | Add preprocessing SLURM job |

## Dependencies & Risks

### Risk 1: InstaNovo output column names unknown

**Mitigation**: Before implementing, inspect actual InstaNovo CSV columns in `data/monodelphis/predictions_instanovo/instanovo_predictions.csv`. Document exact column mapping.

### Risk 2: Mass table mismatch

**Mitigation**: Verify the monoisotopic masses used in the preprocessing script match AlphaNovo's `Alphabet.get_sequence_mass()` by computing delta_mass_ppm for a few known sequences and comparing.

### Risk 3: 46% zero spectral angle may not improve

**Impact**: The zero spectral angle rate may be inherent to InstaNovo+ predictions (e.g., lower-quality sequences that don't match spectra). This is not a blocking issue -- the primary goal is correct beam features and delta_mass_ppm.

## Open Questions

1. **Confirm InstaNovo CSV columns**: Does `instanovo predict --denovo --with-refinement` put the refined sequence in `preds`? Which column has the raw beam-1 sequence?
2. **Modifications in sequences**: Does InstaNovo+ produce UNIMOD-annotated sequences? If so, how should `delta_mass_ppm` handle modification masses?
3. **Number of beams**: Does InstaNovo always produce exactly 5 beam candidates, matching the `log_probs_beam_{1..5}` expected by `compute_beam_features()`?

## Bug Summary Table

| Bug | ID | Affects | Severity | Fix Phase |
|---|---|---|---|---|
| `z_score` double-counts beam_1 | A | Both | High | Phase 2 |
| `margin` fallback is 0 for AlphaNovo | B | AlphaNovo | Medium | Phase 2 |
| Inconsistent feature spaces (log vs prob) | C | Both | Medium | Phase 2 |
| Beam features mix two models | 1 | InstaNovo | Critical | Phase 2 |
| `delta_mass_ppm` broken (20k ppm) | 2 | InstaNovo | Critical | Phase 1 |
| PTCM spectral angle 46% zeros | 3 | InstaNovo | Medium | Phase 1 (side effect) |
| Chimeric uses `preds_beam_1` (= top, not 2nd) | D | Both | High | Phase 3 |
| Prosit/iRT hardcode "alphanovo" paths | E | InstaNovo | Medium | Phase 3 |
| No per-file CSVs for InstaNovo Prosit | F | InstaNovo | Medium | Phase 1 |
| No spectrum-level alignment in analysis | G | Both | High | Phase 6 |
| `raw_score` scales incomparable across models | H | Both | Medium | Phase 6 |

## References

### Internal References

- `03_calibration/common.py:352-407` -- `compute_beam_features()` (bugs A, B, C, 1)
- `03_calibration/common.py:378-384` -- where `log_probs` and beam probs are mixed
- `alphanovo/model/outputs.py:335-362` -- `_build_beam_columns()` showing beam_1 = top prediction
- `alphanovo/model/outputs.py:427-436` -- AlphaNovo's delta_mass_ppm computation (reference)
- `03_calibration/winnow_prosit/score_prosit.py:342-346` -- chimeric beam selection (bug D)
- `03_calibration/winnow_prosit/score_prosit.py:273` -- hardcoded output dir (bug E)
- `03_calibration/winnow_prosit/score_irt.py:282` -- hardcoded scored_csv path (bug E)
- `03_calibration/winnow_ptcm/convert_to_ptcm.py:182` -- where InstaNovo confidence is computed
- `04_fasta_mapping/run_fasta_mapping.py:129-156` -- InstaNovo FASTA mapping loader
- `05_analysis/common.py:225` -- `raw_score = confidence` (bug H)
- `05_analysis/common.py:260-296` -- `load_data()` with no spectrum alignment (bug G)

### Winnow Paper Features

From the Winnow publication (Klaproth et al., 2024):
- **Beam features**: margin (top-1 minus top-2), median_margin, Shannon entropy, z_score
- **Spectral matching**: ion_matches, ion_match_intensity, chimeric variants (Prosit), or ion_match_rate/intensity_fraction/spectral_angle (PTCM)
- **Mass error**: delta_mass_ppm
- **iRT error**: retention time prediction error (Prosit only)
- **Key finding**: Beam margin is the single most important feature by SHAP analysis
