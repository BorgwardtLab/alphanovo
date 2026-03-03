---
title: "feat: Add Winnow Figure 4-style FDR analysis plots"
type: feat
date: 2026-03-03
---

# Add Winnow Figure 4-style FDR Analysis Plots

## Overview

Add a new **Narrative C (FDR Analysis)** to the benchmark visualization suite,
reproducing the four panels from Figure 4 of the Winnow paper (Wilhelm et al.,
"De novo peptide sequencing rescoring and FDR estimation with Winnow", arXiv
2509.24952). These figures validate that calibrated scores can serve as reliable
FDR proxies without database labels.

## Motivation

The existing suite validates calibration quality (Narrative A) and identification
yield (Narrative B), but lacks direct FDR analysis. Winnow Figure 4 is the
standard visualization for demonstrating that calibrated de novo sequencing
scores produce trustworthy q-values. Adding these plots:

- Shows our calibrated scores are reliable FDR proxies (label-free q-values
  track ground-truth q-values)
- Quantifies the practical benefit: how many more correct PSMs are recovered at
  standard FDR thresholds (1%, 5%, 10%) when using calibrated vs raw scores
- Completes the calibration story with the most operationally relevant metric
  (FDR-controlled discovery counts)

## Design Decisions

These decisions resolve ambiguities identified during spec analysis:

| Decision | Choice | Rationale |
|---|---|---|
| Which calibration strategy? | Best per model (`select_best_strategy()`) | Matches Narrative B approach; avoids 12+ overlapping lines |
| Ground-truth FDR formula | Rank all spectra by score; compute FDR from labeled subset within each prefix | Follows Winnow paper convention |
| C4 FDR threshold method | Non-parametric FDR from calibrated scores | This is the user-facing metric (no labels needed in practice) |
| "Correct PSM" definition | `matches_search_result=True` | Consistent with Narratives A and B |
| Deleaked vs full data | Deleaked (same as Narrative A) | FDR analysis validates calibration; training leakage would inflate results |
| Panel layout for C1-C3 | One panel per model (like A2) | Keeps line count manageable (2-3 lines per panel) |
| C3 x-axis convention | Each curve uses its own ranking; x-axis = "PSMs accepted" | Standard Winnow Figure 4 convention |
| Monotonicity enforcement | `np.minimum.accumulate(q[::-1])[::-1]` | Storey-Tibshirani approach for all q-value/FDR curves |
| NaN handling | Filter with `np.isfinite()`, log count of excluded PSMs | Matches existing codebase pattern |
| Naming in run_combined.py | Use D1-D4 for new FDR figures | Avoids renaming existing C1/C2 (strategy/model comparison) |

## Proposed Solution

### New Figures

**Narrative C — FDR Analysis** (per-dataset, in `run_all.py`):

| Figure | File | Description |
|---|---|---|
| **C1** | `C_fdr/qvalue_profile.pdf` | Non-parametric q-values vs ground-truth q-values, ranked by descending calibrated confidence. One panel per model. |
| **C2** | `C_fdr/fdr_pep_profile.pdf` | FDR (cumulative) and PEP (local) vs rank. Shows PEP rises more steeply. One panel per model. |
| **C3** | `C_fdr/fdr_estimation_comparison.pdf` | Three FDR curves overlaid: (a) non-parametric from calibrated scores, (b) database-grounded on calibrated, (c) database-grounded on raw. One panel per model. |
| **C4** | `C_fdr/psm_recovery_at_fdr.pdf` | Grouped bar chart: correct PSMs recovered at 1%, 5%, 10% FDR thresholds, comparing models. Single panel. |

**Combined multi-dataset panels** (in `run_combined.py`):

| Figure | File | Description |
|---|---|---|
| **D1** | `D1_qvalue_profile.pdf` | 3x2 grid of C1 across 5 datasets |
| **D2** | `D2_fdr_pep_profile.pdf` | 3x2 grid of C2 across 5 datasets |
| **D3** | `D3_fdr_estimation_comparison.pdf` | 3x2 grid of C3 across 5 datasets |
| **D4** | `D4_psm_recovery_at_fdr.pdf` | 3x2 grid of C4 across 5 datasets |

### New Utility Functions

Add to `analysis_utils.py`:

```python
def compute_nonparametric_qvalues(scores: np.ndarray) -> np.ndarray:
    """Non-parametric q-values from calibrated scores.

    Ranks PSMs by descending calibrated score, computes PEP = 1 - score,
    then q-value = cumulative mean of PEP with monotonicity enforcement.
    """

def compute_groundtruth_fdr(
    scores: np.ndarray,
    has_label: np.ndarray,
    is_correct: np.ndarray,
) -> np.ndarray:
    """Database-grounded FDR from search engine labels.

    Ranks all PSMs by descending score. At each rank k, FDR =
    cumulative non-matches / cumulative labeled PSMs within ranks 1..k.
    Monotonicity enforced via cumulative minimum from right.
    """

def psm_count_at_fdr(
    scores: np.ndarray,
    has_label: np.ndarray,
    is_correct: np.ndarray,
    fdr_thresholds: list[float],
) -> dict[float, int]:
    """Count correct PSMs at given FDR thresholds using non-parametric FDR."""
```

## Technical Approach

### Phase 1: FDR Utility Functions

Add three pure functions to `analysis_utils.py`:

1. `compute_nonparametric_qvalues(scores)`:
   - Sort indices by descending score
   - PEP = 1 - scores (at sorted positions)
   - q = cumulative mean of PEP
   - Monotonicity: `np.minimum.accumulate(q[::-1])[::-1]`
   - Return q-values in original (unsorted) order

2. `compute_groundtruth_fdr(scores, has_label, is_correct)`:
   - Sort all PSMs by descending score
   - At each rank k: `fdr[k] = cumsum(has_label & ~is_correct)[k] / cumsum(has_label)[k]`
   - Handle `cumsum(has_label)[k] == 0` with `np.nan`
   - Monotonicity enforcement
   - Return in original order

3. `psm_count_at_fdr(scores, has_label, is_correct, fdr_thresholds)`:
   - Compute non-parametric q-values
   - Sort by descending score
   - For each threshold, find the largest rank k where q[k] <= threshold
   - Count `is_correct` PSMs within ranks 1..k (among labeled spectra)

**File**: `experiments/new_benchmark/05_analysis/analysis_utils.py`

### Phase 2: Per-Dataset Figures (run_all.py)

Add four `plot_*` functions following the existing pattern (accept `BenchmarkData`
and `best_strategies`, return `plt.Figure`):

1. `plot_qvalue_profile(data, best_strategies) -> plt.Figure`
   - One panel per model (1×N subplots)
   - Two lines per panel: non-parametric (solid) and ground-truth (dashed)
   - x-axis: PSMs accepted (descending confidence)
   - y-axis: q-value
   - Diagonal reference line

2. `plot_fdr_pep_profile(data, best_strategies) -> plt.Figure`
   - One panel per model
   - Two lines per panel: FDR (solid) and PEP (dashed, = 1 - calibrated_score)
   - x-axis: PSMs accepted
   - y-axis: FDR / PEP

3. `plot_fdr_estimation_comparison(data, best_strategies) -> plt.Figure`
   - One panel per model
   - Three lines per panel:
     - Non-parametric FDR from calibrated scores (solid)
     - Database-grounded FDR on calibrated scores (dashed)
     - Database-grounded FDR on raw scores (dotted)
   - x-axis: PSMs accepted (each curve uses its own ranking)
   - y-axis: FDR

4. `plot_psm_recovery_at_fdr(data, best_strategies) -> plt.Figure`
   - Single panel, grouped bar chart
   - Groups: FDR thresholds (1%, 5%, 10%)
   - Bars: one per model (AlphaNovo, AlphaNovo RoPE, InstaNovo)
   - y-axis: correct PSM count
   - Bar labels with counts

**File**: `experiments/new_benchmark/05_analysis/run_all.py`

Integration into `main()`:
- New section after Narrative B
- `dir_c = out / "C_fdr"`
- Uses `data_deleaked` and `best_strategies`

### Phase 3: Combined Multi-Dataset Figures (run_combined.py)

Add four `plot_combined_*` functions using the existing `_make_grid()` helper
for 3x2 layouts:

1. `plot_combined_qvalue_profile(bundles) -> plt.Figure`
2. `plot_combined_fdr_pep_profile(bundles) -> plt.Figure`
3. `plot_combined_fdr_estimation_comparison(bundles) -> plt.Figure`
4. `plot_combined_psm_recovery_at_fdr(bundles) -> plt.Figure`

For C4 (bar chart) in the combined view, each dataset panel shows its own
grouped bar chart (same 3x2 grid as other figures).

**File**: `experiments/new_benchmark/05_analysis/run_combined.py`

Integration into `main()`:
- Four new `save_figure()` calls after existing C2
- Named D1-D4 to avoid collision with existing C1/C2

### Phase 4: Update README Generation

Update `generate_readme()` in `run_all.py` to include Narrative C figures
in the auto-generated markdown table.

**File**: `experiments/new_benchmark/05_analysis/run_all.py`

## Acceptance Criteria

- [x] `compute_nonparametric_qvalues` returns monotonically non-decreasing q-values
- [x] `compute_groundtruth_fdr` correctly handles spectra with no search engine labels
- [x] `psm_count_at_fdr` returns correct counts at each threshold
- [ ] All four per-dataset figures (C1-C4) render without errors for each of the 5 datasets
- [ ] All four combined figures (D1-D4) render as 3x2 grids
- [x] C4/D4 bar charts correctly show only available models (skip absent RoPE/InstaNovo)
- [x] NaN calibrated scores are filtered with a logged warning
- [x] Edge case: datasets with 0 search engine matches produce a "No data" placeholder
- [x] Figures use existing style (`setup_plot_style()`, Okabe-Ito colors, PDF+SVG output)
- [x] Auto-generated README includes Narrative C section
- [ ] No regressions in existing Narrative A, B, C figures

## References

- Winnow paper: Wilhelm et al., arXiv 2509.24952, Figure 4
- Existing analysis code: `experiments/new_benchmark/05_analysis/run_all.py`
- Existing combined figures: `experiments/new_benchmark/05_analysis/run_combined.py`
- Shared utilities: `experiments/new_benchmark/05_analysis/analysis_utils.py`
- Storey & Tibshirani (2003) — q-value monotonicity enforcement
