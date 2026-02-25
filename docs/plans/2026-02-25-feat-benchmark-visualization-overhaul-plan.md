---
title: "feat: Benchmark Visualization Overhaul"
type: feat
date: 2026-02-25
---

# feat: Benchmark Visualization Overhaul

## Overview

Redesign the analysis visualization pipeline (`05_analysis/`) to produce publication-quality figures that tell a compelling, complete story about the calibration benchmark. The current 3 figures are functional but miss several key narratives available in the data, use a non-colorblind-safe palette, and don't follow proteomics field conventions.

## Problem Statement / Motivation

The current analysis produces 3 figures:
1. **Matched vs Unmatched histograms** (2x5 grid) -- too dense, red-green palette is colorblind-hostile, histograms obscure overlap
2. **FASTA enrichment by rank** (2 panels) -- conceptually good but doesn't follow the standard precision-coverage convention used in proteomics papers (Casanovo, InstaNovo, NovoBench)
3. **High-confidence IDs bar chart** (2x2 grid) -- mixes percentile (raw) with probability (calibrated) on the same axis; only 3 discrete thresholds when a continuous curve would be more informative

Critical gaps:
- **No calibration reliability diagram** -- the paper claims calibrated scores but never shows if predicted probability == observed accuracy
- **No continuous precision-coverage curve** -- the standard figure type in de novo sequencing papers
- **No feature importance visualization** -- 14 features train the classifiers but their contribution is invisible
- **No head-to-head model comparison** on the same axes
- **Rich unused columns**: `delta_mass_ppm`, `margin`, `entropy`, `ion_match_rate`, `spectral_angle`, `irt_error`, `precursor_charge`, beam candidates -- all available but never plotted

## Current Audit Summary

### What works
- Clean code separation between `run_all.py` (figures) and `analysis_utils.py` (data loading, constants)
- Strategy-agnostic data loading (`_load_model_data`) auto-discovers available calibrations
- Spectrum-level alignment between models via `spectrum_id` inner join
- LaTeX table export with `booktabs` formatting
- PDF + SVG dual output

### What needs fixing
- **Color palette**: Current Flat UI colors (`#2ecc71` green + `#e74c3c` red) fail deuteranopia (~8% of males)
- **Line widths**: 2pt is too thick for publication; should be 1.0-1.5pt
- **Font sizes**: Current 10-11pt is oversized for journal figures; Nature requires 7-8pt minimum
- **Figure sizing**: Not set to journal column widths (single=89mm/3.5in, double=183mm/7.2in)
- **Raw score percentile mixing**: `raw_score_pctile` threshold 0.5 means "top 50%" but calibrated threshold 0.5 means "probability >= 0.5" -- misleading when on same chart
- **No confidence intervals**: Enrichment curves and threshold bars lack bootstrap CIs

## Proposed Figures

### Keep (improved)

#### Figure 1: Score Distributions (Matched vs Unmatched)
- **Change**: Replace histograms with **KDE overlays** (smoother, no bin-width sensitivity)
- **Change**: Reduce from 2x5 to **2x2** grid: show only Raw + best calibration strategy per model (or condense to single "before/after calibration" comparison)
- **Change**: Add **KS statistic** or AUC annotation per panel to quantify separation
- **Change**: Switch to Okabe-Ito palette
- File: `05_analysis/run_all.py` function `plot_matched_unmatched`

#### Figure 2: Enrichment by Rank -> Precision-Coverage Curve
- **Change**: Normalize x-axis from "top-k (thousands)" to **coverage fraction [0, 1]** to match field convention (NovoBench, Casanovo, Winnow)
- **Change**: Add horizontal reference lines at **precision = 0.95 and 0.99** (field standard)
- **Change**: Overlay **both models on the same axes** instead of separate panels (enables direct comparison)
- **Change**: Add a **random baseline** line
- File: `05_analysis/run_all.py` function `plot_fasta_enrichment`

### Replace

#### Figure 3: High-Confidence IDs -> Continuous Precision-Yield Curve
- **Replace** discrete 3-threshold bar chart with a **continuous curve**: x-axis = number of identifications retained, y-axis = FASTA match rate (precision)
- Shows the full precision-yield tradeoff instead of 3 arbitrary snapshots
- One line per strategy, both models on same or adjacent panels
- Annotate key operating points (e.g., where precision = 80%, 90%)
- File: `05_analysis/run_all.py` replace `plot_high_confidence_ids`

### Add (new)

#### Figure 4: Calibration Reliability Diagram
- **What**: Predicted confidence (binned or sliding-window) vs observed accuracy (fraction FASTA-matched)
- **Why**: This is the core validation that calibrated scores are meaningful probabilities, not just discriminative scores. Essential for a paper on calibration.
- **How**: Sliding-window approach (Casanovo-style, window=501) for smooth curves; one line per strategy; diagonal = perfect calibration
- **Metric**: Report Expected Calibration Error (ECE) per strategy
- File: new function `plot_calibration_reliability` in `run_all.py`

#### Figure 5: Feature Discrimination Power
- **What**: Bar chart of per-feature AUC-ROC (matched vs unmatched) for the 14 calibration features
- **Why**: Shows which features most contribute to separating correct from incorrect predictions; the slides reference "discrimination ratios" (margin=5.71x, spectral_angle, etc.) but this is not reproduced in the automated pipeline
- **How**: Compute AUC-ROC for each feature column against `maps_to_fasta` label; sort by AUC; color-code by feature category (model features: confidence/margin/entropy; spectral: ion_match/angle/intensity; retention: irt_error)
- File: new function `plot_feature_discrimination` in `run_all.py`

#### Figure 6: Head-to-Head Model Scatter
- **What**: Scatter/hexbin plot of AlphaNovo calibrated score vs InstaNovo calibrated score for the same spectra, colored by FASTA match status
- **Why**: Unique analysis enabled by spectrum-level alignment (571K paired predictions); reveals agreement/disagreement patterns and whether models are complementary
- **How**: Hexbin (571K points is too many for scatter); use best calibration strategy; annotate quadrants (both high, both low, one high/one low)
- File: new function `plot_model_agreement` in `run_all.py`

### Consider (stretch goals)

#### Figure S1: Mass Error Distributions
- `delta_mass_ppm` distributions, matched vs unmatched, per model
- Standard QC plot in proteomics

#### Figure S2: Performance by Peptide Length
- Precision at a fixed threshold stratified by peptide length
- Shows where models fail (long peptides?)

#### Figure S3: Per-Experiment Breakdown
- The `group` column identifies 3 enzymes (Chymotrypsin, Elastase, ProteinaseK)
- Bar chart of match rates by enzyme and model

#### Figure S4: Beam Search Analysis
- Beam margin vs confidence scatter, colored by FASTA match
- Entropy distribution for matched vs unmatched

## Technical Approach

### Style System

Switch from `seaborn-v0_8-whitegrid` to a publication-quality setup:

```python
# analysis_utils.py — setup_plot_style()
import scienceplots  # pip install SciencePlots
plt.style.use(['science', 'no-latex'])  # clean scientific style without LaTeX dependency

# Okabe-Ito colorblind-safe palette
OKABE_ITO = {
    'blue':      '#0072B2',
    'orange':    '#E69F00',
    'green':     '#009E73',
    'skyblue':   '#56B4E9',
    'vermillion':'#D55E00',
    'purple':    '#CC79A7',
    'yellow':    '#F0E442',
    'black':     '#000000',
}

# Strategy color assignment
STRATEGY_COLORS = {
    'winnow_prosit': OKABE_ITO['green'],
    'winnow_ptcm':   OKABE_ITO['orange'],
    'tabpfn_prosit': OKABE_ITO['skyblue'],
    'tabpfn_ptcm':   OKABE_ITO['vermillion'],
}

# Model colors
ALPHANOVO_COLOR = OKABE_ITO['blue']
INSTANOVO_COLOR = OKABE_ITO['purple']

# Matched/unmatched
MATCH_COLOR   = OKABE_ITO['green']
NOMATCH_COLOR = OKABE_ITO['vermillion']
```

Key rcParams:
- `font.size: 7` (Nature minimum)
- `axes.linewidth: 0.6`
- `lines.linewidth: 1.2`
- `figure.figsize`: Use exact journal column widths
- `savefig.dpi: 300`

### Dependencies

Add to `experiments/new_benchmark/pyproject.toml`:
```toml
"SciencePlots>=2.1.0",
"seaborn>=0.13.0",   # for KDE plots
```

### Data Loading Optimization

The current `_load_model_data` reads the full first CSV (all ~50 columns) when it only needs ~5 base columns + calibrated column. Add `usecols` to the first read:

```python
base_usecols = ['spectrum_id', 'spec_idx', 'confidence', 'preds', 'maps_to_fasta',
                'delta_mass_ppm', 'margin', 'entropy', 'ion_match_rate',
                'spectral_angle', 'intensity_fraction', 'irt_error',
                'chimeric_ion_match_rate', 'chimeric_intensity_fraction',
                'precursor_charge', 'median_margin']
```

This reduces memory usage significantly for 571K rows.

## Implementation Phases

### Phase 1: Style Foundation + Fix Existing Figures
- [x] Add `SciencePlots` and `seaborn` to `pyproject.toml`
- [x] Replace color palette with Okabe-Ito in `analysis_utils.py`
- [x] Update `setup_plot_style()` with publication rcParams
- [x] Update line widths and font sizes
- [x] Refactor Figure 1: KDE instead of histograms, add separation metric
- [x] Refactor Figure 2: normalize x-axis to coverage [0,1], add reference lines, overlay models
- [x] Replace Figure 3: continuous precision-yield curve
- [ ] Run analysis on cluster, verify outputs

### Phase 2: New Core Figures
- [x] Implement Figure 4: calibration reliability diagram with ECE
- [x] Implement Figure 5: feature discrimination AUC bar chart
- [x] Implement Figure 6: head-to-head model hexbin scatter
- [x] Update `load_data` to include feature columns for new figures
- [ ] Run analysis on cluster, verify outputs

### Phase 3: Supplementary & Polish
- [x] Implement Figure S1: mass error distributions
- [x] Implement Figure S2: performance by peptide length
- [x] Implement Figure S3: per-experiment breakdown
- [x] Implement Figure S4: beam search analysis
- [x] Update README generation with new figure descriptions
- [x] Update LaTeX table formatting
- [ ] Final visual review of all figures

## Acceptance Criteria

- [x] All figures use Okabe-Ito colorblind-safe palette
- [x] Figures render at correct journal column widths (3.5" or 7.2")
- [x] Font sizes 7-8pt, line widths 1.0-1.5pt
- [x] Precision-coverage curve follows field convention (coverage on x, precision on y)
- [x] Calibration reliability diagram included with ECE annotation
- [x] Feature discrimination figure included
- [ ] `uv run python 05_analysis/run_all.py --dataset monodelphis` produces all outputs without errors
- [x] PDF + SVG + LaTeX table outputs for all figures/tables

## References & Research

### Field Conventions
- NovoBench (NeurIPS 2024): precision-coverage curves, multi-factor robustness panels
- Casanovo (JPR 2025): sliding-window calibration curves
- InstaNovo (Nature Machine Intelligence 2025): precision-recall framing
- Winnow (arXiv 2509.24952, Sept 2025): score-shift visualization, FDR tracking

### Visualization Best Practices
- Okabe-Ito palette: recommended by Nature Methods for colorblind accessibility
- SciencePlots: journal-specific matplotlib style sheets
- Nature figure guidelines 2025: 89mm single column, 183mm double column, min 5pt font

### Internal References
- `experiments/new_benchmark/05_analysis/run_all.py`: current 3 figures + 2 tables
- `experiments/new_benchmark/05_analysis/analysis_utils.py`: data loading, constants, style
- `experiments/new_benchmark/03_calibration/common.py`: feature definitions, path constants
- `data/monodelphis/analysis/`: current output directory
- Available feature columns (14): confidence, delta_mass_ppm, ion_match_rate, intensity_fraction, spectral_angle, is_missing_spectral, chimeric_ion_match_rate, chimeric_intensity_fraction, is_missing_chimeric, irt_error, is_missing_irt, margin, median_margin, entropy
