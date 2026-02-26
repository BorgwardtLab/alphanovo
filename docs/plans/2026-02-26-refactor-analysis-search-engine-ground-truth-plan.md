---
title: "Refactor analysis pipeline to use database search engine ground truth"
type: refactor
date: 2026-02-26
---

# Refactor Analysis Pipeline to Use Database Search Engine Ground Truth

## Overview

Replace the current FASTA-mapping ground truth (`maps_to_fasta`) in the analysis
pipeline with spectrum-level matching against database search engine results
(MSFragger / MaxQuant). Restructure the analysis into two numbered figures that
tell a clean scientific narrative:

1. **Calibration works** — precision-recall curve on the search engine subset
2. **Method surfaces search results** — recovery of search engine hits on the
   full spectrum set

## Problem Statement / Motivation

The current analysis uses FASTA proteome mapping (Aho-Corasick substring match)
as ground truth. This is an indirect proxy: it checks whether a predicted
peptide *exists somewhere* in the proteome, not whether it is the *correct
identification for a given spectrum*. Database search engine results provide
spectrum-level ground truth — the right answer for each scan — and are the
standard in the field for benchmarking de novo sequencing.

The current 10-figure layout is also too diffuse. A two-figure architecture
(one per scientific claim) is cleaner for a publication.

## Proposed Solution

### Architecture: Two-Step Analysis

**Figure 1 (Step 1) — "Calibration works"**

- **Subset**: Only spectra that have a database search engine identification
- **Label**: `correct = (normalize(de_novo_seq) == normalize(search_engine_seq))`
- **Plot**: Full precision-recall curve, one curve per calibration strategy, one
  panel per model (AlphaNovo, optionally InstaNovo)
- **Message**: The calibrated score correctly ranks correct vs incorrect
  predictions — high scores mean high precision

**Figure 2 (Step 2) — "Method surfaces search results"**

- **Full set**: ALL spectra (including unidentified ones)
- **Metric**: For each confidence threshold, what fraction of search engine hits
  are recovered (de novo prediction matches search engine AND score >= threshold)
- **Plot**: Recovery (recall of search engine IDs) vs calibrated score threshold,
  one curve per calibration strategy, one panel per model
- **Message**: At high confidence thresholds, the de novo method captures nearly
  all search engine identifications

### Data Loading: Unified Search Engine Loader

A new module `search_engine_loader.py` handles all three search engine result
formats and returns a normalized DataFrame:

| Source | Format | Key columns | Location |
|--------|--------|-------------|----------|
| search_engine_hdf | HDF5 | `raw_name`, `spec_idx`, `sequence` | `data/{ds}/search_engine_hdf/*.hdf` |
| MSFragger | psm.tsv | `Spectrum` (raw.scan.scan.charge), `Peptide` | `data/{ds}/search_results/msfragger/psm.tsv` |
| MaxQuant | msms.txt | `Raw file`, `Scan number`, `Sequence` | `data/{ds}/search_results/maxquant[/txt]/msms.txt` |

**Output**: DataFrame with columns `(raw_name, scan_number, search_sequence)`,
where `search_sequence` is the normalized peptide (I→L, modifications stripped).

**Join key**: `(raw_name, scan_number)` — parsed from de novo `spectrum_id`
(`raw_name.mzML:scan_number` → strip `.mzML`, parse after `:`).

## Technical Considerations

### Search Engine Data Characteristics (Validated)

| Property | MSFragger psm.tsv | MaxQuant msms.txt | search_engine_hdf |
|----------|-------------------|-------------------|-------------------|
| **Already FDR-filtered?** | Yes (Philosopher output, no decoys, Prob >= 0.898) | Partially (PEP <= 0.048, but 149/56529 decoy rows present) | Yes (derived from pepXML) |
| **Multi-PSM per scan?** | No (0 duplicates) | Yes (155/56373 = 0.3%) | No (0 duplicates) |
| **Decoy handling** | None present | Filter `Reverse == "+"` rows | None present |
| **Sequence column** | `Peptide` (unmodified) | `Sequence` (unmodified) | `sequence` (unmodified, bytes) |
| **Additional filtering needed** | None | Remove decoys, deduplicate by taking lowest-PEP per (raw_file, scan) | None |

### Source Precedence

When a dataset has both `search_results/` and `search_engine_hdf/`:

- **Prefer `search_results/`** (psm.tsv / msms.txt) — these contain the raw
  search engine output with full metadata (scores, FDR, protein assignments)
- **Fall back to `search_engine_hdf/`** — when `search_results/` does not exist
  (e.g. monodelphis)

### Spectrum ID Parsing

```
De novo:     "20241216_ECL1_JBMR_SA_Chymotrypsin_GPF350_460_Organism7.mzML:4770"
             ├── raw_name: "20241216_ECL1_JBMR_SA_Chymotrypsin_GPF350_460_Organism7"
             └── scan_number: 4770

MSFragger:   "20241216_ECL1_JBMR_SA_Chymotrypsin_GPF350_460_Organism14.00888.00888.4"
             ├── raw_name: rsplit('.', 3)[0]
             └── scan_number: rsplit('.', 3)[1] as int

MaxQuant:    Raw file = "20190618_QX6_JoMu_SA_uPac200cm_N_crassa_phospho"
             Scan number = 166969
             ├── raw_name: Raw file column directly
             └── scan_number: Scan number column

HDF:         raw_name = b"20241216_ECL1_JBMR_SA_Chymotrypsin_GPF350_460_Organism7" (decode)
             spec_idx = 4770
```

### Calibration Training (Step 03) — Unchanged

The calibration step (`03_calibration/calibrate.py`) continues to train on FASTA
mapping labels. Only the analysis step (Step 05) switches to search engine
matching. The calibrated scores represent general "prediction quality" — the
analysis evaluates how well they separate correct from incorrect predictions when
measured against the search engine gold standard.

### MaxQuant Path Variation

MaxQuant results live at different paths across datasets:

- `search_results/maxquant/msms.txt` (phaeodactylum_tricornutum)
- `search_results/maxquant/txt/msms.txt` (neurospora_crassa)

The loader must search for `msms.txt` recursively under `search_results/maxquant/`.

### Datasets Without De Novo Predictions

neurospora_crassa and phaeodactylum_tricornutum currently have empty prediction
directories. The analysis should skip these gracefully with a log warning.

## Acceptance Criteria

### Functional Requirements

- [x] New `search_engine_loader.py` module loads all 3 formats into a unified
      DataFrame `(raw_name, scan_number, search_sequence)`
- [x] De novo predictions are joined to search engine results at the spectrum
      level using `(raw_name, scan_number)`
- [x] `BenchmarkData` gains columns: `has_search_result` (bool),
      `matches_search_result` (bool), `search_sequence` (str)
- [x] Figure 1 shows precision-recall curve on the search engine subset, one
      curve per strategy, one panel per model
- [x] Figure 2 shows recovery of search engine hits vs calibrated score threshold,
      same layout as Figure 1
- [x] Figures are numbered with "1" and "2" labels in the figure itself
- [x] Both figures saved as PDF + SVG via existing `save_figure()`
- [x] Summary table reports search engine match statistics (not FASTA match)
- [x] CLI interface preserved (`--dataset`, `--alphanovo-key`)
- [x] Works end-to-end on monodelphis dataset (search_engine_hdf format)

### Non-Functional Requirements

- [x] Follows existing plot style (`setup_plot_style()`, Okabe-Ito palette)
- [x] Uses loguru logging, numpy-style docstrings
- [x] MaxQuant decoy rows filtered, multi-PSM deduplicated (lowest PEP wins)
- [x] Graceful skip when search engine results or de novo predictions are missing

## Implementation Phases

### Phase 1: Search Engine Loader

Create `experiments/new_benchmark/05_analysis/search_engine_loader.py`:

```python
# search_engine_loader.py

def load_search_engine_results(dataset: str) -> pd.DataFrame:
    """Load and normalize search engine results for a dataset.

    Returns DataFrame with columns: raw_name, scan_number, search_sequence.
    """

def _load_msfragger_psm(psm_path: Path) -> pd.DataFrame:
    """Parse MSFragger psm.tsv."""

def _load_maxquant_msms(msms_path: Path) -> pd.DataFrame:
    """Parse MaxQuant msms.txt. Filters decoys, deduplicates multi-PSM."""

def _load_search_engine_hdf(hdf_dir: Path) -> pd.DataFrame:
    """Load all search_engine_hdf files."""

def _detect_search_engine(paths: DatasetPaths) -> str:
    """Auto-detect available search engine format (msfragger/maxquant/hdf)."""
```

**Key decisions**:

- MSFragger `Peptide` column → `normalize_sequence()` (already unmodified)
- MaxQuant `Sequence` column → `normalize_sequence()` (already unmodified)
- MaxQuant: filter `Reverse != "+"`, then take lowest-PEP row per
  `(Raw file, Scan number)` pair
- HDF: decode bytes, `normalize_sequence()` on `sequence`
- Source precedence: `search_results/` > `search_engine_hdf/`

### Phase 2: Data Loading Integration

Modify `analysis_utils.py`:

1. **Add `search_results` field to `DatasetPaths`** (in `common.py`):
   ```python
   search_results: Path  # data/{ds}/search_results/
   ```

2. **Update `BenchmarkData`**:
   ```python
   @dataclass
   class BenchmarkData:
       alphanovo: pd.DataFrame
       instanovo: pd.DataFrame | None
       n_alphanovo: int = 0
       n_instanovo: int = 0
       strategies: list[str] = field(default_factory=list)
       n_search_engine_results: int = 0  # total search engine IDs for this dataset
   ```

3. **Update `_load_model_data()` and `load_data()`**:
   - Parse `spectrum_id` into `(raw_name, scan_number)` columns
   - Left-join with search engine results on `(raw_name, scan_number)`
   - Add columns: `has_search_result`, `search_sequence`,
     `matches_search_result`
   - Keep `maps_to_fasta` for backwards compatibility but it is no longer used
     in figures

4. **`matches_search_result` computation**:
   ```python
   df["matches_search_result"] = (
       df["has_search_result"]
       & (df["normalized_seq"] == df["search_sequence"])
   )
   ```

### Phase 3: Rewrite run_all.py

Replace current figures with two numbered main figures plus minimal supporting
outputs.

#### Figure 1: Precision-Recall on Search Engine Subset

```python
def plot_precision_recall(data: BenchmarkData) -> plt.Figure:
    """Step 1 — Precision-recall curve on spectra with search engine results.

    Subset: spectra where has_search_result == True.
    Label: matches_search_result (de novo seq == search engine seq).
    Ranker: calibrated score (one curve per strategy).
    Layout: one panel per model.
    """
```

- Use `sklearn.metrics.precision_recall_curve` for each strategy's calibrated
  score column
- Also plot raw_score as a baseline (dotted line)
- Annotate with average precision (AP) per curve
- Add "1" label in top-left corner of first panel

#### Figure 2: Recovery of Search Engine Hits

```python
def plot_search_engine_recovery(data: BenchmarkData) -> plt.Figure:
    """Step 2 — Fraction of search engine IDs recovered at each threshold.

    Full set: all spectra.
    Metric: among spectra with search engine results, what fraction have
    matches_search_result == True AND calibrated_score >= threshold.
    Denominator: search engine results that also have a de novo prediction.
    Layout: one panel per model.
    """
```

- X-axis: calibrated score threshold (0 to 1, 500 points)
- Y-axis: recovery (fraction of search engine hits recovered)
- One curve per calibration strategy
- Reference lines at recovery = 0.90, 0.95
- Add "2" label in top-left corner of first panel

#### Supporting Outputs (Kept)

- **Summary table**: model, n_predictions, n_with_search_result,
  n_matches_search, match_rate_pct
- **IDs-at-thresholds table**: redefined for search engine matching
- **README**: auto-generated, updated for new figure descriptions

#### Figures Removed

All current main and supplementary figures that depend on `maps_to_fasta`:
score_distributions, precision_coverage, precision_yield,
calibration_reliability, feature_discrimination, model_agreement,
mass_error_distributions, performance_by_length, per_experiment_breakdown,
beam_analysis.

These can be resurrected later as supplementary if needed, but the user's
request is for exactly two main figures.

### Phase 4: Validation

- Run on monodelphis dataset (search_engine_hdf format)
- Log the join statistics: how many de novo predictions matched a search engine
  result, how many matched on sequence
- Visually inspect the precision-recall curve shape (should be monotonically
  decreasing from high precision at low recall)
- Verify the recovery curve approaches ~1.0 at low thresholds (nearly all search
  engine hits have *some* de novo prediction)

## File Change Summary

| File | Action | Description |
|------|--------|-------------|
| `05_analysis/search_engine_loader.py` | **Create** | Unified loader for MSFragger, MaxQuant, search_engine_hdf |
| `05_analysis/analysis_utils.py` | **Modify** | Update `BenchmarkData`, `load_data()`, add spectrum-level join |
| `05_analysis/run_all.py` | **Rewrite** | Replace 10 figures with 2 numbered figures + tables |
| `03_calibration/common.py` | **Modify** | Add `search_results` field to `DatasetPaths` |

## Dependencies & Risks

- **Risk**: `spec_idx` in search_engine_hdf might not equal scan_number in de
  novo predictions. *Mitigation*: log join overlap count and fail loudly if < 10%
  match rate.
- **Risk**: neurospora/phaeodactylum have no de novo predictions yet. Analysis
  will skip these datasets with a warning.
- **Dependency**: `sklearn.metrics.precision_recall_curve` (already available via
  scikit-learn >= 1.8.0 in pyproject.toml).
- **No dependency on Step 03 changes**: calibration training remains on FASTA
  labels.

## References & Research

### Internal References

- Current analysis: `experiments/new_benchmark/05_analysis/run_all.py`
- Data loading: `experiments/new_benchmark/05_analysis/analysis_utils.py`
- Path constants: `experiments/new_benchmark/03_calibration/common.py:50-118`
- Sequence normalization: `experiments/new_benchmark/03_calibration/common.py:327-359`
- MSFragger results: `data/chromera_velia/search_results/msfragger/psm.tsv`
- MaxQuant results: `data/neurospora_crassa/search_results/maxquant/txt/msms.txt`
- search_engine_hdf: `data/monodelphis/search_engine_hdf/*.hdf`

### Data Validation Results

- MSFragger psm.tsv (chromera_velia): 54,672 PSMs, 0 decoys, 0 multi-PSM scans,
  Probability range [0.898, 1.0]
- MaxQuant msms.txt (neurospora_crassa): 56,529 rows, 149 decoys, 155
  multi-PSM scans (0.3%), PEP range [0, 0.048]
- search_engine_hdf (monodelphis, 1 file): 5,714 spectra, 0 multi-PSM, score
  range [-2.47, 30.12]
- De novo predictions (monodelphis): 571,078 spectra, scan range [3, 32039],
  24 unique raw files
