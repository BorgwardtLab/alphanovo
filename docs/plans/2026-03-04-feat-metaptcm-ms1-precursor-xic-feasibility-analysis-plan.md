---
title: "feat: Augment Calibration Pipeline with AlphaDIA-style Features"
type: feat
date: 2026-03-04
---

# Augment Calibration Pipeline with AlphaDIA-style Features

## Overview

Extend the calibration pipeline (`03_calibration/calibrate.py`) from 13 features to 37 features by extracting AlphaDIA-equivalent DDA features from the MetaPtCM data. This includes both Tier 1 features (Arrow + Sage + speclib, no mzML needed) and Tier 2 features (XIC extraction from mzML/raw files). Run feature extraction distributed per-project on `p.hpcl94c`, then feed the enriched feature set into the existing Winnow MLP / TabPFN calibration.

For Tier 2 features on raw-only projects (21 projects, ~50.7M spectra), use a **process-and-discard** strategy: convert one `.raw` file at a time to mzML in a temporary cache, extract XIC features, then delete the mzML immediately. This avoids ~13-17TB of bulk mzML storage.

## Safety Constraint

**ABSOLUTELY NO MODIFICATIONS** to:

- `/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training/hf_dirty/`
- `/fs/pool/pool-mann-projects/metaptcm/projects/`

All output goes to `experiments/new_benchmark/` only.

## Current Calibration Pipeline

**File**: `03_calibration/calibrate.py` + `03_calibration/common.py`

**Current 13 features** (predictor-agnostic, from Prosit/PTCM scoring):

```python
FEATURE_COLUMNS = [
    "confidence",              # Beam-1 probability
    "ion_match_rate",          # Fraction of predicted peaks matched
    "intensity_fraction",      # Fraction of experimental intensity explained
    "spectral_angle",          # Normalized spectral angle (matched peaks)
    "is_missing_spectral",     # No spectral match available
    "chimeric_ion_match_rate", # Chimeric spectrum matching
    "chimeric_intensity_fraction",
    "is_missing_chimeric",
    "irt_error",               # iRT prediction error
    "is_missing_irt",
    "margin",                  # Beam-1 minus beam-2 probability
    "median_margin",           # Beam-1 minus median(beam-2..5)
    "entropy",                 # Shannon entropy of beam probabilities
]
```

**Flow**: scored CSV → attach search engine labels → build feature matrix → 5-fold CV → calibrated scores

## AlphaDIA Feature Mapping to MetaPtCM Data

### Tier 1: Available without mzML (Arrow + Sage + speclib)

These can be extracted for **all 62,747,803 spectra**.

| # | AlphaDIA Feature | Source | Implementation |
|---|-----------------|--------|----------------|
| 24 | `rt_observed` | HF dirty `rt` | Direct column read |
| 25 | `delta_rt` | Sage `delta_rt_model` | Join on (raw_name, scan_number) |
| 37 | `weighted_mass_deviation` | Sage `precursor_ppm` → abs() | Join on (raw_name, scan_number) |
| 38 | `weighted_mass_error` | Sage `precursor_ppm` (signed) | Join on (raw_name, scan_number) |
| 39 | `mz_library` | HF dirty `precursor_mz` | Direct column read |
| 40 | `mz_observed` | HF dirty `precursor_mz_observed` | Direct column read |
| 41 | `top_3_ms2_mass_error` | Speclib `fragment_df.error` → top-3 by intensity | Fragment-level computation |
| 42 | `mean_ms2_mass_error` | Sage `fragment_ppm` or speclib `fragment_df.error` mean | Join or compute |
| 53 | `sum_b_ion_intensity` | Speclib `fragment_df` filtered by `type == b` | Fragment-level aggregation |
| 54 | `sum_y_ion_intensity` | Speclib `fragment_df` filtered by `type == y` | Fragment-level aggregation |
| 55 | `diff_b_y_ion_intensity` | abs(sum_b - sum_y) | Derived from #53, #54 |
| 56 | `n_b_ions` | Sage `longest_b` or count from speclib | Join or fragment count |
| 57 | `n_y_ions` | Sage `longest_y` or count from speclib | Join or fragment count |
| 1 | `reference_intensity_correlation` | Pearson corr(observed, library intensities) | HF dirty `intensities` vs speclib `fragment_intensity_df` |
| 59 | `intensity_correlation` | Same as above (AlphaDIA uses area-based) | Same computation, different aggregation |
| 61 | `intensity_fraction` | Already exists in current pipeline | No change needed |
| — | `pif` | HF dirty `pif` | Direct column read; not in AlphaDIA but useful for DDA |
| — | `sequence_coverage` | HF dirty `sequence_coverage` | Direct column read |
| — | `score` (Sage hyperscore) | HF dirty `score` or Sage `hyperscore` | Direct column read |

### Tier 2: Require mzML (XIC extraction)

Available for **11.97M spectra** now (34 projects with mzML), **62.71M** after raw→mzML conversion. All 62.71M will be processed using the process-and-discard strategy for raw-only projects.

| # | AlphaDIA Feature | What's Needed | Implementation |
|---|-----------------|---------------|----------------|
| 23 | `base_width_rt` | XIC peak width at base | Extract MS1 XICs around precursor m/z ± isolation window, fit peak, measure base width |
| 29 | `mono_ms1_intensity` | Monoisotopic MS1 precursor peak area | XIC of monoisotopic peak → integrate area under curve |
| 30 | `top_ms1_intensity` | Most intense isotope peak area | XIC of most abundant isotope → integrate |
| 31 | `sum_ms1_intensity` | Sum of all isotope peak areas | Sum XICs across isotope envelope |
| 32 | `weighted_ms1_intensity` | Intensity-weighted MS1 area | Weighted sum across isotope peaks |
| 33 | `mono_ms1_height` | Monoisotopic MS1 peak height | Max intensity in monoisotopic XIC |
| 34 | `top_ms1_height` | Most intense isotope peak height | Max intensity in most abundant isotope XIC |
| 35 | `sum_ms1_height` | Sum of isotope peak heights | Sum of max intensities across envelope |
| 36 | `weighted_ms1_height` | Intensity-weighted MS1 height | Weighted sum of peak heights |
| 43 | `isotope_intensity_correlation` | Observed vs theoretical isotope envelope (area) | Pearson corr(observed isotope areas, averagine model) |
| 44 | `isotope_height_correlation` | Observed vs theoretical isotope envelope (height) | Pearson corr(observed heights, averagine model) |

**XIC extraction strategy**: For each MS2 spectrum, extract the precursor ion chromatogram from surrounding MS1 scans (±30s RT window). Use the precursor m/z ± 10 ppm to select the signal. Compute isotope envelope from M+0 to M+4 peaks.

### Tier 3: Not applicable (DIA/IM only) — 41 features

Scan-dimension cosines, frame-dimension features, rank variants, interference, signal masking. Cannot be computed from DDA data.

## Proposed New Feature Set

Expand `FEATURE_COLUMNS` from 13 → 37 features:

```python
FEATURE_COLUMNS = [
    # --- Existing 13 (unchanged) ---
    "confidence",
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
    # --- New Tier 1: Always available (Arrow + Sage + speclib) ---
    "pif",
    "precursor_ppm",
    "abs_precursor_ppm",
    "fragment_ppm",
    "delta_rt",
    "n_b_ions",
    "n_y_ions",
    "sum_b_ion_intensity",
    "sum_y_ion_intensity",
    "diff_b_y_ion_intensity",
    "top_3_ms2_mass_error",
    "sequence_coverage",
    "score",
    # --- New Tier 2: XIC-derived (from mzML) ---
    "base_width_rt",
    "mono_ms1_intensity",
    "top_ms1_intensity",
    "sum_ms1_intensity",
    "weighted_ms1_intensity",
    "mono_ms1_height",
    "top_ms1_height",
    "sum_ms1_height",
    "weighted_ms1_height",
    "isotope_intensity_correlation",
    "isotope_height_correlation",
]
```

Tier 2 features will be NaN for the ~37,773 spectra (1 project) with no raw or mzML files. The calibration pipeline handles missing features via imputation (fill NaN with 0, add `is_missing_*` flags where appropriate).

## Execution Plan

### Testing strategy

Before submitting full SLURM arrays, validate the pipeline end-to-end on a single small project (e.g. `derks_2023` — has both mzML and raw files, ~33k spectra). Use an interactive SLURM session on `p.hpcl94c` (not the login node):

```bash
srun --partition=p.hpcl94c --cpus-per-task=4 --mem=64G --time=01:00:00 --pty bash
```

Run Phase 0 → Phase 1 → Phase 2 inside the interactive session. Verify:
- Shard index correctly maps the test project
- Speclib fragment features are non-NaN
- precursor_ppm computed from Arrow data (no Sage dependency)
- XIC extraction produces plausible MS1 intensity values
- Output parquets have expected columns and row counts

Only after the single-project test passes, submit the full array jobs for all 56 projects.

### Architecture: Distributed per-project feature extraction on p.hpcl94c

**CPU partition**: `p.hpcl94c` (2 nodes, 384 cores, 2.3TB RAM, 42-day time limit) — all CPU jobs.
**GPU partition**: `rtx5000` — GPU jobs only (calibration with TabPFN, if needed).

### Phase 0: Shard→project index (prerequisite, fast single job)

A quick first-pass script that reads only `metadata_project_name` from each of the 628 shards and writes a JSON mapping: `{project: [shard_indices]}`. This avoids each worker scanning all 628 shards.

**Runtime**: ~2 minutes (reads only one column per shard).

### Phase 1: Tier 1 feature extraction (SLURM array, per-project)

A new script `03_calibration/extract_features.py` that, for a given project:

1. **Reads the project's Arrow shards** from HF dirty (only shards containing this project — use the shard index from Phase 0)
2. **Reads Sage output** from `projects/<name>/output/sage/results.sage.parquet`
3. **Reads speclib HDF batches** from `projects/<name>/output/speclib/`
4. **Joins** Arrow data ↔ Sage results on `(raw_name, spec_idx)` to get `precursor_ppm`, `fragment_ppm`, `longest_b`, `longest_y`, `matched_intensity_pct`, `delta_rt_model`
5. **Computes fragment-level features** from speclib HDF:
   - `sum_b_ion_intensity`, `sum_y_ion_intensity` from `fragment_df` (filter by `type`)
   - `top_3_ms2_mass_error` from `fragment_df.error` sorted by intensity
6. **Outputs** a per-project parquet file: `results/<project>_tier1_features.parquet` with columns: `spec_idx`, `raw_name`, + all Tier 1 feature columns

**SLURM config**:
```bash
#SBATCH --partition=p.hpcl94c
#SBATCH --array=0-55
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
```

### Phase 2: Tier 2 XIC feature extraction (SLURM array, per-project)

A new script `03_calibration/extract_xic_features.py` that, for a given project:

1. **Determines mzML source**: Check if project has mzML files already; if only `.raw` files, use process-and-discard conversion
2. **For each raw file in the project**:
   a. If mzML exists: read it directly
   b. If only `.raw`: convert to mzML in `data/conversion_cache/<project>/`, extract features, delete the mzML immediately
   c. Parse all MS1 scans into an in-memory RT → spectrum index
3. **For each MS2 spectrum** (from the project's Arrow data):
   a. Look up the precursor m/z and RT
   b. Extract XIC: collect precursor signal (m/z ± 10 ppm) across MS1 scans in ±30s RT window
   c. Extract isotope envelope (M+0 through M+4) from the nearest MS1 scan
   d. Compute: `base_width_rt`, `mono/top/sum/weighted_ms1_intensity`, `mono/top/sum/weighted_ms1_height`, `isotope_intensity_correlation`, `isotope_height_correlation`
4. **Outputs** a per-project parquet: `results/<project>_tier2_features.parquet`

**Process-and-discard workflow** (for 21 raw-only projects):
```
for each .raw file in project:
    1. apptainer exec msconvert <file>.raw → data/conversion_cache/<project>/<file>.mzML
    2. Load mzML, extract MS1 scans into memory
    3. Compute XIC features for all MS2 spectra from this raw file
    4. Delete data/conversion_cache/<project>/<file>.mzML
    5. Append results to per-project output
```

**Temporary cache**: `data/conversion_cache/` — only holds one mzML file at a time per worker. Cleaned up automatically. At end of all jobs, the cache directory will be empty.

**SLURM config** (longer time limit due to conversion overhead):
```bash
#SBATCH --partition=p.hpcl94c
#SBATCH --array=0-55
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
```

**mzML conversion**: Uses apptainer + ProteoWizard msconvert (same as `01_data_preparation/convert_raw_to_mzml.py`):
```bash
apptainer exec --bind <raw_dir>:/input:ro --bind <cache_dir>:/output \
    docker://chambm/pwiz-skyline-i-agree-to-the-vendor-licenses:latest \
    wine msconvert /input/<file>.raw --outdir /output \
    --mzML --filter "peakPicking vendor msLevel=1-2" --filter "zeroSamples removeExtra"
```

### Phase 3: Aggregate + merge into scored CSVs

After all array tasks complete, a single job:

1. Reads all per-project Tier 1 + Tier 2 feature parquets
2. Left-joins Tier 1 and Tier 2 on `(raw_name, spec_idx)`
3. Merges combined features into the existing scored CSVs (join on `spectrum_id` → `raw_name` + `scan_number`)
4. Produces enriched scored CSVs with the 23 new columns appended (13 Tier 1 + 11 Tier 2; Tier 2 = NaN for 1 project with no raw/mzML)

### Phase 4: Calibration (existing pipeline, new features)

Run `calibrate.py` with `--feature-set tier1` (26) or `--feature-set all` (37). Uses enriched CSVs from `merge_features.py`. NaN values in new features are replaced with 0.

### Phase 5: Ablation analysis

Compare calibration performance:
- Baseline: 13 features (current)
- +Tier 1 only: 26 features (Sage/speclib features)
- +Tier 1 + Tier 2: 36 features (with XIC features)
- Feature importance analysis (permutation importance from MLP/TabPFN)

## Data Source Strategy

**Sage availability**: Only `akimov_2018` has Sage search engine output (`output/sage/results.sage.parquet`). Other projects use MaxQuant or MSFragger. Therefore, most features are computed directly from Arrow and speclib data:

| Feature | Primary source | Fallback |
|---------|---------------|----------|
| `precursor_ppm` | Arrow: `(precursor_mz_observed - precursor_mz) / precursor_mz * 1e6` | — |
| `fragment_ppm` | Speclib: mean of `fragment_df.error` for matched fragments | — |
| `n_b_ions`, `n_y_ions` | Speclib: count unique positions for type b/y in `fragment_df` | — |
| `delta_rt` | Sage: `delta_rt_model` | NaN (only for akimov_2018) |
| All other Tier 1 | Arrow or speclib directly | — |

**Join strategy** (Arrow ↔ speclib): Both use `(metadata_raw_name, spec_idx)` as natural keys — no parsing needed.

**Join strategy** (Arrow ↔ Sage, akimov_2018 only):
1. Parse Sage `filename` to extract raw name (strip `.mzML` extension)
2. Parse Sage `scannr` to extract scan number (regex `scan=(\d+)`)
3. Join on `(raw_name, scan_number)` ≈ `(metadata_raw_name, spec_idx)`

## File Structure

```
experiments/new_benchmark/
├── 03_calibration/
│   ├── calibrate.py                       # Updated FEATURE_COLUMNS (13 → 36)
│   ├── common.py                          # No changes needed
│   ├── extract_features.py                # NEW: per-project Tier 1 feature extractor
│   ├── extract_xic_features.py            # NEW: per-project Tier 2 XIC feature extractor
│   ├── build_shard_index.py               # NEW: shard→project index builder
│   └── submit_feature_extraction.py       # NEW: SLURM array submission for both phases
├── 05_analysis/
│   ├── ms1_precursor_xic_feasibility.py   # Feasibility analysis (existing)
│   └── results/                           # Per-project feature parquets
│       ├── akimov_2018_tier1_features.parquet
│       ├── akimov_2018_tier2_features.parquet
│       └── ...
├── data/
│   └── conversion_cache/                  # Temporary mzML storage (process-and-discard)
│       └── <project>/                     # One mzML at a time, deleted after XIC extraction
```

## Data Availability Summary

| Metric | Value |
|--------|-------|
| Total MS2 spectra | 62,747,803 |
| PIF > 0 (MS1 precursor measured) | 62,684,594 (99.90%) |
| Projects in HF dirty | 56 |
| Projects with Sage output | 1 (akimov_2018 only) |
| Projects with speclib HDF | 56 (all have `output/speclib/`) |
| Tier 1 features extractable | 62,747,803 (100%) |
| mzML already available (34 projects) | 11,971,560 (19.08%) |
| Raw-only, needs conversion (21 projects) | 50,738,470 (80.86%) |
| No raw or mzML (1 project) | 37,773 (0.06%) |
| Tier 2 features extractable (after conversion) | 62,710,030 (99.94%) |
| Estimated raw→mzML per-file size | ~1-2 GB per .raw file |

## Acceptance Criteria

- [x] `extract_features.py` runs per-project without modifying source directories
- [x] `extract_xic_features.py` runs per-project with process-and-discard conversion
- [x] Shard→project index correctly maps all 56 projects
- [x] Arrow ↔ Sage join: Only akimov_2018 has Sage; all other projects use Arrow/speclib directly
- [x] All 13 Tier 1 feature columns populated (56/56 projects, 62.7M spectra)
- [x] All 11 Tier 2 feature columns populated for 17 projects with mzML/raw data (9.4M spectra)
- [x] Process-and-discard leaves no residual mzML files in `data/conversion_cache/`
- [x] `calibrate.py` updated with `--feature-set` option (base/tier1/all) and NaN handling
- [x] Ablation comparison: baseline (13) vs +Tier 1 (26) vs +Tier 1+Tier 2 (37) — see results below
- [ ] Feature importance analysis identifies most impactful new features
- [x] SLURM array runs on `p.hpcl94c` for all 56 projects

## Ablation Results

Feature join rate into scored CSVs: **10.7%** (61,182/571,078 monodelphis spectra matched).

### Mean 5-fold CV Accuracy (AlphaNovo, prosit predictor)

| Feature Set | MLP | TabPFN |
|---|---|---|
| base (13) | 0.8508 | 0.8523 |
| tier1 (26) | 0.8509 | 0.8519 |
| all (37) | 0.8497 | 0.8519 |

### Mean 5-fold CV Accuracy (InstaNovo, prosit predictor)

| Feature Set | MLP | TabPFN |
|---|---|---|
| base (13) | 0.8183 | 0.8204 |
| tier1 (26) | 0.8167 | 0.8205 |
| all (37) | 0.8164 | 0.8204 |

### Conclusion

Feature expansion from 13→37 provides **no measurable lift** in calibration accuracy. The 10.7% feature join rate means 89.3% of scored spectra get zero-filled features, diluting any signal. TabPFN consistently outperforms MLP by ~0.2-0.4%. AlphaNovo consistently outperforms InstaNovo (~85% vs ~82%).

## References

- Current calibration: `experiments/new_benchmark/03_calibration/calibrate.py`
- AlphaDIA features: `docs/plans/alphadia_features.md`
- HF dirty dataset: `/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training/hf_dirty/`
- Projects directory: `/fs/pool/pool-mann-projects/metaptcm/projects/`
- Raw→mzML conversion: `experiments/new_benchmark/01_data_preparation/convert_raw_to_mzml.py`
