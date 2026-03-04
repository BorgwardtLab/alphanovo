# AlphaDIA Classifier Features

Complete list of 71 features used by AlphaDIA's MLP classifier for FDR estimation in DIA proteomics. Features are extracted for each candidate precursor-spectrum match (peak group) and used to discriminate targets from decoys.

Source: [`alphadia/workflow/peptidecentric/utils.py`](https://github.com/MannLabs/alphadia/blob/main/alphadia/workflow/peptidecentric/utils.py)

**Availability key:**
- **Both** — concept directly available in DDA and DIA (though implementation details may differ)
- **DIA** — requires DIA chromatographic extraction (multiple scans per precursor, fragment XICs across the RT dimension)
- **IM** — requires ion mobility separation (diaPASEF on timsTOF)

---

## Spectral Matching — Cosine Similarity (Raw Scores)

These measure how well the extracted DIA signal matches the expected spectral library pattern. "Scan" refers to the RT dimension, "frame" refers to the ion mobility dimension. "Reference" means comparison against the library spectrum; "template" means comparison against a predicted/idealized elution profile.

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 1 | `reference_intensity_correlation` | Pearson correlation between observed and library fragment ion intensities | Both |
| 2 | `mean_reference_scan_cosine` | Mean cosine similarity between observed and library spectra across RT scans | DIA |
| 3 | `top3_reference_scan_cosine` | Cosine similarity using only the top 3 most intense fragments (RT dimension) | DIA |
| 4 | `mean_reference_frame_cosine` | Mean cosine similarity between observed and library spectra across ion mobility frames | IM |
| 5 | `top3_reference_frame_cosine` | Cosine similarity using only the top 3 most intense fragments (mobility dimension) | IM |
| 6 | `mean_reference_template_scan_cosine` | Mean cosine similarity against the template elution profile (RT dimension) | DIA |
| 7 | `mean_reference_template_frame_cosine` | Mean cosine similarity against the template elution profile (mobility dimension) | IM |

## Spectral Matching — Rank Variants

Same underlying metrics as above, but expressed as the rank of this candidate among all competing candidates for the same elution group. A rank of 1 means this candidate had the best score. Ranks provide relative quality information — how does this candidate compare to alternatives?

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 8 | `mean_reference_template_frame_cosine_rank` | Rank of template frame cosine among competing candidates | IM |
| 9 | `mean_reference_template_scan_cosine_rank` | Rank of template scan cosine among competing candidates | DIA |
| 10 | `mean_reference_frame_cosine_rank` | Rank of reference frame cosine among competing candidates | IM |
| 11 | `mean_reference_scan_cosine_rank` | Rank of reference scan cosine among competing candidates | DIA |
| 12 | `reference_intensity_correlation_rank` | Rank of intensity correlation among competing candidates | DIA |
| 13 | `top3_b_ion_correlation_rank` | Rank of b-ion correlation among competing candidates | DIA |
| 14 | `top3_y_ion_correlation_rank` | Rank of y-ion correlation among competing candidates | DIA |
| 15 | `top3_frame_correlation_rank` | Rank of top-3 frame correlation among competing candidates | IM |
| 16 | `fragment_frame_correlation_rank` | Rank of fragment frame correlation among competing candidates | IM |

## MS1-Level Ranks

Ranks for MS1 precursor-level features among competing candidates.

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 17 | `weighted_ms1_intensity_rank` | Rank of weighted MS1 precursor intensity | DIA |
| 18 | `isotope_intensity_correlation_rank` | Rank of isotope envelope intensity match | DIA |
| 19 | `isotope_pattern_correlation_rank` | Rank of isotope pattern correlation | DIA |
| 20 | `mono_ms1_intensity_rank` | Rank of monoisotopic MS1 intensity | DIA |
| 21 | `weighted_mass_error_rank` | Rank of precursor mass error | DIA |

## Chromatographic / Peak Shape

Features describing the elution profile quality and observed chromatographic properties.

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 22 | `base_width_mobility` | Peak width at base in the ion mobility dimension (wider = lower quality) | IM |
| 23 | `base_width_rt` | Peak width at base in the RT dimension | Both |
| 24 | `rt_observed` | Observed retention time of the peak apex | Both |
| 25 | `delta_rt` | Difference between observed and expected retention time | Both |
| 26 | `mobility_observed` | Observed ion mobility of the peak apex | IM |
| 27 | `cycle_fwhm` | Full width at half maximum of the peak in DIA cycles (RT resolution) | DIA |
| 28 | `mobility_fwhm` | Full width at half maximum of the peak in the mobility dimension | IM |

## MS1 Precursor Intensity

Measures of the precursor ion signal intensity at the MS1 level. Multiple aggregation methods capture different aspects of signal quality.

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 29 | `mono_ms1_intensity` | Intensity of the monoisotopic precursor peak (area under curve) | Both |
| 30 | `top_ms1_intensity` | Intensity of the most intense isotope peak | Both |
| 31 | `sum_ms1_intensity` | Sum of all isotope peak intensities | Both |
| 32 | `weighted_ms1_intensity` | Intensity-weighted combination across isotope peaks | Both |

## MS1 Precursor Height

Same as intensity features but using peak height (apex) rather than area. Height is less affected by peak shape distortions.

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 33 | `mono_ms1_height` | Height of the monoisotopic precursor peak | Both |
| 34 | `top_ms1_height` | Height of the most intense isotope peak | Both |
| 35 | `sum_ms1_height` | Sum of all isotope peak heights | Both |
| 36 | `weighted_ms1_height` | Intensity-weighted combination of isotope peak heights | Both |

## Mass Accuracy

How close observed m/z values are to theoretical. Good matches have near-zero mass error.

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 37 | `weighted_mass_deviation` | Absolute weighted mass deviation across fragments (always positive) | Both |
| 38 | `weighted_mass_error` | Signed weighted mass error across fragments (can be positive or negative) | Both |
| 39 | `mz_library` | Library (theoretical) m/z of the precursor | Both |
| 40 | `mz_observed` | Observed m/z of the precursor | Both |
| 41 | `top_3_ms2_mass_error` | Mass error of the top 3 most intense MS2 fragment ions | Both |
| 42 | `mean_ms2_mass_error` | Mean mass error across all matched MS2 fragment ions | Both |

## Isotope Envelope

How well the observed precursor isotope pattern matches the theoretical distribution. Good identifications show high correlation.

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 43 | `isotope_intensity_correlation` | Correlation between observed and theoretical isotope envelope (area-based) | Both |
| 44 | `isotope_height_correlation` | Correlation between observed and theoretical isotope envelope (height-based) | Both |

## Fragment Ion Correlations

Correlation-based measures of fragment ion chromatographic co-elution. Fragments from the same peptide should co-elute perfectly.

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 45 | `fragment_scan_correlation` | Correlation of fragment ion elution profiles across RT scans | DIA |
| 46 | `top3_scan_correlation` | Correlation using only the top 3 fragments (RT dimension) | DIA |
| 47 | `fragment_frame_correlation` | Correlation of fragment ion elution profiles across mobility frames | IM |
| 48 | `top3_frame_correlation` | Correlation using only the top 3 fragments (mobility dimension) | IM |
| 49 | `template_scan_correlation` | Correlation of fragment profiles against template (RT dimension) | DIA |
| 50 | `template_frame_correlation` | Correlation of fragment profiles against template (mobility dimension) | IM |
| 51 | `top3_b_ion_correlation` | Co-elution correlation of the top 3 b-series ions | DIA |
| 52 | `top3_y_ion_correlation` | Co-elution correlation of the top 3 y-series ions | DIA |

## Fragment Ion Series Completeness

Properties of the matched b- and y-ion series. More complete ion series and balanced b/y ratios suggest higher confidence.

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 53 | `sum_b_ion_intensity` | Total intensity of all matched b-ions | Both |
| 54 | `sum_y_ion_intensity` | Total intensity of all matched y-ions | Both |
| 55 | `diff_b_y_ion_intensity` | Absolute difference between b- and y-ion total intensities | Both |
| 56 | `n_b_ions` | Number of matched b-ions | Both |
| 57 | `n_y_ions` | Number of matched y-ions | Both |

## Intensity / Height Fraction & Correlation

How much of the total observed signal can be explained by the library-predicted fragments. Higher fractions mean less unexplained signal (less interference).

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 58 | `n_observations` | Number of scans/frames in which this peak group was observed | DIA |
| 59 | `intensity_correlation` | Correlation between observed and expected fragment intensities | Both |
| 60 | `height_correlation` | Correlation between observed and expected fragment heights | Both |
| 61 | `intensity_fraction` | Fraction of total observed intensity explained by library fragments | Both |
| 62 | `height_fraction` | Fraction of total observed height explained by library fragments | Both |
| 63 | `intensity_fraction_weighted` | Weighted intensity fraction (emphasizing higher-quality observations) | Both |
| 64 | `height_fraction_weighted` | Weighted height fraction | Both |
| 65 | `mean_observation_score` | Mean quality score across all observations of this peak group | DIA |

## Signal Masking

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 66 | `f_masked` | Fraction of the expected signal that is masked/missing (e.g., due to DIA window edges or saturation) | DIA |

## Interference / Overlapping Signals

Features quantifying contamination from co-isolated precursors in the same DIA window. High interference reduces identification confidence.

| # | Feature | Description | Availability |
|---|---------|-------------|:------------:|
| 67 | `n_overlapping` | Number of other precursors with overlapping isolation windows | DIA |
| 68 | `mean_overlapping_intensity` | Mean intensity of overlapping/interfering precursors | DIA |
| 69 | `mean_overlapping_mass_error` | Mean mass error of overlapping precursor signals | DIA |

---

## Summary by Availability

| Category | Count | Features |
|----------|:-----:|----------|
| **Both (DDA & DIA)** | 30 | MS1 intensity/height (#29–36), mass accuracy (#37–42), isotope envelope (#43–44), fragment ion series (#53–57), intensity/height fractions (#59–64), plus `reference_intensity_correlation`, `base_width_rt`, `rt_observed`, `delta_rt` |
| **DIA-specific** | 25 | Scan-dimension cosines (#2–3, 6), scan-dimension ranks (#9, 11–14), MS1-level ranks (#17–21), scan-dimension co-elution (#45–46, 49, 51–52), `cycle_fwhm`, `n_observations`, `mean_observation_score`, `f_masked`, interference (#67–69) |
| **IM-specific (diaPASEF)** | 16 | Frame-dimension cosines (#4–5, 7), frame-dimension ranks (#8, 10, 15–16), mobility features (#22, 26, 28), frame co-elution (#47–48, 50) |

## Notes

- The `_rank` features express the same underlying metric as a rank among competing candidates for the same elution group. This gives the classifier relative information (how good is this match vs. alternatives?) in addition to absolute quality scores. DDA has an analogous concept in Percolator's "delta score" (difference between best and second-best candidate), but AlphaDIA's ranking across an elution group of co-isolated precursors is DIA-specific.
- Features marked "Both" mean the **concept** is available in DDA — the actual implementation would differ. For example, `intensity_fraction` in DIA measures how much of the multiplexed signal is explained; in DDA, this would measure how much of the isolated spectrum is explained. Same idea, different context.
- Features 24 (`rt_observed`), 26 (`mobility_observed`), 39 (`mz_library`), and 40 (`mz_observed`) are not direct quality indicators but provide context about where in the analytical space the identification occurred. The classifier can learn region-specific quality patterns from these.
- The IM features are more precisely **diaPASEF-specific** (timsTOF with trapped ion mobility). Other DIA platforms (e.g., Orbitrap with FAIMS) would not have these unless they provide a continuous mobility dimension.
- AlphaDIA's `scoring.py` defines a smaller `DEFAULT_FEATURE_COLUMNS` subset that omits the rank variants and some cosine similarities. The full 71-feature set above is what the peptide-centric workflow passes to the FDR classifier.
  - All features are computed per candidate peak group before being passed to the MLP (architecture: BatchNorm → [100, 50, 20, 5] hidden layers with ReLU + dropout → softmax). The classifier is trained with targets (y=0) vs. decoys (y=1) and uses BCE loss.
