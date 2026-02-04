# De Novo Peptide Sequencing Benchmark

## Overview

This benchmark evaluates de novo peptide sequencing methods on *Monodelphis domestica* (opossum) proteomics data, comparing AlphaNovo and InstaNovo using FASTA proteome matching as ground truth and Winnow spectral calibration.

---

## 1. Dataset

| Property | Value |
|----------|-------|
| Organism | *Monodelphis domestica* (gray short-tailed opossum) |
| Enzymes | Chymotrypsin, Elastase, Proteinase K |
| Spectra files | 23 HDF files |
| Total spectra | 571,078 |
| FASTA proteins | 36,979 |
| FASTA size | 22.7M amino acids |

---

## 2. Ground Truth: FASTA Proteome Matching

Predictions are matched against the proteome FASTA using Aho-Corasick substring search. Peptides found in the proteome are considered more likely correct.

**Match Rates:**
| Model | FASTA Matches | Match Rate |
|-------|---------------|------------|
| AlphaNovo | 172,567 | 30.2% |
| InstaNovo | 191,345 | 33.5% |

**Caveat:** This is conservative - many correct predictions (novel peptides, PTMs, mutations) may not match the database.

---

## 3. Feature Analysis

### 3.1 Scoring Features

| Feature | Description | Range |
|---------|-------------|-------|
| Raw Score | Model output confidence | 0-1 |
| Calibrated Score | Winnow-calibrated confidence | 0-1 |
| Beam Margin | log(P(top-1)) - log(P(top-2)) | -1 to 2+ |
| Spectral Angle | MS2 similarity (AlphaPeptDeep) | 0-1 |

### 3.2 Feature Discrimination Power

The **match/non-match ratio** measures how much higher the mean score is for FASTA-matched vs non-matched predictions:

| Feature | AlphaNovo | InstaNovo | Interpretation |
|---------|-----------|-----------|----------------|
| **Beam Margin** | **5.71x** | **3.47x** | Best discriminator |
| Calibrated | 2.14x | 1.78x | Good |
| Raw Score | 2.03x | 1.69x | Baseline |
| Spectral Angle | 1.41x | 1.37x | Weak |

**Key Finding:** Beam margin is the most discriminative feature for both models.

### 3.3 Feature Statistics

**AlphaNovo:**
| Feature | Mean | Std | Range |
|---------|------|-----|-------|
| Raw Score | 0.516 | 0.333 | [0.03, 0.99] |
| Beam Margin | 0.165 | 0.413 | [-1.0, 2.1] |
| Calibrated | 0.324 | 0.237 | [0.01, 0.99] |
| Spectral Angle | 0.225 | 0.300 | [0.0, 1.0] |

**InstaNovo:**
| Feature | Mean | Std | Range |
|---------|------|-----|-------|
| Raw Score | 0.666 | 0.308 | [0.0, 1.0] |
| Beam Margin | 1.804 | 4.960 | [-52, 57] |
| Calibrated | 0.422 | 0.234 | [0.0, 1.0] |
| Spectral Angle | 0.245 | 0.304 | [0.0, 1.0] |

---

## 4. Results

### 4.1 Unique Peptides at Score Thresholds

| Threshold | AlphaNovo (all) | AlphaNovo (matched) | InstaNovo (all) | InstaNovo (matched) |
|-----------|-----------------|---------------------|-----------------|---------------------|
| ≥ 0.5 | 316K | 62K (20%) | 355K | 70K (20%) |
| ≥ 0.7 | 198K | 60K (30%) | 289K | 66K (23%) |
| ≥ 0.9 | 150K | 55K (37%) | 234K | 59K (25%) |

### 4.2 Filtering Performance

| Filter | Predictions | Match Rate |
|--------|-------------|------------|
| Raw ≥ 0.7 + Beam Margin ≥ 0.3 | 116,935 | **77.7%** |
| Raw ≥ 0.9 | 197,846 | 74.1% |
| Raw ≥ 0.7 + Spectral ≥ 0.3 | 112,844 | 63.7% |

**Recommendation:** Use raw score ≥ 0.7 + beam margin ≥ 0.3 for highest match rate.

### 4.3 Model Overlap (at score ≥ 0.7)

| Category | Unique Peptides |
|----------|-----------------|
| AlphaNovo only | ~48K |
| Both models | ~150K |
| InstaNovo only | ~139K |
| **Total unique** | ~337K |

---

## 5. Key Findings

### 5.1 Beam Margin is the Best Discriminator

- AlphaNovo: 5.71x match/non-match ratio
- InstaNovo: 3.47x match/non-match ratio
- Much better than spectral angle (1.4x)
- No additional computation needed

### 5.2 Bimodal Beam Margin Distribution (AlphaNovo)

The beam margin distribution shows two modes:
- **Left peak (~0):** Model uncertain between alternatives
- **Right peak (~0.3-0.5):** Model confident in top choice
- Matched peptides dominate the high-margin mode

### 5.3 Spectral Angle is a Weak Discriminator

- Similar distributions for matched vs non-matched (1.4x ratio)
- Partial correctness explains overlap
- Not recommended as primary filter

### 5.4 Calibration Compresses Overconfident Predictions

- Winnow calibration maps 0.9-1.0 raw scores to 0.3-0.6
- Creates better-calibrated probabilities
- Still less discriminative than beam margin

---

## 6. Output Files

### Data Directory Structure

```
data/monodelphis/
├── 7_uniprotkb_*.fasta              # Proteome database
├── cache/                            # FASTA mapping cache
│   ├── alphanovo_raw_with_fasta_mapping.parquet
│   └── instanovo_raw_with_fasta_mapping.parquet
├── hdf/                              # Source HDF spectra (23 files)
├── raw_data/                         # Source .raw files
├── predictions_beam/                 # AlphaNovo predictions with beam
├── winnow_beam_with_spectra/         # AlphaNovo calibrated
├── instanovo_with_spectra/           # InstaNovo calibrated
├── final_filtered/                   # Filtered prediction sets
│   ├── high_confidence.csv           # score ≥ 0.7 + margin ≥ 0.3
│   ├── very_high_confidence.csv      # score ≥ 0.9
│   └── spectral_validated.csv        # score ≥ 0.7 + spectral ≥ 0.3
└── plots/                            # Output plots
    ├── final_fdr_analysis.pdf        # 4x4 comparison plot
    └── fasta_mapping_score_distributions.pdf  # 2x4 score distributions
```

---

## 7. Reproducibility

### Running the Full Benchmark

```bash
cd experiments/new_benchmark

# 1. Run de novo inference with beam features
uv run python 02_model_inference/submit_alphanovo_parallel.py submit-all
uv run python 02_model_inference/submit_instanovo_pipeline.py submit-all

# 2. Run Winnow calibration with spectral angles
uv run python 03_winnow_scoring/submit_winnow_with_spectra.py submit
uv run python 03_winnow_scoring/submit_instanovo_spectra.py submit

# 3. Generate analysis plots
uv run python 04_fdr_estimation/final_analysis.py
uv run python 05_analysis/plot_fasta_mapping_scores.py
```

---

## 8. References

1. **Winnow**: Wilhelm, M. et al. "Winnow: A calibration framework for de novo peptide sequencing." *bioRxiv* (2024).

2. **AlphaPeptDeep**: Zeng, W. et al. "AlphaPeptDeep: A modular deep learning framework for proteomics." *Nature Communications* (2022).

3. **Aho-Corasick**: Aho, A.V. & Corasick, M.J. "Efficient string matching: An aid to bibliographic search." *Communications of the ACM* (1975).
