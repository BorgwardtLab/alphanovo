# De Novo Peptide Sequencing Benchmark

This folder contains scripts for benchmarking de novo peptide sequencing models (AlphaNovo, InstaNovo) using FDR-based evaluation with FASTA proteome matching as ground truth.

## Directory Structure

```
experiments/new_benchmark/
├── README.md                              # This file
├── pyproject.toml                         # Dependencies (winnow-fdr, instanovo)
│
├── 00_simulation/                         # Simulation & synthetic data
│   ├── generate_benchmark_data.py         # Generate synthetic benchmark data
│   └── simulate_benchmark.py              # Benchmark simulation utilities
│
├── 01_data_preparation/                   # Step 1: Data conversion
│   ├── convert_raw_to_mzml.py             # Thermo RAW → mzML
│   ├── convert_mzml_to_parquet.py         # mzML → Parquet
│   └── alphapeptdeep_features.py          # AlphaPeptDeep utilities
│
├── 02_model_inference/                    # Step 2: De novo inference
│   ├── submit_alphanovo_parallel.py       # Parallel AlphaNovo with beam features
│   ├── submit_instanovo_pipeline.py       # InstaNovo inference
│   └── submit_benchmark_pipeline.py       # Full pipeline submission
│
├── 03_winnow_scoring/                     # Step 3: Spectral calibration
│   ├── run_winnow_with_spectra.py         # AlphaNovo calibration with spectra
│   ├── run_instanovo_with_spectra.py      # InstaNovo calibration with spectra
│   ├── submit_winnow_with_spectra.py      # Submit AlphaNovo calibration jobs
│   ├── submit_instanovo_spectra.py        # Submit InstaNovo calibration jobs
│   └── convert_alphanovo_to_winnow.py     # Data format conversion
│
├── 04_fdr_estimation/                     # Step 4: FDR analysis
│   └── final_analysis.py                  # Comprehensive FDR analysis & plots
│
├── 05_analysis/                           # Step 5: Score distribution plots
│   └── plot_fasta_mapping_scores.py       # FASTA mapping score distributions
│
├── docs/                                  # Additional documentation
└── slides/                                # Presentation materials
```

---

## Quick Start

```bash
cd experiments/new_benchmark
uv sync
```

## Pipeline Overview

### Step 1: Data Preparation

Convert raw mass spectrometry data to HDF format for processing.

```bash
# RAW → mzML (requires ThermoRawFileParser)
uv run python 01_data_preparation/convert_raw_to_mzml.py convert \
    --input-dir /path/to/raw_files \
    --output-dir /path/to/mzml_output

# mzML → Parquet/HDF
uv run python 01_data_preparation/convert_mzml_to_parquet.py \
    --mzml-dir /path/to/mzml \
    --output /path/to/spectra.parquet
```

### Step 2: Model Inference

Run de novo sequencing models with beam search features.

```bash
# AlphaNovo with beam features (parallel SLURM jobs)
uv run python 02_model_inference/submit_alphanovo_parallel.py submit-all \
    --partitions p.hpcl8,p.hpcl91,p.hpcl94g \
    --batch-size 32

# InstaNovo
uv run python 02_model_inference/submit_instanovo_pipeline.py submit-all
```

### Step 3: Spectral Calibration (Winnow + AlphaPeptDeep)

Calibrate confidence scores using MS2 spectral matching via AlphaPeptDeep.

```bash
# AlphaNovo calibration with spectral angles
uv run python 03_winnow_scoring/submit_winnow_with_spectra.py submit

# InstaNovo calibration with spectral angles
uv run python 03_winnow_scoring/submit_instanovo_spectra.py submit
```

**Output columns:**
- `calibrated_confidence` - Winnow-calibrated score
- `alphapeptdeep_spectral_angle` - MS2 spectral similarity (0-1)
- `beam_margin` - log-prob difference between top-1 and top-2 predictions

### Step 4: FDR Analysis & Plots

Generate comprehensive FDR analysis comparing AlphaNovo and InstaNovo.

```bash
# Generate final_fdr_analysis.pdf (4x4 comparison plot)
uv run python 04_fdr_estimation/final_analysis.py
```

**Plot contents:**
- Row 1: Score distributions (raw, calibrated, beam margin, spectral angle)
- Row 2: FDR curves by score type, feature discrimination comparison
- Row 3: Unique peptide counts vs threshold
- Row 4: Summary statistics and model overlap

### Step 5: Score Distribution Plots

Generate score distributions comparing FASTA-matched vs non-matched peptides.

```bash
# Generate fasta_mapping_score_distributions.pdf
uv run python 05_analysis/plot_fasta_mapping_scores.py
```

**Plot contents (2x4 grid):**
- Row 1: AlphaNovo (raw, calibrated, spectral angle, beam margin)
- Row 2: InstaNovo (raw, calibrated, spectral angle, beam margin)

---

## Key Concepts

### FASTA Proteome Matching (Ground Truth)

Predictions are matched against the proteome FASTA using the Aho-Corasick algorithm for fast substring search. Peptides found in the proteome are considered more likely correct.

**Caveat:** This is conservative for de novo sequencing - many correct predictions (novel peptides, PTMs, mutations) may not match the database.

### Feature Discrimination

Features are evaluated by their **match/non-match ratio** - how much higher the mean score is for FASTA-matched vs non-matched predictions:

| Feature | AlphaNovo | InstaNovo | Interpretation |
|---------|-----------|-----------|----------------|
| Beam Margin | ~5.7x | ~3.5x | Best discriminator |
| Calibrated | ~2.1x | ~1.8x | Good |
| Raw Score | ~2.0x | ~1.7x | Baseline |
| Spectral Angle | ~1.4x | ~1.4x | Weak discriminator |

### Beam Margin

The difference in log-probability between top-1 and top-2 beam search predictions. Higher margin indicates the model strongly prefers its top choice. This is the most discriminative feature for both models.

### Calibrated Confidence

Winnow-recalibrated score that combines raw model confidence with spectral features (spectral angle, ion matches) to produce more accurate probability estimates.

---

## Data Requirements

**Input data (in `data/monodelphis/`):**
- `hdf/` - HDF spectral files
- `*.fasta` - Proteome FASTA file
- `raw_data/` - Raw MS files (optional)

**Generated data:**
- `winnow_beam_with_spectra/` - AlphaNovo calibrated predictions
- `instanovo_with_spectra/` - InstaNovo calibrated predictions
- `cache/` - FASTA mapping cache (parquet files)
- `plots/` - Final output plots

---

## Output Files

### Plots

| File | Description |
|------|-------------|
| `plots/final_fdr_analysis.pdf` | 4x4 FDR comparison (AlphaNovo vs InstaNovo) |
| `plots/fasta_mapping_score_distributions.pdf` | 2x4 score distributions by FASTA match status |

### Filtered Predictions

| File | Description |
|------|-------------|
| `final_filtered/high_confidence.csv` | Raw score ≥ 0.7 AND beam margin ≥ 0.3 |
| `final_filtered/very_high_confidence.csv` | Raw score ≥ 0.9 |
| `final_filtered/spectral_validated.csv` | Raw score ≥ 0.7 AND spectral angle ≥ 0.3 |
