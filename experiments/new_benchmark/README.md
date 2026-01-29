# New Benchmark Experiment

This folder contains scripts for benchmarking de novo peptide sequencing models using a novel FDR-based evaluation methodology. The benchmark compares de novo models (AlphaNovo, InstaNovo) against database search engines using target-decoy competition for FDR estimation.

## Overview

The benchmark answers the question: "What can we confidently identify from this measurement run?" rather than "How closely can we match search engine results?". This provides a fair comparison where models aren't rewarded for mimicking search engine biases.

## Directory Structure

```
experiments/new_benchmark/
├── README.md                        # This file
├── pyproject.toml                   # Dependencies (winnow-fdr, instanovo, etc.)
├── .venv/                           # Virtual environment with winnow-fdr
│
├── scripts/                         # Python scripts for data processing
│   ├── generate_benchmark_data.py   # Generate toy benchmark data
│   ├── simulate_benchmark.py        # FDR benchmark on simulated data
│   ├── run_real_benchmark.py        # FDR benchmark on real search results
│   ├── winnow_scoring.py            # HDF → Winnow format conversion utilities
│   ├── run_winnow.py                # CLI wrapper for Winnow scoring
│   ├── run_winnow_local.py          # Winnow without Prosit features
│   └── winnow_calibrate_only.py     # Winnow calibration (no FDR filtering)
│
├── jobs/                            # SLURM job scripts and submission tools
│   ├── run_koina_server.sh          # SLURM script to run local Koina server
│   ├── submit_winnow_calibration.sh # Winnow calibration for AlphaNovo
│   ├── submit_winnow_search_engine.sh # Winnow calibration for search engine
│   ├── submit_winnow_jobs.sh        # Combined Winnow job script
│   ├── submit_winnow_pipeline.py    # Full Winnow scoring pipeline
│   ├── submit_alphanovo_pipeline.py # AlphaNovo: mzML → HDF → predictions
│   ├── submit_alphanovo_parallel.py # AlphaNovo: parallel (1 job per file)
│   ├── submit_instanovo_pipeline.py # InstaNovo: RAW → mzML → predictions
│   ├── submit_benchmark_pipeline.py # Full TDA benchmark pipeline
│   └── resubmit_failed.sh           # Resubmit failed SLURM jobs
│
└── utils/                           # Utility scripts for data conversion
    ├── convert_raw_to_mzml.py       # Thermo RAW → mzML (via msconvert/apptainer)
    ├── convert_mzml_to_parquet.py   # mzML → Parquet (for Winnow)
    └── filter_for_prosit.py         # Filter predictions for Prosit compatibility
```

---

## Stage 1: Data Conversion

Scripts to convert mass spectrometry data between formats. Located in `utils/`.

### utils/convert_raw_to_mzml.py

Converts Thermo RAW files to mzML using ProteoWizard's msconvert via apptainer/singularity.

```bash
uv run python utils/convert_raw_to_mzml.py convert \
    --input-dir /path/to/raw_files \
    --output-dir /path/to/mzml_output
```

### utils/convert_mzml_to_parquet.py

Converts mzML files to Parquet format for Winnow. Uses pyteomics to extract MS2 spectra.

```bash
uv run python utils/convert_mzml_to_parquet.py \
    --mzml-dir /path/to/mzml \
    --output /path/to/spectra.parquet
```

**Output schema:**
- `spectrum_id`: Unique identifier (format: `{experiment_name}:{scan_number}`)
- `precursor_mz`, `precursor_charge`, `precursor_mass`
- `mz_array`, `intensity_array`: Fragment peaks
- `retention_time`, `scan_number`, `experiment_name`

---

## Stage 2: Simulation & Benchmarking

Scripts for FDR-based benchmarking methodology. Located in `scripts/`.

### scripts/generate_benchmark_data.py

Generates toy benchmark data with simulated de novo models and search engines.

```bash
uv run python scripts/generate_benchmark_data.py
```

**Simulated approaches:**
- `denovo1`, `denovo2`, `denovo3`: De novo models with varying accuracy
- `search`: Database search engine (only predicts for in-library peptides)

**Output columns:**
- `spec_id`, `true_sequence`, `in_target_library`
- `approach`, `predicted_sequence`, `sequence_coverage`, `confidence_score`

### scripts/simulate_benchmark.py

Runs FDR estimation on simulated data using target-decoy competition.

```bash
uv run python scripts/simulate_benchmark.py
```

**FDR control methods:**
1. **Score Threshold Filtering**: Find lowest threshold achieving target FDR
2. **Q-value Filtering**: Accept predictions where q-value <= target FDR

### scripts/run_real_benchmark.py

Runs FDR benchmark on real proteomics search results.

```bash
uv run python scripts/run_real_benchmark.py run \
    --search-results /path/to/search_results.hdf \
    --fasta /path/to/database.fasta \
    --output-dir /path/to/output
```

**Features:**
- In-silico protein digestion (trypsin, chymotrypsin, elastase, proteinase K)
- Target-decoy competition for FDR estimation
- Supports multiple FDR thresholds (1%, 5%, 10%)

---

## Stage 3: Model Inference Pipelines

SLURM job submission scripts for running de novo models. Located in `jobs/`.

### jobs/submit_alphanovo_pipeline.py

Orchestrates the AlphaNovo inference pipeline:
1. mzML → HDF conversion (CPU)
2. AlphaNovo inference (GPU)

```bash
# Submit full pipeline
uv run python jobs/submit_alphanovo_pipeline.py submit-all

# Dry run (preview jobs)
uv run python jobs/submit_alphanovo_pipeline.py submit-all --dry-run

# Check job status
uv run python jobs/submit_alphanovo_pipeline.py status
```

### jobs/submit_alphanovo_parallel.py

Submits parallel AlphaNovo jobs (one job per HDF file), distributing across multiple partitions.

```bash
uv run python jobs/submit_alphanovo_parallel.py submit-all \
    --partitions p.hpcl8,p.hpcl93,p.hpcl91 \
    --batch-size 32
```

### jobs/submit_instanovo_pipeline.py

Orchestrates the InstaNovo inference pipeline:
1. RAW → mzML conversion (CPU)
2. InstaNovo inference with beam search (GPU)

```bash
uv run python jobs/submit_instanovo_pipeline.py submit-all
```

### jobs/submit_benchmark_pipeline.py

Full benchmark pipeline:
1. RAW → mzML conversion
2. mzML → HDF conversion
3. TDA benchmark analysis

```bash
uv run python jobs/submit_benchmark_pipeline.py submit-all \
    --search-results /path/to/search.hdf \
    --fasta /path/to/database.fasta
```

### jobs/resubmit_failed.sh

Bash script to resubmit specific failed AlphaNovo jobs by index.

```bash
bash jobs/resubmit_failed.sh
```

---

## Stage 4: Winnow FDR Estimation

Scripts for confidence calibration and FDR estimation using Winnow. Python scripts in `scripts/`, SLURM jobs in `jobs/`.

### scripts/winnow_scoring.py

Utilities for converting data to Winnow-compatible formats.

```bash
# Extract spectra from HDF to Parquet
uv run python scripts/winnow_scoring.py extract-spectra input.hdf output.parquet

# Convert search results to InstaNovo format
uv run python scripts/winnow_scoring.py convert-search search.hdf predictions.csv

# Merge multiple HDF files
uv run python scripts/winnow_scoring.py merge-spectra hdf_dir/ merged.parquet
```

### utils/filter_for_prosit.py

Filters predictions to remove peptides incompatible with Prosit:
- Removes peptides > 30 amino acids
- Removes unsupported modifications (UNIMOD:7, 21, 1, 5, 385)
- Removes unmodified cysteines

```bash
uv run python utils/filter_for_prosit.py \
    --predictions /path/to/predictions.csv \
    --spectra /path/to/spectra.parquet \
    --output-dir /path/to/filtered
```

**Prosit-compatible modifications:**
- `C[UNIMOD:4]` - Carbamidomethyl cysteine
- `M[UNIMOD:35]` - Oxidized methionine

### scripts/run_winnow.py

CLI wrapper for Winnow FDR estimation.

```bash
# Score InstaNovo predictions
uv run python scripts/run_winnow.py instanovo \
    --predictions /path/to/predictions.csv \
    --spectra /path/to/spectra.parquet \
    --output /path/to/output \
    --fdr 0.01

# Score search engine predictions
uv run python scripts/run_winnow.py search \
    --predictions /path/to/predictions.csv \
    --spectra /path/to/spectra.parquet \
    --output /path/to/output
```

### scripts/run_winnow_local.py

Runs Winnow calibration without Prosit features (for testing/debugging).

```bash
uv run python scripts/run_winnow_local.py \
    --predictions /path/to/predictions.csv \
    --spectra /path/to/spectra.parquet \
    --output /path/to/results.csv \
    --fdr 0.01
```

### scripts/winnow_calibrate_only.py

Computes calibrated confidence scores without FDR filtering. Useful for de novo predictions where you want all results with calibrated scores.

```bash
uv run python scripts/winnow_calibrate_only.py \
    --predictions /path/to/predictions.csv \
    --spectra /path/to/spectra.parquet \
    --output /path/to/calibrated_results.csv
```

### jobs/submit_winnow_calibration.sh

SLURM script for Winnow calibration on AlphaNovo predictions using H100 GPUs.

```bash
sbatch jobs/submit_winnow_calibration.sh
```

### jobs/submit_winnow_search_engine.sh

SLURM script for Winnow calibration on search engine predictions.

```bash
sbatch jobs/submit_winnow_search_engine.sh
```

### jobs/submit_winnow_jobs.sh

SLURM batch script for Winnow calibration on both InstaNovo and search engine predictions.

```bash
sbatch jobs/submit_winnow_jobs.sh
```

**Processes:**
1. InstaNovo predictions (~363K PSMs)
2. Search engine predictions (~55K PSMs)
3. FDR estimation on search engine results

### jobs/submit_winnow_pipeline.py

Full Winnow scoring pipeline with SLURM job management.

```bash
# Score all (InstaNovo + search engine)
uv run python jobs/submit_winnow_pipeline.py score-all --dry-run

# Score InstaNovo only
uv run python jobs/submit_winnow_pipeline.py score-instanovo

# Prepare spectra (HDF → Parquet)
uv run python jobs/submit_winnow_pipeline.py prepare-spectra
```

---

## Stage 5: Infrastructure

Located in `jobs/`.

### jobs/run_koina_server.sh

SLURM script to run a local Koina server for Prosit predictions on H100 GPUs.

```bash
sbatch jobs/run_koina_server.sh
```

**Note:** Koina is required for Winnow's Prosit-based features. The server runs on port 8500 (gRPC) and 8501 (REST). Alternatively, use the public Koina server at `koina.wilhelmlab.org:443`.

### pyproject.toml

Defines dependencies for the benchmark environment:
- `winnow-fdr>=0.1.0`: FDR estimation
- `instanovo==1.1.4`: De novo peptide sequencing
- `koinapy>=0.0.10`: Koina client
- `polars`, `pandas`, `pyarrow`: Data processing
- `pyteomics`: MS data parsing

**Setup:**
```bash
cd experiments/new_benchmark
uv sync
```

---

## Data Formats

### InstaNovo Predictions CSV

Expected columns for Winnow:
- `spectrum_id`: Matches spectra Parquet
- `preds`: Top prediction
- `preds_beam_1`, `preds_beam_2`, ...: Beam search alternatives
- `log_probs`, `log_probs_beam_1`, ...: Log probabilities
- `preds_tokenised`: Tokenized sequence
- `instanovo_prediction_log_probability`: Confidence score

### Spectra Parquet

Required columns:
- `spectrum_id`: Unique identifier
- `precursor_mz`: Precursor m/z
- `precursor_charge`: Charge state
- `mz_array`: Fragment m/z values (list)
- `intensity_array`: Fragment intensities (list)

---

## Workflow Example

Complete workflow for benchmarking on the Monodelphis dataset:

```bash
cd experiments/new_benchmark

# 1. Set up environment
uv sync

# 2. Start local Koina server (on H100 GPU)
sbatch jobs/run_koina_server.sh

# 3. Convert mzML to Parquet for Winnow
uv run python utils/convert_mzml_to_parquet.py \
    --mzml-dir ../data/monodelphis/mzml \
    --output ../data/monodelphis/winnow_prepared/spectra.parquet

# 4. Filter predictions for Prosit compatibility
uv run python utils/filter_for_prosit.py \
    --predictions ../data/monodelphis/instanovo_predictions.csv \
    --spectra ../data/monodelphis/winnow_prepared/spectra.parquet \
    --output-dir ../data/monodelphis/winnow_prepared/prosit_filtered

# 5. Run Winnow calibration (submit SLURM job)
sbatch jobs/submit_winnow_calibration.sh

# 6. Check job status
squeue -u $USER
```

---

## Key Concepts

### Target-Decoy Competition
FDR is estimated by generating decoys (reversed sequences) and counting how many pass the score threshold:
```
FDR = decoy_hits / target_hits
```

### Q-value
The minimum FDR at which a prediction would be accepted. Computed as a running minimum of FDR values from high to low scores.

### Prosit Compatibility
Prosit (via Koina) predicts theoretical spectra but has limitations:
- Max peptide length: 30 amino acids
- Supported modifications: Carbamidomethyl-C, Oxidation-M only
- All cysteines must be carbamidomethylated

---

## Troubleshooting

### "Max sequence length of 30 exceeded"
Filter predictions with `filter_for_prosit.py` before running Winnow.

### Empty Winnow results
If using FDR filtering, the dataset may not achieve the target FDR. Use `winnow_calibrate_only.py` to get calibrated scores without filtering.

### Spectrum ID mismatch
Ensure `spectrum_id` format matches between predictions and spectra files. Common format: `{experiment_name}:{scan_number}`.

### Koina connection errors
Use the public server (`koina.wilhelmlab.org:443`) or run a local server with `run_koina_server.sh`.
