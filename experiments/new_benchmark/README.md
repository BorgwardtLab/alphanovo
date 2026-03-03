# De Novo Peptide Sequencing Benchmark

Benchmarks de novo peptide sequencing models (AlphaNovo, InstaNovo) using
FASTA proteome matching as ground truth and search engine results for
calibrator training.

## Pipeline Overview

```mermaid
flowchart TB
    %% =====================================================================
    %% INPUT DATA
    %% =====================================================================
    subgraph INPUTS["Input Data"]
        RAW["Thermo .raw files"]
        FASTA["Proteome .fasta<br/>(UniProtKB)"]
        SE["Search Engine Results<br/>(MaxQuant evidence.txt /<br/>MSFragger .tsv)"]
    end

    %% =====================================================================
    %% STEP 1 — DATA PREPARATION
    %% =====================================================================
    subgraph S1["Step 1: Data Preparation  (01_data_preparation/)"]
        direction TB
        RAW2MZML["convert_raw_to_mzml.py<br/>─────────────────<br/>ThermoRawFileParser<br/>RAW → mzML"]
        MZML2HDF["convert_mzml_to_parquet.py<br/>─────────────────<br/>mzML → HDF5<br/>(precursor_df + fragment_df)"]
        RAW2MZML --> MZML2HDF
    end

    RAW --> RAW2MZML

    %% =====================================================================
    %% STEP 2 — MODEL INFERENCE
    %% =====================================================================
    subgraph S2["Step 2: Model Inference  (02_model_inference/)"]
        direction TB

        subgraph AN_INF["AlphaNovo Inference"]
            direction TB
            AN["submit_alphanovo_parallel_winnow.py<br/>──────────────────────────<br/>1 SLURM job per HDF file<br/>Constrained beam search<br/>num_beams=5, num_return_sequences=5<br/>Checkpoint: RoPE (rope_best_1_3_26)<br/>dim_model=512"]
            AN_OUT["predictions_winnow/<br/>*_winnow.csv<br/>──────────────────<br/>preds, confidence,<br/>log_probs_beam_{1..5}"]
            AN --> AN_OUT
        end

        subgraph IN_INF["InstaNovo Inference"]
            direction TB
            IN_RAW["RAW → mzML conversion<br/>(CPU SLURM jobs)"]
            IN_S1["Stage 1: InstaNovo<br/>──────────────<br/>Autoregressive transformer<br/>Greedy / beam decode<br/>Unconstrained (no mass matching)"]
            IN_S2["Stage 2: InstaNovo+<br/>(--with-refinement)<br/>──────────────<br/>Multinomial diffusion model<br/>Noise → iterative denoising<br/>n_preds=5 per spectrum"]
            IN_PRE["preprocess_instanovo.py<br/>──────────────<br/>Fix confidence scores (0–1)<br/>Compute delta_mass_ppm<br/>Split per-HDF file"]
            IN_OUT["predictions_instanovo/<br/>instanovo_predictions.csv"]

            IN_RAW --> IN_S1
            IN_S1 -->|"initial sequences"| IN_S2
            IN_S2 --> IN_PRE
            IN_PRE --> IN_OUT
        end
    end

    MZML2HDF -->|"HDF files"| AN
    RAW -->|".raw files"| IN_RAW

    %% =====================================================================
    %% STEP 3 — SPECTRAL SCORING & CALIBRATION
    %% =====================================================================
    subgraph S3["Step 3: Spectral Scoring & Calibration  (03_calibration/)"]
        direction TB

        subgraph SCORING["Spectral Scoring (Predictors)"]
            direction LR
            subgraph PROSIT["winnow_prosit/"]
                PROSIT_S["score_prosit.py<br/>──────────────<br/>Prosit_2020_intensity_HCD<br/>via local Koina server<br/>NCE=25, seq len 7–30,<br/>charge ≤ 6, standard AAs<br/>+ chimeric (beam-2) scoring"]
                IRT_S["score_irt.py<br/>──────────────<br/>Retention time prediction<br/>via Koina"]
            end
            subgraph PTCM["winnow_ptcm/"]
                PTCM_S["score_ptcm.py<br/>──────────────<br/>PeptDeepPTCM (MetaPTCM)<br/>24 fragment ion types<br/>PTCM_631 model<br/>GPU: predict spectra<br/>CPU: score vs experimental"]
            end
        end

        FEATURES["13-Feature Vector per Spectrum<br/>──────────────────────────<br/>confidence, ion_match_rate,<br/>intensity_fraction, spectral_angle,<br/>is_missing_spectral,<br/>chimeric_ion_match_rate,<br/>chimeric_intensity_fraction,<br/>is_missing_chimeric,<br/>irt_error, is_missing_irt,<br/>margin, median_margin, entropy"]

        subgraph CLASSIFIERS["Classifier Training (calibrate.py)"]
            direction LR
            MLP["Winnow MLP(50,50)<br/>──────────────<br/>StandardScaler<br/>5-fold stratified CV<br/>early stopping"]
            TABPFN["TabPFN<br/>──────────────<br/>Pretrained transformer<br/>5-fold stratified CV<br/>16 estimators<br/>50K subsample"]
        end

        SE_LABELS["Search Engine Labels<br/>──────────────<br/>~98K labeled spectra<br/>(MaxQuant / MSFragger)<br/>Binary: matches / no match"]

        SCORING --> FEATURES
        FEATURES --> CLASSIFIERS
        SE_LABELS -->|"training labels"| CLASSIFIERS

        CAL_OUT["4 Calibrated CSVs per model<br/>──────────────────────────<br/>winnow_prosit_calibrated<br/>winnow_ptcm_calibrated<br/>tabpfn_prosit_calibrated<br/>tabpfn_ptcm_calibrated"]

        CLASSIFIERS --> CAL_OUT
    end

    AN_OUT -->|"per-model predictions"| SCORING
    IN_OUT -->|"per-model predictions"| SCORING
    SE --> SE_LABELS
    MZML2HDF -->|"experimental spectra<br/>(HDF)"| SCORING

    %% =====================================================================
    %% STEP 4 — FASTA MAPPING
    %% =====================================================================
    subgraph S4["Step 4: FASTA Proteome Matching  (04_fasta_mapping/)"]
        FASTA_MAP["run_fasta_mapping.py<br/>──────────────────────<br/>Aho-Corasick substring search<br/>Normalize I→L<br/>Remove UNIMOD annotations<br/>Conservative: misses PTMs,<br/>novel peptides, mutations"]
        FASTA_CACHE["cache/<br/>──────────────<br/>alphanovo_raw_with_fasta_mapping.parquet<br/>instanovo_raw_with_fasta_mapping.parquet<br/>──────────────<br/>columns: sequence, maps_to_fasta"]
        FASTA_MAP --> FASTA_CACHE
    end

    AN_OUT -->|"predicted sequences"| FASTA_MAP
    IN_OUT -->|"predicted sequences"| FASTA_MAP
    FASTA -->|"reference proteome"| FASTA_MAP

    %% =====================================================================
    %% STEP 5 — ANALYSIS
    %% =====================================================================
    subgraph S5["Step 5: Analysis  (05_analysis/)"]
        direction TB

        subgraph FIGS_A["Narrative A: Which calibration is best?"]
            direction LR
            A1["A1: Precision-Recall<br/>per calibration strategy<br/>(deleaked)"]
            A2["A2: Calibration Curves<br/>reliability diagram + ECE<br/>(deleaked)"]
            A3["A3: Score Distributions<br/>calibrated score histograms"]
        end

        subgraph FIGS_B["Narrative B: Which model finds the most hits?"]
            direction LR
            B1["B1: Precision vs Coverage<br/>fraction of spectra retained"]
            B2["B2: Cumulative ID Count<br/>IDs above score threshold"]
        end

        COMBINED["run_combined.py<br/>──────────────<br/>Cross-dataset analysis<br/>(all 5 organisms)"]

        PLOTS["plots/<br/>──────────────<br/>PDF figures + tables"]

        FIGS_A --> PLOTS
        FIGS_B --> PLOTS
        COMBINED --> PLOTS
    end

    CAL_OUT --> S5
    FASTA_CACHE --> S5
    SE_LABELS -->|"deleaked ground truth"| S5

    %% =====================================================================
    %% STYLING
    %% =====================================================================
    classDef inputStyle fill:#e8f4f8,stroke:#0072B2,stroke-width:2px
    classDef stepStyle fill:#f0f7e8,stroke:#009E73,stroke-width:2px
    classDef outputStyle fill:#fff3e0,stroke:#E69F00,stroke-width:2px
    classDef modelStyle fill:#fce4ec,stroke:#CC79A7,stroke-width:2px

    class RAW,FASTA,SE inputStyle
    class AN_OUT,IN_OUT,FEATURES,CAL_OUT,FASTA_CACHE,PLOTS outputStyle
    class AN,IN_S1,IN_S2 modelStyle
```

## Setup

```bash
cd experiments/new_benchmark
uv sync
```

Separate virtual environment from the main AlphaNovo library. Dependencies
are declared in `pyproject.toml` (includes `instanovo==1.1.4`, `winnow-fdr`,
`tabpfn`, etc.).

## Directory Structure

```
experiments/new_benchmark/
├── 00_simulation/                      Synthetic data generation
│   ├── generate_benchmark_data.py
│   └── simulate_benchmark.py
│
├── 01_data_preparation/                RAW → mzML → HDF conversion
│   ├── convert_raw_to_mzml.py
│   ├── convert_mzml_to_parquet.py
│   └── alphapeptdeep_features.py
│
├── 02_model_inference/                 De novo model inference
│   ├── submit_alphanovo_parallel_winnow.py   AlphaNovo with beam features
│   ├── split_and_resubmit.py                 Split large HDF files & resubmit timed-out jobs
│   ├── submit_instanovo_pipeline.py          InstaNovo (RAW→mzML + predict)
│   └── preprocess_instanovo.py               Fix InstaNovo output format
│
├── 03_calibration/                     Spectral scoring & confidence calibration
│   ├── common.py                       Shared utilities, path constants, classifiers
│   ├── calibrate.py                    Unified predictor × classifier training
│   ├── submit_calibration.py           SLURM submission for calibration
│   ├── winnow_prosit/                  Prosit-based spectral scoring
│   │   ├── score_prosit.py
│   │   ├── score_irt.py
│   │   ├── submit_scoring.py
│   │   ├── boot_koina.py
│   │   └── setup_koina.sh
│   └── winnow_ptcm/                    PeptDeepPTCM-based spectral scoring
│       ├── score_ptcm.py
│       ├── convert_to_ptcm.py
│       └── submit_scoring.py
│
├── 04_fasta_mapping/                   Ground truth via proteome matching
│   └── run_fasta_mapping.py
│
├── 05_analysis/                        Figures, tables, and metrics
│   ├── run_all.py                      Main analysis (5 figures)
│   ├── run_combined.py                 Cross-dataset analysis
│   ├── analysis_utils.py               Plotting utilities
│   ├── search_engine_loader.py         Load MaxQuant / MSFragger results
│   └── ANALYSIS_FAQ.md
│
├── run_full_pipeline.py                Orchestrator: score, calibrate, analyse
├── submit_all_compute.py               Orchestrator: data prep + inference (all datasets)
├── submit_rope_experiment.py           Orchestrator: RoPE checkpoint experiment (all datasets)
├── submit_noconstraint_experiment.py   Orchestrator: unconstrained beam search experiment
├── docs/
├── slides/
├── pyproject.toml
└── README.md
```

## Pipeline

All commands assume the working directory is the project root
(`worktrees/feat-new-benchmark`).

### Step 1: Data Preparation

Convert raw mass spectrometry data to HDF format.

```bash
# RAW → mzML (requires ThermoRawFileParser)
uv run python experiments/new_benchmark/01_data_preparation/convert_raw_to_mzml.py convert \
    --input-dir data/monodelphis/raw_data \
    --output-dir data/monodelphis/mzml

# mzML → HDF
uv run python experiments/new_benchmark/01_data_preparation/convert_mzml_to_parquet.py \
    --mzml-dir data/monodelphis/mzml \
    --output data/monodelphis/hdf
```

### Step 2: Model Inference

**AlphaNovo** — parallel SLURM jobs (one per HDF file), beam search with 5
return sequences, outputs Winnow-format CSVs with beam features:

```bash
# Default (constrained beam search, RoPE checkpoint)
uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_parallel_winnow.py submit \
    --dataset monodelphis

# Custom checkpoint with output suffix (results go to predictions_rope/)
uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_parallel_winnow.py submit \
    --dataset monodelphis \
    --checkpoint /path/to/checkpoint.ckpt \
    --output-suffix _rope \
    --nice 1000

# Unconstrained beam search (results go to predictions_noconstraint/)
uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_parallel_winnow.py submit \
    --dataset monodelphis --no-constraints

# Force rerun (don't skip existing outputs)
uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_parallel_winnow.py submit \
    --dataset monodelphis --no-skip-existing
```

**Handling timeouts** — large HDF files may exceed the per-job time limit. Use
`split_and_resubmit.py` to split them into chunks and resubmit:

```bash
# Auto-chunk (targets ~12K spectra per chunk) and resubmit missing files
uv run python experiments/new_benchmark/02_model_inference/split_and_resubmit.py submit \
    --dataset neurospora_crassa

# Explicit chunk count with lower priority
uv run python experiments/new_benchmark/02_model_inference/split_and_resubmit.py submit \
    --dataset phaeodactylum_tricornutum --chunks 15 --nice 1000

# After all chunks complete, merge back into per-file CSVs
uv run python experiments/new_benchmark/02_model_inference/split_and_resubmit.py merge \
    --dataset neurospora_crassa
```

**InstaNovo** — two-stage pipeline. Stage 1 is an autoregressive transformer
that generates initial sequences. Stage 2 (InstaNovo+, enabled by
`--with-refinement`) is a **multinomial diffusion model** that refines the
initial predictions by noising and iteratively denoising them. Submits
RAW→mzML conversion jobs then a GPU inference job:

```bash
uv run python experiments/new_benchmark/02_model_inference/submit_instanovo_pipeline.py submit-all \
    --dataset monodelphis
```

After InstaNovo inference, preprocess the output:

```bash
uv run python experiments/new_benchmark/02_model_inference/preprocess_instanovo.py \
    --dataset monodelphis
```

### Step 3: Spectral Scoring & Calibration

Extracts 13 spectral features and trains confidence classifiers. Two scoring
backends (predictors) and two classifiers form a 2×2 matrix:

| | MLP | TabPFN |
|---|---|---|
| **Prosit** | prosit × mlp | prosit × tabpfn |
| **PTCM** | ptcm × mlp | ptcm × tabpfn |

**Prosit scoring** (requires local Koina server):

```bash
# Start Koina server
bash experiments/new_benchmark/03_calibration/winnow_prosit/setup_koina.sh

# Score predictions
uv run python experiments/new_benchmark/03_calibration/winnow_prosit/submit_scoring.py \
    --dataset monodelphis --model alphanovo
```

**PTCM scoring** (requires PeptDeepPTCM):

```bash
uv run python experiments/new_benchmark/03_calibration/winnow_ptcm/submit_scoring.py \
    --dataset monodelphis --model alphanovo
```

**Calibration** (train classifiers on search engine labels):

```bash
# Single combination
uv run python experiments/new_benchmark/03_calibration/calibrate.py \
    calibrate --predictor prosit --classifier mlp --model alphanovo --dataset monodelphis

# All 4 combinations for a model
uv run python experiments/new_benchmark/03_calibration/calibrate.py \
    calibrate-all --model alphanovo --dataset monodelphis
```

**13 features used by the classifiers:**

| Feature | Source |
|---|---|
| `confidence` | Raw model score |
| `ion_match_rate` | Prosit / PTCM spectral matching |
| `intensity_fraction` | Intensity-weighted matching |
| `spectral_angle` | MS2 cosine similarity (0–1) |
| `is_missing_spectral` | Spectral scoring failed |
| `chimeric_ion_match_rate` | Runner-up sequence scoring |
| `chimeric_intensity_fraction` | Chimeric intensity weight |
| `is_missing_chimeric` | Chimeric scoring failed |
| `irt_error` | Retention time prediction error |
| `is_missing_irt` | iRT prediction failed |
| `margin` | P(beam₁) − P(beam₂) |
| `median_margin` | P(beam₁) − median(beam₂₋₅) |
| `entropy` | Shannon entropy of 5 beam probabilities |

### Step 4: FASTA Proteome Matching

Maps predictions against the proteome FASTA using Aho-Corasick substring
search. This provides a conservative ground truth — many correct de novo
predictions (novel peptides, PTMs, mutations) won't match.

```bash
# Single model
uv run python experiments/new_benchmark/04_fasta_mapping/run_fasta_mapping.py \
    --dataset monodelphis --model alphanovo

# All datasets and models
uv run python experiments/new_benchmark/04_fasta_mapping/run_fasta_mapping.py run-all
```

### Step 5: Analysis

Produces five figures in two narratives plus summary tables:

- **A1** Precision-recall per calibration strategy (deleaked)
- **A2** Calibration reliability curves with ECE (deleaked)
- **A3** Score distributions of calibrated scores
- **B1** Precision vs coverage (fraction of spectra retained)
- **B2** Cumulative ID counts at score thresholds

```bash
uv run python experiments/new_benchmark/05_analysis/run_all.py \
    --dataset monodelphis

# Cross-dataset analysis
uv run python experiments/new_benchmark/05_analysis/run_combined.py
```

## Data Layout

```
data/<dataset>/
├── raw_data/                            Thermo .raw files
├── hdf/                                 HDF spectral files (input to models)
├── mzml/                                mzML files (intermediate)
├── *.fasta                              Proteome database
├── search_results/                      MaxQuant / MSFragger output
├── search_engine_hdf/                   MetaPTCM speclib HDFs (ground truth labels)
│
├── predictions_winnow/                  AlphaNovo predictions (default checkpoint)
├── predictions_rope/                    AlphaNovo predictions (RoPE checkpoint)
├── predictions_noconstraint/            AlphaNovo predictions (unconstrained beam search)
├── predictions_instanovo/               InstaNovo predictions
│
├── prosit_scored_alphanovo/             Prosit-scored (default)
├── prosit_scored_alphanovo_rope/        Prosit-scored (RoPE)
├── prosit_scored_alphanovo_noconstraint/ Prosit-scored (unconstrained)
├── prosit_scored_instanovo/             Prosit-scored InstaNovo
├── ptcm_scored_alphanovo/               PTCM-scored (default)
├── ptcm_scored_alphanovo_rope/          PTCM-scored (RoPE)
├── ptcm_scored_alphanovo_noconstraint/  PTCM-scored (unconstrained)
├── ptcm_scored_instanovo/               PTCM-scored InstaNovo
│
├── hdf_chunks_rope/                     Split HDF chunks for timed-out RoPE jobs
│   └── merge_chunks.py                 Auto-generated merge script
├── cache/                               FASTA mapping parquet caches
├── logs/                                SLURM job logs
├── analysis/                            Analysis output (default)
├── analysis_rope/                       Analysis output (RoPE)
├── analysis_noconstraint/               Analysis output (unconstrained)
└── plots/                               Output figures
```

Available datasets: `monodelphis`, `chromera_velia`, `neurospora_crassa`,
`oryzias_latipes`, `phaeodactylum_tricornutum`.

## Experiment Orchestrators

Top-level scripts that chain the full pipeline with SLURM dependencies.

**`submit_all_compute.py`** — data preparation and inference for all datasets
(RAW→mzML→HDF, AlphaNovo, InstaNovo):

```bash
uv run python experiments/new_benchmark/submit_all_compute.py submit --dry-run
uv run python experiments/new_benchmark/submit_all_compute.py submit
```

**`run_full_pipeline.py`** — scoring, calibration, and analysis for a given
model (submits Prosit + PTCM scoring, all 4 calibrations, then analysis):

```bash
uv run python experiments/new_benchmark/run_full_pipeline.py run-all --model alphanovo --dataset all
uv run python experiments/new_benchmark/run_full_pipeline.py score --predictor prosit --model alphanovo
uv run python experiments/new_benchmark/run_full_pipeline.py calibrate --predictor ptcm --classifier tabpfn --model instanovo
uv run python experiments/new_benchmark/run_full_pipeline.py run-analysis --dataset all
uv run python experiments/new_benchmark/run_full_pipeline.py status --dataset all
```

**`submit_rope_experiment.py`** — end-to-end pipeline for the RoPE checkpoint
variant (inference → FASTA → scoring → calibration → analysis for all 5
datasets, with `_rope` suffix on all output directories):

```bash
uv run python experiments/new_benchmark/submit_rope_experiment.py --dry-run
uv run python experiments/new_benchmark/submit_rope_experiment.py --dataset monodelphis
uv run python experiments/new_benchmark/submit_rope_experiment.py --dataset all --skip-inference
```

**`submit_noconstraint_experiment.py`** — end-to-end pipeline for unconstrained
beam search (no mass matching, `_noconstraint` suffix):

```bash
uv run python experiments/new_benchmark/submit_noconstraint_experiment.py --dry-run
uv run python experiments/new_benchmark/submit_noconstraint_experiment.py --dataset monodelphis
```

## Models

**AlphaNovo** — Transformer with constrained beam search (sequences must match
precursor mass). Checkpoint: RoPE variant (`rope_best_1_3_26`, epoch 9).
Beam size 5, returns top 5 sequences.

**InstaNovo** (v1.1.4) — Two-stage: autoregressive transformer (InstaNovo)
followed by multinomial diffusion refinement (InstaNovo+). Unconstrained
decoding (no mass matching). Run with
`instanovo predict --denovo --with-refinement`.

## Feature Discrimination

Features ranked by their FASTA match/non-match mean score ratio:

| Feature | AlphaNovo | InstaNovo |
|---|---|---|
| Beam margin | ~5.7× | ~3.5× |
| Calibrated | ~2.1× | ~1.8× |
| Raw score | ~2.0× | ~1.7× |
| Spectral angle | ~1.4× | ~1.4× |
