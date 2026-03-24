# De Novo Peptide Sequencing Benchmark

Benchmarks de novo peptide sequencing models (AlphaNovo, InstaNovo) using
FASTA proteome matching as ground truth and search engine results for
calibrator training.

## Motivation

De novo peptide sequencing models produce confidence scores, but these scores
are not calibrated probabilities — a score of 0.9 does not mean 90% chance of
being correct. This benchmark asks three questions:

1. **Can we calibrate these scores?** Turn arbitrary model outputs into
   approximate P(correct) using spectral and beam-search features.
2. **Which model finds the most correct peptides?** Compare AlphaNovo (with and
   without RoPE positional encoding) against InstaNovo across five organisms.
3. **Can calibrated scores replace database FDR?** In real de novo sequencing
   there is no database to compute FDR against. Can the calibrated scores alone
   serve as reliable FDR proxies?

## Models

**AlphaNovo** — Transformer with constrained beam search (sequences must match
precursor mass). Checkpoint: RoPE variant (`rope_best_1_3_26`, epoch 9).
Beam size 5, returns top 5 sequences.

**InstaNovo** (v1.1.4) — Two-stage: autoregressive transformer (InstaNovo)
followed by multinomial diffusion refinement (InstaNovo+). Unconstrained
decoding (no mass matching). Run with
`instanovo predict --denovo --with-refinement`.

## Datasets

Five non-model organisms from the ProteomeTools-like collection:

| Organism | Common Name |
|----------|-------------|
| *Monodelphis domestica* | Gray short-tailed opossum |
| *Chromera velia* | Coral endosymbiont alga |
| *Neurospora crassa* | Bread mold |
| *Oryzias latipes* | Japanese rice fish |
| *Phaeodactylum tricornutum* | Diatom |

Non-model organisms are chosen so that the de novo models cannot have memorized
the sequences from training data.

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
    classDef inputStyle fill:#3b4252,stroke:#81a1c1,stroke-width:2px,color:#d8dee9
    classDef outputStyle fill:#2e3440,stroke:#ebcb8b,stroke-width:2px,color:#eceff4
    classDef modelStyle fill:#2e3440,stroke:#bf616a,stroke-width:2px,color:#eceff4

    class RAW,FASTA,SE inputStyle
    class AN_OUT,IN_OUT,FEATURES,CAL_OUT,FASTA_CACHE,PLOTS outputStyle
    class AN,IN_S1,IN_S2 modelStyle
```

1. **Data Preparation** — Convert Thermo `.raw` files to mzML
   (ThermoRawFileParser), then to HDF5 spectral libraries (precursor +
   fragment DataFrames).
2. **Model Inference** — Run AlphaNovo (constrained beam search, 5 beams,
   multi-GPU DDP) and InstaNovo (autoregressive + diffusion refinement) on
   every HDF file. Produces per-spectrum predictions with confidence scores
   and per-beam log-probabilities.
3. **Spectral Scoring & Calibration** — Generate theoretical MS2 spectra via
   Prosit (Koina) or PTCM (PeptDeepPTCM), score against experimental spectra
   to extract 13 features (spectral angle, ion match rate, beam margin,
   entropy, iRT error, ...). Train MLP or TabPFN classifiers on search engine
   labels to map features to calibrated P(correct).
4. **FASTA Proteome Matching** — Match predicted sequences against the organism
   FASTA via Aho-Corasick substring search (I/L normalized, UNIMOD stripped).
   Conservative ground truth: misses PTMs, novel peptides, and mutations.
5. **Analysis** — Generate publication figures: precision-recall curves,
   calibration reliability diagrams, score distributions, cumulative ID
   counts, and cross-dataset comparisons.

## Setup

```bash
uv sync --extra calibration
```

Calibration dependencies are declared as an optional dependency group in the
root `pyproject.toml` (includes `instanovo==1.1.4`, `winnow-fdr`, `tabpfn`,
etc.). Install with `--extra calibration`.

Data lives at `/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/`
(configured as `DATA_ROOT` in `03_calibration/common.py`).

## Directory Structure

```
experiments/calibration/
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
│   └── search_engine_loader.py         Load MaxQuant / MSFragger results
│
├── run_full_pipeline.py                Orchestrator: score, calibrate, analyse
├── submit_all_compute.py               Orchestrator: data prep + inference (all datasets)
├── submit_rope_experiment.py           Orchestrator: RoPE checkpoint experiment (all datasets)
├── submit_noconstraint_experiment.py   Orchestrator: unconstrained beam search experiment
├── pyproject.toml
└── README.md
```

## Pipeline Steps

### Step 1: Data Preparation

Convert raw mass spectrometry data to HDF format.

```bash
# RAW → mzML (requires ThermoRawFileParser)
uv run python experiments/calibration/01_data_preparation/convert_raw_to_mzml.py convert \
    --input-dir data/<dataset>/raw_data \
    --output-dir data/<dataset>/mzml

# mzML → HDF
uv run python experiments/calibration/01_data_preparation/convert_mzml_to_parquet.py \
    --mzml-dir data/<dataset>/mzml \
    --output data/<dataset>/hdf
```

### Step 2: Model Inference

**AlphaNovo** — parallel SLURM jobs (one per HDF file), beam search with 5
return sequences, outputs Winnow-format CSVs with beam features:

```bash
# Default (constrained beam search, RoPE checkpoint)
uv run python experiments/calibration/02_model_inference/submit_alphanovo_parallel_winnow.py submit \
    --dataset monodelphis

# Custom checkpoint with output suffix (results go to predictions_rope/)
uv run python experiments/calibration/02_model_inference/submit_alphanovo_parallel_winnow.py submit \
    --dataset monodelphis \
    --checkpoint /path/to/checkpoint.ckpt \
    --output-suffix _rope

# Unconstrained beam search (results go to predictions_noconstraint/)
uv run python experiments/calibration/02_model_inference/submit_alphanovo_parallel_winnow.py submit \
    --dataset monodelphis --no-constraints
```

**Handling timeouts** — large HDF files may exceed the per-job time limit:

```bash
# Auto-chunk and resubmit missing files
uv run python experiments/calibration/02_model_inference/split_and_resubmit.py submit \
    --dataset neurospora_crassa

# Merge chunks after completion
uv run python experiments/calibration/02_model_inference/split_and_resubmit.py merge \
    --dataset neurospora_crassa
```

**InstaNovo** — two-stage pipeline (autoregressive transformer + diffusion refinement):

```bash
uv run python experiments/calibration/02_model_inference/submit_instanovo_pipeline.py submit-all \
    --dataset monodelphis

# Preprocess output
uv run python experiments/calibration/02_model_inference/preprocess_instanovo.py \
    --dataset monodelphis
```

### Step 3: Spectral Scoring & Calibration

Two scoring backends (predictors) and two classifiers form a 2×2 matrix:

| | MLP (50,50) | TabPFN |
|---|---|---|
| **Prosit** | prosit × mlp | prosit × tabpfn |
| **PTCM** | ptcm × mlp | ptcm × tabpfn |

**13 features per spectrum:**

| Feature | Source | Purpose |
|---------|--------|---------|
| `confidence` | Model output | Raw model score |
| `spectral_angle` | Prosit / PTCM | MS2 cosine similarity (0–1) |
| `ion_match_rate` | Prosit / PTCM | Fraction of predicted ions matched |
| `intensity_fraction` | Prosit / PTCM | Intensity-weighted matching |
| `is_missing_spectral` | Prosit / PTCM | Scoring failed (length/charge/AA) |
| `chimeric_ion_match_rate` | Prosit / PTCM | Runner-up (beam-2) sequence scoring |
| `chimeric_intensity_fraction` | Prosit / PTCM | Chimeric intensity weight |
| `is_missing_chimeric` | Prosit / PTCM | Chimeric scoring failed |
| `irt_error` | Prosit | Retention time prediction error |
| `is_missing_irt` | Prosit | iRT prediction failed |
| `margin` | Beam search | log P(beam₁) − log P(beam₂) |
| `median_margin` | Beam search | log P(beam₁) − median(beam₂₋₅) |
| `entropy` | Beam search | Shannon entropy of 5 beam probabilities |

```bash
# Prosit scoring (auto-starts Koina server)
uv run python experiments/calibration/03_calibration/winnow_prosit/submit_scoring.py \
    --dataset monodelphis --model alphanovo

# PTCM scoring
uv run python experiments/calibration/03_calibration/winnow_ptcm/submit_scoring.py \
    --dataset monodelphis --model alphanovo

# Calibration (all 4 combinations)
uv run python experiments/calibration/03_calibration/calibrate.py \
    calibrate-all --model alphanovo --dataset monodelphis
```

### Step 4: FASTA Proteome Matching

Maps predictions against the proteome FASTA using Aho-Corasick substring
search. This is deliberately **conservative**: correct predictions for novel
peptides, PTMs, mutations, or non-canonical cleavage products will not match.

```bash
uv run python experiments/calibration/04_fasta_mapping/run_fasta_mapping.py \
    --dataset monodelphis --model alphanovo

# All datasets and models
uv run python experiments/calibration/04_fasta_mapping/run_fasta_mapping.py run-all
```

### Step 5: Analysis

Produces figures organized in three narratives:

**Narrative A — Can we trust the calibrated scores?**
- **A1 (Precision-Recall)**: Compares calibration strategies. All strategies
  perform similarly; the model is the dominant factor.
- **A2 (Calibration Curve)**: Reliability diagrams with ECE. Curves below the
  diagonal indicate overconfidence.
- **A3 (Score Distribution)**: Calibrated score histograms split by FASTA match
  status. Good separation indicates useful scores.

**Narrative B — Which model finds the most correct peptides?**
- **B1 (Precision at Coverage)**: Fraction of spectra retained (x) vs FASTA
  match rate among retained (y). Sweep from most to least confident.
- **B2 (Cumulative IDs)**: Score threshold (x) vs number of accepted spectra
  (y). Dotted line is the search engine baseline.
- **B3 (FASTA Match Rate)**: Score threshold vs proteome match fraction.

**Narrative C — Can scores replace database FDR?**
- **C1 (Q-value Profile)**: Non-parametric q-value vs ground-truth q-value.
- **C2 (FDR vs PEP)**: Per-spectrum error probability and cumulative FDR.
- **C3 (FDR Estimation Comparison)**: Three FDR curves overlaid.
- **C4 (PSM Recovery at FDR)**: How many correct PSMs are recovered at standard
  FDR thresholds.

```bash
uv run python experiments/calibration/05_analysis/run_all.py \
    --dataset monodelphis

# Cross-dataset analysis
uv run python experiments/calibration/05_analysis/run_combined.py
```

## Experiment Orchestrators

Top-level scripts that chain the full pipeline with SLURM dependencies.
All support `--dry-run` to preview submissions.

```bash
# Data prep + inference for all datasets
uv run python experiments/calibration/submit_all_compute.py submit

# Scoring + calibration + analysis for a model
uv run python experiments/calibration/run_full_pipeline.py run-all --model alphanovo --dataset all
uv run python experiments/calibration/run_full_pipeline.py score --predictor prosit --model alphanovo
uv run python experiments/calibration/run_full_pipeline.py calibrate --predictor ptcm --classifier tabpfn --model instanovo
uv run python experiments/calibration/run_full_pipeline.py run-analysis --dataset all

# RoPE experiment end-to-end
uv run python experiments/calibration/submit_rope_experiment.py --dataset all

# Unconstrained experiment end-to-end
uv run python experiments/calibration/submit_noconstraint_experiment.py --dataset all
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
├── ptcm_scored_alphanovo/               PTCM-scored (default)
├── prosit_scored_instanovo/             Prosit-scored InstaNovo
├── ptcm_scored_instanovo/               PTCM-scored InstaNovo
│
├── cache/                               FASTA mapping parquet caches
├── logs/                                SLURM job logs
└── analysis/                            Analysis output (figures + tables)
```

## Key Results

### Feature Discrimination

Beam margin is the strongest single discriminator of correct vs incorrect
predictions, measured by the FASTA match/non-match mean score ratio:

| Feature | AlphaNovo | InstaNovo |
|---------|-----------|-----------|
| Beam margin | 5.7× | 3.5× |
| Calibrated score | 2.1× | 1.8× |
| Raw score | 2.0× | 1.7× |
| Spectral angle | 1.4× | 1.4× |

Beam margin requires no additional computation beyond the beam search already
performed during inference.

### Calibration Quality

All four calibration strategies reduce Expected Calibration Error (ECE)
from ~0.5 (raw scores) to ~0.10 (calibrated). The strategies perform
similarly; the model matters more than the calibration method.

Remaining bias: calibrated scores are somewhat **overconfident** in the 0.4–0.8
range. A score of 0.7 corresponds to slightly less than 70% true accuracy.

### Model Comparison

AlphaNovo RoPE consistently outperforms AlphaNovo base and InstaNovo:

- **Precision at coverage**: RoPE stays above 90% precision at 40% coverage.
- **FASTA match rate**: At strict thresholds, all models reach ~85%. RoPE
  maintains higher match rates as thresholds relax.
- **PSM recovery at 1% FDR**: RoPE recovers 451 correct PSMs,
  AlphaNovo base 21, InstaNovo 0. At 5% FDR: 2,593 vs 1,378 vs 4.

### Label-Free FDR Control

- **RoPE**: Non-parametric q-value estimates track ground-truth q-values
  closely. Reliable enough for practical label-free FDR control.
- **AlphaNovo base**: Significant gap — estimates underestimate true FDR.
- **InstaNovo**: Also shows a significant gap. Not suitable for label-free FDR
  without further refinement.

## FAQ

**Why does InstaNovo show longer peptides?**
AlphaNovo's constrained decoding indirectly limits sequence length (must match
precursor mass). InstaNovo+ has no such constraint. Prosit also enforces
hard bounds (length 7–30, charge ≤ 6), filtering more aggressively.

**How are non-standard amino acids handled?**
Both models go through the same `clean_sequence()` function: UNIMOD annotations
are stripped, and only the 20 standard amino acids are retained.

**What does "coverage" mean in precision-at-coverage?**
The fraction of all predictions retained after sorting by score descending.
Coverage = 0.2 means "keep only the top 20% most confident predictions."

**What do the calibration curve axes show?**
X-axis = predicted confidence (calibrated score). Y-axis = observed accuracy
(FASTA match rate). The diagonal = perfect calibration. Curves below the
diagonal indicate overconfidence.
