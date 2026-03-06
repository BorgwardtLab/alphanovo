# De Novo Peptide Sequencing Benchmark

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

## Models Under Evaluation

**AlphaNovo** — Transformer with constrained beam search. Predictions are forced
to match the precursor mass within tolerance. Returns top-5 sequences per
spectrum. Evaluated with two checkpoints: base and RoPE (rotary positional
encoding).

**InstaNovo** (v1.1.4) — Two-stage architecture. Stage 1 is an autoregressive
transformer that generates initial sequences. Stage 2 (InstaNovo+) is a
multinomial diffusion model that refines predictions by iterative denoising.
Unconstrained decoding — no mass matching.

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

## Pipeline

```
RAW files ──► mzML ──► HDF ──► Model Inference ──► Spectral Scoring ──► Calibration ──► Analysis
                                      │                                      ▲
                                      │           Search Engine Labels ──────┘
                                      │
                                      └──► FASTA Proteome Matching (ground truth)
```

### Step 1 — Data Preparation

Thermo `.raw` files are converted to mzML (via ThermoRawFileParser) then to HDF5
containing precursor and fragment DataFrames. HDF is the common input format for
both models.

### Step 2 — Model Inference

Each model predicts peptide sequences for every spectrum. AlphaNovo runs one
SLURM job per HDF file with beam search (5 beams, 5 return sequences). InstaNovo
runs a single GPU job per dataset. Both produce CSV outputs with sequences,
confidence scores, and (for AlphaNovo) per-beam log-probabilities.

### Step 3 — Spectral Scoring and Calibration

This is the core methodological contribution. Two independent spectrum
predictors generate theoretical MS2 spectra for each predicted peptide, then
score how well they match the experimental spectrum.

**Predictors:**
- **Prosit** (via local Koina server) — Prosit_2020_intensity_HCD model. Also
  provides iRT (retention time) predictions.
- **PTCM** (PeptDeepPTCM / MetaPTCM) — AlphaPeptDeep-family model with 24
  fragment ion types.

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

**Classifiers** learn to map these 13 features to P(correct), trained on search
engine labels (~98k labeled spectra from MaxQuant / MSFragger). Two classifiers
form a 2×2 matrix with the two predictors:

| | MLP (50,50) | TabPFN |
|---|---|---|
| **Prosit** | prosit × mlp | prosit × tabpfn |
| **PTCM** | ptcm × mlp | ptcm × tabpfn |

Training uses 5-fold stratified cross-validation with early stopping (MLP) or
16 estimators with 50k subsample (TabPFN).

### Step 4 — Ground Truth via FASTA Proteome Matching

Predicted sequences are matched against the organism's UniProtKB FASTA proteome
using Aho-Corasick substring search (I/L normalized, UNIMOD annotations
stripped). A match means the predicted sequence exists as a substring of a known
protein.

This is deliberately **conservative**: correct predictions for novel peptides,
PTMs, mutations, or non-canonical cleavage products will not match.

### Step 5 — Target-Decoy FDR Estimation

An orthogonal validation using the classical target-decoy approach:

1. **Decoy generation**: Reverse internal residues of each FASTA protein
   (terminals fixed to preserve cleavage patterns).
2. **Classification**: Each prediction is labeled as target match, decoy match,
   or neither.
3. **FDR**: `FDR = (decoy_hits + 1) / target_hits` at each score threshold.
4. **Q-values**: Cumulative minimum FDR, sweeping from high to low score.

The "+1" provides a conservative estimate. The vast majority of predictions
(~95%) match neither target nor decoy — these are either incorrect or contain
sequences absent from the reference database.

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
substantially — from ~0.5 (raw scores) to ~0.10 (calibrated). The strategies
perform similarly; the model matters more than the calibration method.
TabPFN-PTCM is marginally best for AlphaNovo.

Remaining bias: calibrated scores are somewhat **overconfident** in the 0.4–0.8
range. A score of 0.7 corresponds to slightly less than 70% true accuracy.

### Model Comparison

AlphaNovo RoPE consistently outperforms AlphaNovo base and InstaNovo:

- **Precision at coverage**: RoPE stays above 90% precision at 40% coverage;
  base drops below 80% at the same point.
- **FASTA match rate**: At strict thresholds, all models reach ~85%. RoPE
  maintains higher match rates as thresholds relax.
- **PSM recovery at 1% FDR** (the bottom line): RoPE recovers 451 correct PSMs,
  AlphaNovo base 21, InstaNovo 0. At 5% FDR: 2,593 vs 1,378 vs 4.

RoPE's better calibration translates directly into ~20× more identifications at
stringent FDR control.

### Label-Free FDR Control

The critical operational question: can calibrated scores replace database FDR?

- **RoPE**: Non-parametric q-value estimates track ground-truth q-values closely
  in the high-confidence region. Reliable enough for practical label-free FDR
  control.
- **AlphaNovo base**: Significant gap — non-parametric estimates underestimate
  true FDR. At 200k accepted PSMs, the estimate says ~20% FDR while ground truth
  is ~55%.
- **InstaNovo**: Also shows a significant gap. Not suitable for label-free FDR
  without further refinement.

## Interpretation Guide

### Analysis Figures

The analysis produces figures organized in three narratives:

**Narrative A — Can we trust the calibrated scores?**
- **A1 (Precision-Recall)**: Compares calibration strategies. All strategies
  perform similarly; the model is the dominant factor.
- **A2 (Calibration Curve)**: Reliability diagrams with ECE. Curves below the
  diagonal indicate overconfidence.
- **A3 (Score Distribution)**: Calibrated score histograms split by FASTA match
  status. Good separation between matched (high scores) and unmatched (low
  scores) indicates useful scores.

**Narrative B — Which model finds the most correct peptides?**
- **B1 (Precision at Coverage)**: Fraction of spectra retained (x) vs FASTA
  match rate among retained (y). Sweep from most to least confident.
- **B2 (Cumulative IDs)**: Score threshold (x) vs number of accepted spectra
  (y). Dotted line is the search engine baseline.
- **B3 (FASTA Match Rate)**: Score threshold vs proteome match fraction.

**Narrative C — Can scores replace database FDR?**
- **C1 (Q-value Profile)**: Non-parametric q-value (from scores alone) vs
  ground-truth q-value (from database labels). Gap = calibration error.
- **C2 (FDR vs PEP)**: Per-spectrum error probability and cumulative FDR. Shows
  how long FDR stays near zero.
- **C3 (FDR Estimation Comparison)**: Three FDR curves overlaid to quantify
  calibration benefit.
- **C4 (PSM Recovery at FDR)**: The bottom line — how many correct PSMs are
  recovered at standard FDR thresholds.

### Common Questions

**Why does InstaNovo show longer peptides?**
AlphaNovo's constrained decoding indirectly limits sequence length (must match
precursor mass). InstaNovo+ has no such constraint. Additionally, Prosit enforces
hard bounds (length 7–30, charge ≤ 6), filtering AlphaNovo's out-of-range
predictions more aggressively.

**How are non-standard amino acids handled?**
Both models go through the same `clean_sequence()` function: UNIMOD annotations
are stripped, and only the 20 standard amino acids are retained. Sequences
failing Prosit's bounds get `is_missing_spectral=True`.

**What does "coverage" mean in precision-at-coverage?**
The fraction of all predictions retained after sorting by score descending.
Coverage = 0.2 means "keep only the top 20% most confident predictions."

**What do the calibration curve axes show?**
X-axis = predicted confidence (calibrated score). Y-axis = observed accuracy
(FASTA match rate at that confidence level). The diagonal = perfect calibration.
Curves are computed with a sliding window of 501 samples.

## Reproducing the Benchmark

All commands run from the project root (`worktrees/feat-new-benchmark`).
Replace `<dataset>` with one of: `monodelphis`, `chromera_velia`,
`neurospora_crassa`, `oryzias_latipes`, `phaeodactylum_tricornutum`.

Data lives at `/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/`
(configured as `DATA_ROOT` in `03_calibration/common.py`).

### Setup

```bash
cd experiments/new_benchmark
uv sync
```

### Step 1 — Data Preparation

```bash
# RAW → mzML
uv run python experiments/new_benchmark/01_data_preparation/convert_raw_to_mzml.py convert \
    --input-dir data/<dataset>/raw_data \
    --output-dir data/<dataset>/mzml

# mzML → HDF
uv run python experiments/new_benchmark/01_data_preparation/convert_mzml_to_parquet.py \
    --mzml-dir data/<dataset>/mzml \
    --output data/<dataset>/hdf
```

### Step 2 — Model Inference

```bash
# AlphaNovo (default checkpoint, constrained beam search)
uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_parallel_winnow.py submit \
    --dataset <dataset>

# AlphaNovo (RoPE checkpoint)
uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_parallel_winnow.py submit \
    --dataset <dataset> \
    --checkpoint /path/to/rope_checkpoint.ckpt \
    --output-suffix _rope

# AlphaNovo (unconstrained beam search)
uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_parallel_winnow.py submit \
    --dataset <dataset> --no-constraints

# InstaNovo (RAW → mzML + two-stage inference)
uv run python experiments/new_benchmark/02_model_inference/submit_instanovo_pipeline.py submit-all \
    --dataset <dataset>

# Preprocess InstaNovo output
uv run python experiments/new_benchmark/02_model_inference/preprocess_instanovo.py \
    --dataset <dataset>
```

If AlphaNovo jobs time out on large HDF files:

```bash
# Split into chunks and resubmit
uv run python experiments/new_benchmark/02_model_inference/split_and_resubmit.py submit \
    --dataset <dataset>

# Merge chunks after completion
uv run python experiments/new_benchmark/02_model_inference/split_and_resubmit.py merge \
    --dataset <dataset>
```

### Step 3 — Spectral Scoring and Calibration

```bash
# Start Koina server (required for Prosit scoring)
bash experiments/new_benchmark/03_calibration/winnow_prosit/setup_koina.sh

# Prosit scoring
uv run python experiments/new_benchmark/03_calibration/winnow_prosit/submit_scoring.py \
    --dataset <dataset> --model alphanovo

# PTCM scoring
uv run python experiments/new_benchmark/03_calibration/winnow_ptcm/submit_scoring.py \
    --dataset <dataset> --model alphanovo

# Train all 4 calibration combinations (prosit×mlp, prosit×tabpfn, ptcm×mlp, ptcm×tabpfn)
uv run python experiments/new_benchmark/03_calibration/calibrate.py \
    calibrate-all --model alphanovo --dataset <dataset>
```

### Step 4 — FASTA Mapping

```bash
# Single dataset + model
uv run python experiments/new_benchmark/04_fasta_mapping/run_fasta_mapping.py \
    --dataset <dataset> --model alphanovo

# All datasets and models
uv run python experiments/new_benchmark/04_fasta_mapping/run_fasta_mapping.py run-all
```

### Step 5 — Analysis

```bash
# Per-dataset analysis (produces figures A1–C4)
uv run python experiments/new_benchmark/05_analysis/run_all.py \
    --dataset <dataset>

# Cross-dataset analysis
uv run python experiments/new_benchmark/05_analysis/run_combined.py
```

### End-to-End Orchestrators

These chain the full pipeline with SLURM job dependencies:

```bash
# Data prep + inference for all datasets
uv run python experiments/new_benchmark/submit_all_compute.py submit

# Scoring + calibration + analysis for a model (all datasets)
uv run python experiments/new_benchmark/run_full_pipeline.py run-all \
    --model alphanovo --dataset all

# RoPE experiment end-to-end (all 5 datasets)
uv run python experiments/new_benchmark/submit_rope_experiment.py --dataset all

# Unconstrained experiment end-to-end
uv run python experiments/new_benchmark/submit_noconstraint_experiment.py --dataset all

# Check pipeline status
uv run python experiments/new_benchmark/run_full_pipeline.py status --dataset all
```

All orchestrators support `--dry-run` to preview SLURM submissions without
executing them.

## Summary

The benchmark establishes that:

1. **Beam margin** is the single most discriminative feature — better than
   spectral similarity and free to compute.
2. **Calibration works** but is imperfect — all strategies reduce ECE from ~0.5
   to ~0.10, with residual overconfidence in the mid-range.
3. **RoPE positional encoding** substantially improves both prediction quality
   and score calibration, yielding ~20× more identifications at 1% FDR.
4. **Label-free FDR control** is feasible with RoPE's calibrated scores but not
   yet reliable for AlphaNovo base or InstaNovo.
