# Target-Decoy FDR Estimation

## Overview

Target-Decoy FDR is a method to estimate the false discovery rate of peptide identifications by generating artificial "decoy" sequences and measuring how often they are matched.

## Concept

```
                    De Novo Predictions
                           │
              ┌────────────┼────────────┐
              │            │            │
              ▼            ▼            ▼
        Matches        Matches       Neither
        Target         Decoy         (Unknown)
        Database       Database
              │            │
              │            │
        Potentially    Likely False
        Correct        Discovery
```

The key insight: if a prediction matches a decoy sequence, it's almost certainly a false discovery. The ratio of decoy hits to target hits estimates the overall false discovery rate.

## Decoy Generation

### Reverse Method (Default)

Reverse the internal residues while keeping N- and C-terminal amino acids fixed:

```
Target:  PEPTIDER
         ↓
Decoy:   PEPITDER  (P + reverse(EPTIDE) + R)
```

Keeping terminals fixed preserves enzyme cleavage patterns.

### Shuffle Method

Randomly shuffle internal residues:

```
Target:  PEPTIDER
         ↓
Decoy:   PEDTIPER  (P + shuffle(EPTIDE) + R)
```

## FDR Calculation

```
FDR = (decoy_hits + 1) / target_hits
```

The "+1" provides a conservative estimate and prevents FDR = 0 when no decoys are found.

### Q-Value

Q-value is the minimum FDR at which a prediction would be accepted. Predictions are sorted by score, and the q-value at each position is the cumulative FDR.

## Monodelphis Benchmark Results

### Classification Results

| Method | Total | Targets | Decoys | Neither | Target Rate | Decoy Rate |
|--------|-------|---------|--------|---------|-------------|------------|
| AlphaNovo | 571,078 | 20,060 | 640 | 550,378 | 3.5% | 0.1% |
| InstaNovo | 460,174 | 23,524 | 678 | 435,972 | 5.1% | 0.1% |

### Score Thresholds at FDR Levels

**AlphaNovo:**
| FDR Threshold | Score Cutoff | Targets Passing | Decoys Passing | Estimated FDR |
|---------------|--------------|-----------------|----------------|---------------|
| 1% | 0.7833 | 18,859 | 187 | 1.00% |
| 5% | 0.1541 | 20,060 | 640 | 3.20% |

**InstaNovo:**
| FDR Threshold | Score Cutoff | Targets Passing | Decoys Passing | Estimated FDR |
|---------------|--------------|-----------------|----------------|---------------|
| 1% | 0.9392 | 13,271 | 131 | 0.99% |
| 5% | 0.0017 | 23,524 | 678 | 2.89% |

## Interpretation

1. **Low decoy hit rate (~0.1%)** indicates both methods are highly specific - predictions look like real peptide sequences, not random noise.

2. **Target/Decoy ratio** of ~31-35 means for every ~32 target matches, only 1 is a decoy. This translates to ~3% FDR.

3. **"Neither" category** (95-96%) represents predictions that don't match target or decoy databases. These could be:
   - Incorrect predictions
   - Novel peptides not in the reference database
   - PTM variants
   - Non-canonical cleavage products

4. **Score calibration differs**:
   - InstaNovo requires higher scores (>0.94) to achieve 1% FDR
   - AlphaNovo achieves 1% FDR at lower scores (>0.78)
   - This reflects different score distributions, not necessarily different accuracy

## Usage

```bash
uv run python scripts/target_decoy_fdr.py \
    -p predictions.csv \
    -f database.fasta \
    -o output_dir/ \
    --seq-col peptide_prediction_detokenized_unmodified \
    --score-col score \
    --decoy-method reverse
```

## Output Files

- `predictions_with_td_fdr.csv` - Predictions with target/decoy labels and q-values
- `td_fdr_summary.csv` - Summary statistics at each FDR threshold
