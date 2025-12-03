# Scaling Laws Experiments

## Overview

This experiment suite investigates how model performance scales with:
1. **Symmetric scaling**: Encoder and decoder scale together
2. **Asymmetric scaling**: Encoder and decoder scale independently

## Motivation

In encoder-decoder architectures for de novo peptide sequencing:
- **Encoder** processes spectral peaks (perception)
- **Decoder** generates peptide sequences (generation)

These tasks may have different complexity requirements. Asymmetric scaling allows us to:
- Discover the optimal compute allocation between encoder and decoder
- Potentially reduce total parameters while maintaining performance
- Understand which component is the bottleneck

## Model Parameters

The AlphaNovo architecture has these key scaling dimensions:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `n_encoder_layers` | Transformer layers in encoder | 9 |
| `n_decoder_layers` | Transformer layers in decoder | 9 |
| `dim_model` | Hidden dimension (shared) | 512 |
| `dim_feedforward` | FFN dimension (shared) | 1024 |
| `n_head` | Attention heads (shared) | 8 |

## Experimental Design

### Phase 1: Symmetric Scaling (Baseline)

Both encoder and decoder share the same number of layers.

| Experiment | n_layers | dim_model | dim_feedforward | Total Params (approx) |
|------------|----------|-----------|-----------------|----------------------|
| `sym_3L` | 3 | 512 | 1024 | ~15M |
| `sym_6L` | 6 | 512 | 1024 | ~25M |
| `sym_9L` | 9 | 512 | 1024 | ~35M |
| `sym_12L` | 12 | 512 | 1024 | ~45M |
| `sym_15L` | 15 | 512 | 1024 | ~55M |

### Phase 2: Asymmetric Scaling - Encoder Heavy

More compute for spectral encoding, less for sequence generation.

| Experiment | n_encoder_layers | n_decoder_layers | Notes |
|------------|------------------|------------------|-------|
| `enc_heavy_12_3` | 12 | 3 | Heavy encoder |
| `enc_heavy_9_3` | 9 | 3 | Medium-heavy encoder |
| `enc_heavy_6_3` | 6 | 3 | Light-heavy encoder |

### Phase 3: Asymmetric Scaling - Decoder Heavy

More compute for sequence generation, less for spectral encoding.

| Experiment | n_encoder_layers | n_decoder_layers | Notes |
|------------|------------------|------------------|-------|
| `dec_heavy_3_12` | 3 | 12 | Heavy decoder |
| `dec_heavy_3_9` | 3 | 9 | Medium-heavy decoder |
| `dec_heavy_3_6` | 3 | 6 | Light-heavy decoder |

### Phase 4: Matched Parameter Count Comparisons

Compare asymmetric configurations with similar total parameter counts.

| Experiment | n_encoder_layers | n_decoder_layers | Total Layers | Comparable to |
|------------|------------------|------------------|--------------|---------------|
| `asym_9_3` | 9 | 3 | 12 | `sym_6L` |
| `asym_3_9` | 3 | 9 | 12 | `sym_6L` |
| `asym_12_6` | 12 | 6 | 18 | `sym_9L` |
| `asym_6_12` | 6 | 12 | 18 | `sym_9L` |

## Metrics to Track

- **Primary**: Peptide recovery rate (exact match)
- **Secondary**:
  - Amino acid precision/recall
  - Per-position accuracy
  - Mass error rate
  - Inference throughput (spectra/second)
- **Efficiency**:
  - Training time per epoch
  - GPU memory usage
  - FLOPs per forward pass

## Expected Outcomes

1. **Scaling law curves**: Plot performance vs. total parameters/compute
2. **Optimal ratio**: Discover if there's a sweet spot for encoder:decoder ratio
3. **Efficiency frontier**: Identify Pareto-optimal configurations

## Implementation Notes

### Code Changes Required

1. **`alphanovo/model/alphanovo.py`**: Add `n_encoder_layers` and `n_decoder_layers` parameters
2. **`config/model/alphanovo.yaml`**: Add config options for separate layer counts
3. **Backward compatibility**: Keep `n_layers` as fallback (applies to both if specific values not set)

### Running the Experiments

```bash
# From repository root
./experiments/scaling_laws/scaling_laws.sh
```

### Hydra Override Examples

```bash
# Symmetric scaling
python scripts/train.py model.n_layers=12

# Asymmetric scaling (encoder heavy)
python scripts/train.py model.n_encoder_layers=12 model.n_decoder_layers=3

# Asymmetric scaling (decoder heavy)
python scripts/train.py model.n_encoder_layers=3 model.n_decoder_layers=12
```
