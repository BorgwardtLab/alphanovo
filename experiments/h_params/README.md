# Hyperparameter Experiments: BART and T5 Ablations

This directory contains hyperparameter experiments comparing BART and T5 training configurations for encoder-decoder models trained from scratch.

## References

### Primary Papers

| Model | Paper | ArXiv |
|-------|-------|-------|
| **BART** | Lewis et al. "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension" (ACL 2020) | [1910.13461](https://arxiv.org/abs/1910.13461) |
| **T5** | Raffel et al. "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer" (JMLR 2020) | [1910.10683](https://arxiv.org/abs/1910.10683) |
| **mBART** | Liu et al. "Multilingual Denoising Pre-training for Neural Machine Translation" (TACL 2020) | [2001.08210](https://arxiv.org/abs/2001.08210) |
| **Adafactor** | Shazeer & Stern "Adafactor: Adaptive Learning Rates with Sublinear Memory Cost" (ICML 2018) | [1804.04235](https://arxiv.org/abs/1804.04235) |

### Implementation References

- [fairseq BART](https://github.com/facebookresearch/fairseq/tree/main/examples/bart)
- [fairseq mBART](https://github.com/pytorch/fairseq/blob/master/examples/mbart/README.md)
- [HuggingFace BART config](https://huggingface.co/facebook/bart-base/blob/main/config.json)
- [HuggingFace T5 config](https://huggingface.co/google-t5/t5-small/blob/main/config.json)
- [Google T5 repository](https://github.com/google-research/text-to-text-transfer-transformer)

---

## Experiment Configurations

### 1. BART Training (`config_bart_training`)

Faithful reproduction of BART-base architecture and training settings.

#### Architecture Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| `dim_model` | 768 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"d_model": 768` |
| `dim_feedforward` | 3072 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"encoder_ffn_dim": 3072, "decoder_ffn_dim": 3072` |
| `n_layers` | 6 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"encoder_layers": 6, "decoder_layers": 6` |
| `n_head` | 12 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"encoder_attention_heads": 12, "decoder_attention_heads": 12` |
| `dropout` | 0.1 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"dropout": 0.1` |
| `activation` | gelu | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"activation_function": "gelu"` |
| `norm_first` | false | BART uses Post-LN. [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"normalize_before": false` |

#### Architectural Features

| Feature | Value | Source |
|---------|-------|--------|
| `final_layer_norm` | true | Standard transformer practice; BART applies final LN |
| `scale_embeddings` | true | fairseq BART scales embeddings by `sqrt(d_model)`. Note: [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json) shows `"scale_embedding": false` for HuggingFace version |
| `tie_embeddings` | true | BART ties decoder input/output embeddings (standard practice) |

#### Optimizer Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| `learning_rate` | 3e-4 | Higher LR for training from scratch (fine-tuning uses 3e-5) |
| `weight_decay` | 0.01 | [fairseq BART fine-tuning](https://github.com/pytorch/fairseq/blob/main/examples/bart/README.summarization.md): `--weight-decay 0.01` |
| `betas` | (0.9, 0.98) | [mBART README](https://github.com/pytorch/fairseq/blob/master/examples/mbart/README.md): `--adam-betas '(0.9, 0.98)'` |
| `eps` | 1e-6 | [mBART README](https://github.com/pytorch/fairseq/blob/master/examples/mbart/README.md): `--adam-eps 1e-06` |

#### Schedule Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| `schedule_type` | polynomial | [fairseq BART](https://github.com/pytorch/fairseq/blob/main/examples/bart/README.summarization.md): `--lr-scheduler polynomial_decay` |
| `polynomial_power` | 1.0 | Linear decay (power=1.0 is BART default) |
| `warmup_iters` | 2500 | [mBART README](https://github.com/pytorch/fairseq/blob/master/examples/mbart/README.md): `--warmup-updates 2500` |
| `max_steps` | 500,000 | [fairseq issue #1525](https://github.com/pytorch/fairseq/issues/1525): "500K steps" for BART pretraining |

#### Regularization Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| `label_smoothing` | 0.1 | [fairseq BART](https://github.com/pytorch/fairseq/blob/main/examples/bart/README.summarization.md): `--label-smoothing 0.1` |
| `gradient_clip_val` | 0.1 | [fairseq BART](https://github.com/pytorch/fairseq/blob/main/examples/bart/README.summarization.md): `--clip-norm 0.1` |

#### Initialization

| Parameter | Value | Source |
|-----------|-------|--------|
| `init_std` | 0.02 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"init_std": 0.02` |

---

### 2. T5-Small Architecture (`config_t5_architecture`)

T5-Small architecture with BART-style training (AdamW instead of Adafactor).

#### Architecture Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| `dim_model` | 512 | [T5 config.json](https://huggingface.co/google-t5/t5-small/blob/main/config.json): `"d_model": 512` |
| `dim_feedforward` | 2048 | [T5 config.json](https://huggingface.co/google-t5/t5-small/blob/main/config.json): `"d_ff": 2048` (4x ratio) |
| `n_layers` | 6 | [T5 config.json](https://huggingface.co/google-t5/t5-small/blob/main/config.json): `"num_layers": 6` |
| `n_head` | 8 | [T5 config.json](https://huggingface.co/google-t5/t5-small/blob/main/config.json): `"num_heads": 8` |
| `dropout` | 0.1 | [T5 config.json](https://huggingface.co/google-t5/t5-small/blob/main/config.json): `"dropout_rate": 0.1` |
| `activation` | relu | T5 uses ReLU variants (gelu_new in some versions) |
| `norm_first` | true | T5 uses Pre-LN with RMSNorm (approximated with LayerNorm) |

#### Architectural Features

| Feature | Value | Source |
|---------|-------|--------|
| `final_layer_norm` | true | T5 applies final layer normalization |
| `scale_embeddings` | false | T5 does NOT scale embeddings (unlike BART) |
| `tie_embeddings` | true | T5 ties decoder input/output embeddings |

#### Optimizer Parameters (BART-style)

> **Note:** Original T5 uses Adafactor optimizer with inverse square root LR schedule.
> This experiment uses AdamW for fair comparison with BART experiment.
> See `config_t5_adafactor` for original T5 optimizer settings.

| Parameter | Value | Original T5 |
|-----------|-------|-------------|
| `optimizer` | AdamW | Adafactor |
| `learning_rate` | 3e-4 | 1.0 (with Adafactor scaling) |
| `weight_decay` | 0.01 | N/A (Adafactor has built-in decay) |
| `betas` | (0.9, 0.98) | N/A |
| `eps` | 1e-6 | N/A |

#### Schedule Parameters

| Parameter | Value | Original T5 Source |
|-----------|-------|-------------------|
| `schedule_type` | polynomial | inverse_sqrt (T5 original) |
| `polynomial_power` | 1.0 | Linear decay (matching BART) |
| `warmup_iters` | 2500 | 10,000 steps ([T5 paper](https://arxiv.org/abs/1910.10683)) |
| `max_steps` | 500,000 | 2^19 = 524,288 steps ([T5 paper](https://arxiv.org/abs/1910.10683)) |

#### Regularization Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| `label_smoothing` | 0.1 | BART-style (T5 original uses 0.0) |
| `gradient_clip_val` | 0.1 | BART-style |

#### Initialization

| Parameter | Value | Source |
|-----------|-------|--------|
| `init_std` | 0.02 | BART-style N(0, 0.02) |

---

### 3. T5 with Adafactor (`config_t5_adafactor`)

T5 architecture with original Adafactor optimizer and inverse sqrt LR schedule.

#### Architecture Parameters

Same as `config_t5_architecture` - see above.

#### Optimizer Parameters (Original T5)

| Parameter | Value | Source |
|-----------|-------|--------|
| `optimizer_type` | adafactor | [T5 paper](https://arxiv.org/abs/1910.10683) Section 3.1.4: "We use the Adafactor optimizer" |
| `learning_rate` | auto | Adafactor with `relative_step=True` computes LR automatically |
| `schedule_type` | inverse_sqrt | [T5 paper](https://arxiv.org/abs/1910.10683): "inverse square root learning rate schedule" |
| `warmup_iters` | 10,000 | [T5 paper](https://arxiv.org/abs/1910.10683): Standard T5 warmup |

#### Adafactor Details

From the [Adafactor paper](https://arxiv.org/abs/1804.04235):

> "Adafactor is an Adam-like optimizer with sub-linear memory costs"

Key features:
- Does not store first moment estimate (unlike Adam)
- Factors second moment estimate, reducing memory by O(n)
- Uses `clip_threshold=1.0` for gradient clipping
- `relative_step=True` enables built-in inverse sqrt LR decay

#### Schedule Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| `schedule_type` | inverse_sqrt | T5's default schedule |
| `warmup_iters` | 10,000 | [T5 training config](https://github.com/google-research/text-to-text-transfer-transformer) |
| `max_steps` | 500,000 | Based on T5's 2^19 = 524,288 steps |

#### Regularization

| Parameter | Value | Source |
|-----------|-------|--------|
| `label_smoothing` | 0.0 | T5 doesn't use label smoothing by default |
| `gradient_clip_val` | 1.0 | Adafactor default `clip_threshold` |
| `init_std` | null | T5 uses Xavier uniform (PyTorch default) |

---

## Key Differences: BART vs T5

| Aspect | BART | T5 |
|--------|------|-----|
| **Layer Normalization** | Post-LN (`norm_first=false`) | Pre-LN (`norm_first=true`) |
| **Normalization Type** | LayerNorm | RMSNorm (we use LayerNorm) |
| **Embedding Scaling** | Yes (`sqrt(d_model)`) | No |
| **Optimizer** | AdamW | Adafactor |
| **LR Schedule** | Polynomial decay | Inverse square root |
| **Positional Encoding** | Absolute (learned) | Relative (T5-style buckets) |
| **Activation** | GELU | ReLU variants |

### Positional Encoding Note

Both BART and T5 use different positional encoding schemes:
- **BART**: Learned absolute positional embeddings (standard transformer)
- **T5**: Relative position biases (not implemented in this codebase)

Our implementation uses absolute positional encodings for both experiments.

---

## Batch Size Calculations

Both experiments target an effective batch size of ~8192 tokens:

```
effective_batch_size = batch_size × accumulate_grad_batches × num_gpus × num_nodes
                     = 64 × 16 × 8 × 1
                     = 8192
```

Reference: [fairseq issue #1525](https://github.com/pytorch/fairseq/issues/1525) mentions BART pretraining used "batch size 8192".

---

## Running the Experiments

```bash
# Run all experiments
./experiments/h_params/h_params.sh
```

---

## Changelog

- **2025-01-23**: Added BART-specific architectural features (`final_layer_norm`, `scale_embeddings`, `tie_embeddings`)
- **2025-01-23**: Corrected BART architecture (dim_feedforward=3072, n_layers=6, n_head=12, activation=gelu)
- **2025-01-23**: Added T5 architectural features documentation
- **2025-01-23**: Created comprehensive documentation with paper references
