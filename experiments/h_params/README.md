# Hyperparameter Experiments: BART and T5 Ablations

Ablation study comparing BART and T5 training configurations for encoder-decoder
models trained from scratch.

## References

### Papers

| Model | Paper | ArXiv |
|-------|-------|-------|
| **BART** | Lewis et al. "BART: Denoising Sequence-to-Sequence Pre-training" (ACL 2020) | [1910.13461](https://arxiv.org/abs/1910.13461) |
| **T5** | Raffel et al. "Exploring the Limits of Transfer Learning" (JMLR 2020) | [1910.10683](https://arxiv.org/abs/1910.10683) |
| **mBART** | Liu et al. "Multilingual Denoising Pre-training" (TACL 2020) | [2001.08210](https://arxiv.org/abs/2001.08210) |

### Implementation References

- [fairseq BART](https://github.com/facebookresearch/fairseq/tree/main/examples/bart)
- [fairseq mBART](https://github.com/pytorch/fairseq/blob/master/examples/mbart/README.md)
- [HuggingFace BART config](https://huggingface.co/facebook/bart-base/blob/main/config.json)
- [HuggingFace T5 config](https://huggingface.co/google-t5/t5-small/blob/main/config.json)

---

## Experiment Configurations

### 1. BART Training

Faithful reproduction of BART-base architecture and training settings.

#### Architecture

| Parameter | Value | Source |
|-----------|-------|--------|
| `dim_model` | 768 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"d_model": 768` |
| `dim_feedforward` | 3072 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"encoder_ffn_dim": 3072` |
| `n_layers` | 6 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"encoder_layers": 6` |
| `n_head` | 12 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"encoder_attention_heads": 12` |
| `dropout` | 0.1 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"dropout": 0.1` |
| `activation` | gelu | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"activation_function": "gelu"` |
| `final_layer_norm` | true | Standard transformer practice |
| `scale_embeddings` | true | fairseq BART scales by `sqrt(d_model)` |
| `tie_embeddings` | true | BART ties decoder input/output embeddings |

#### Optimizer

| Parameter | Value | Source |
|-----------|-------|--------|
| `lr` | 3e-4 | Higher LR for training from scratch (fine-tuning uses 3e-5) |
| `weight_decay` | 0.01 | [fairseq BART](https://github.com/pytorch/fairseq/blob/main/examples/bart/README.summarization.md): `--weight-decay 0.01` |
| `betas` | (0.9, 0.98) | [mBART](https://github.com/pytorch/fairseq/blob/master/examples/mbart/README.md): `--adam-betas '(0.9, 0.98)'` |
| `eps` | 1e-6 | [mBART](https://github.com/pytorch/fairseq/blob/master/examples/mbart/README.md): `--adam-eps 1e-06` |

#### Schedule

| Parameter | Value | Source |
|-----------|-------|--------|
| `schedule_type` | polynomial | [fairseq BART](https://github.com/pytorch/fairseq/blob/main/examples/bart/README.summarization.md): `--lr-scheduler polynomial_decay` |
| `polynomial_power` | 1.0 | Linear decay (BART default) |
| `warmup_iters` | 2500 | [mBART](https://github.com/pytorch/fairseq/blob/master/examples/mbart/README.md): `--warmup-updates 2500` |
| `max_steps` | 500000 | [fairseq #1525](https://github.com/pytorch/fairseq/issues/1525): "500K steps" |

#### Regularization

| Parameter | Value | Source |
|-----------|-------|--------|
| `train_label_smoothing` | 0.1 | [fairseq BART](https://github.com/pytorch/fairseq/blob/main/examples/bart/README.summarization.md): `--label-smoothing 0.1` |
| `gradient_clip_val` | 0.1 | [fairseq BART](https://github.com/pytorch/fairseq/blob/main/examples/bart/README.summarization.md): `--clip-norm 0.1` |
| `init_std` | 0.02 | [BART config.json](https://huggingface.co/facebook/bart-base/blob/main/config.json): `"init_std": 0.02` |

#### Run

```bash
uv run python scripts/train.py \
    optimizer=adamw \
    optimizer.lr=3e-4 \
    optimizer.weight_decay=0.01 \
    optimizer.betas='[0.9, 0.98]' \
    optimizer.eps=1e-6 \
    model.dim_model=768 \
    model.dim_feedforward=3072 \
    model.n_layers=6 \
    model.n_head=12 \
    model.activation=gelu \
    model.final_layer_norm=true \
    model.scale_embeddings=true \
    model.tie_embeddings=true \
    training.schedule_type=polynomial \
    training.polynomial_power=1.0 \
    training.warmup_iters=2500 \
    training.max_steps=500000 \
    training.max_epochs=-1 \
    training.train_label_smoothing=0.1 \
    training.gradient_clip_val=0.1 \
    training.init_std=0.02
```

---

### 2. T5-Small Architecture (AdamW)

T5-Small architecture with BART-style training for fair comparison.

#### Architecture

| Parameter | Value | Source |
|-----------|-------|--------|
| `dim_model` | 512 | [T5 config.json](https://huggingface.co/google-t5/t5-small/blob/main/config.json): `"d_model": 512` |
| `dim_feedforward` | 2048 | [T5 config.json](https://huggingface.co/google-t5/t5-small/blob/main/config.json): `"d_ff": 2048` |
| `n_layers` | 6 | [T5 config.json](https://huggingface.co/google-t5/t5-small/blob/main/config.json): `"num_layers": 6` |
| `n_head` | 8 | [T5 config.json](https://huggingface.co/google-t5/t5-small/blob/main/config.json): `"num_heads": 8` |
| `dropout` | 0.1 | [T5 config.json](https://huggingface.co/google-t5/t5-small/blob/main/config.json): `"dropout_rate": 0.1` |
| `activation` | relu | T5 uses ReLU variants |
| `final_layer_norm` | true | T5 applies final LN |
| `scale_embeddings` | false | T5 does NOT scale embeddings |
| `tie_embeddings` | true | T5 ties decoder input/output embeddings |

#### Run

```bash
uv run python scripts/train.py \
    optimizer=adamw \
    optimizer.lr=3e-4 \
    optimizer.weight_decay=0.01 \
    optimizer.betas='[0.9, 0.98]' \
    optimizer.eps=1e-6 \
    model.dim_model=512 \
    model.dim_feedforward=2048 \
    model.n_layers=6 \
    model.n_head=8 \
    model.activation=relu \
    model.final_layer_norm=true \
    model.scale_embeddings=false \
    model.tie_embeddings=true \
    training.schedule_type=polynomial \
    training.polynomial_power=1.0 \
    training.warmup_iters=2500 \
    training.max_steps=500000 \
    training.max_epochs=-1 \
    training.train_label_smoothing=0.1 \
    training.gradient_clip_val=0.1 \
    training.init_std=0.02
```

---

## Key Differences: BART vs T5

| Aspect | BART | T5 |
|--------|------|-----|
| **Layer Norm** | Post-LN (`norm_first=false`) | Pre-LN (`norm_first=true`) |
| **Embedding Scaling** | `sqrt(d_model)` | None |
| **Optimizer** | AdamW | Adafactor |
| **LR Schedule** | Polynomial decay | Inverse square root |
| **Positional Encoding** | Absolute (learned) | Relative (T5-style buckets) |
| **Activation** | GELU | ReLU variants |

Both experiments use absolute positional encodings since T5-style relative
position biases are not implemented in this codebase.

## Batch Size

Both experiments target effective batch size ~8192:

```
effective_batch = batch_size * accumulate_grad_batches * num_gpus * num_nodes
```

Reference: [fairseq #1525](https://github.com/pytorch/fairseq/issues/1525) — BART pretraining used batch size 8192.
