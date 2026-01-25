#!/usr/bin/env bash
# =============================================================================
# Hyperparameter Experiments: BART/mBART + T5-Small Inspired Settings
# =============================================================================
#
# Ablation study for encoder-decoder training from scratch (~40M params).
# Each experiment uses hyperparameters from published literature with
# proper citations and step counts.
#
# Usage: ./h_params.sh [additional_args...]
#        DEBUG=1 ./h_params.sh                    # Run ALL experiments in debug mode
#        DEBUG=1 EXPERIMENT=baseline ./h_params.sh  # Run single experiment in debug mode
#
# Environment Variables:
#   DEBUG=1           Enable debug mode (tiny model, limited data, short runs)
#   EXPERIMENT=name   Run only the specified experiment (e.g., baseline, bart_training)
#   EXPERIMENT_ID=x   Resume a specific experiment by ID
#   TIME_OVERRIDE=t   Override time limit in debug mode (e.g., 00:05:00 for 5 min)
#
# Features:
#   - Automatic requeueing on preemption/timeout
#   - Checkpoint resumption from last.ckpt
#   - Persistent wandb/comet experiment IDs across restarts
#   - max_steps based training (instead of max_epochs)
#   - BART-style weight initialization and LR schedules
#
# Debug Mode (DEBUG=1):
#   - Tiny model (dim_model=32, n_layers=1, n_head=2)
#   - Limited files (limit_loaded_files=2)
#   - Short training (100 steps, 10 warmup)
#   - Short time limit (15 min)
#   - Single GPU, reduced memory (32G)
#
# =============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${PROJECT_DIR}"

source "${PROJECT_DIR}/scripts/training_functions.sh"

# Detect cluster
HOSTNAME=$(hostname)
case "$HOSTNAME" in
    hpcl*)        DEFAULT_GPU_TYPE="h100"; DEFAULT_PARTITION="p.hpcl94g" ;;
    *dais*|dnode*) DEFAULT_GPU_TYPE="h200"; DEFAULT_PARTITION="" ;;
    *raven*|r*)   DEFAULT_GPU_TYPE="a100"; DEFAULT_PARTITION="" ;;
    *)            DEFAULT_GPU_TYPE=""; DEFAULT_PARTITION="" ;;
esac

# =============================================================================
# DEBUG MODE CONFIGURATION
# =============================================================================
# Set DEBUG=1 to run fast experiments for testing requeueing logic
DEBUG="${DEBUG:-0}"

if [[ "${DEBUG}" -eq 1 ]]; then
    echo "========================================"
    echo "DEBUG MODE ENABLED"
    echo "  - Tiny model architecture"
    echo "  - Limited files (2)"
    echo "  - Short training (100 steps)"
    echo "  - 15 minute time limit"
    echo "  - Single GPU, reduced memory"
    echo ""
    echo "Quick requeue test (force timeout after 5 min):"
    echo "  DEBUG=1 EXPERIMENT=baseline TIME_OVERRIDE=00:05:00 ./h_params.sh"
    echo "========================================"
fi

# =============================================================================
# SHARED CONFIGURATION
# =============================================================================
RANDOM_SEED=3407

# =============================================================================
# DEBUG OVERRIDES
# =============================================================================
# Apply debug settings to make experiments run quickly for testing
# Called after each config_* function when DEBUG=1
apply_debug_overrides() {
    # Tiny model architecture (matching test.yaml)
    DEBUG_MODEL_OVERRIDES=(
        "model.dim_model=32"
        "model.dim_feedforward=64"
        "model.n_layers=1"
        "model.n_head=2"
        "model.dropout=0.0"
    )

    # Short training for quick iteration
    DEBUG_TRAINING_OVERRIDES=(
        "training.max_steps=100"
        "training.warmup_iters=10"
        "training.validate_before_training=false"
        "training.val_check_interval=50"
        "training.checkpoint.every_n_train_steps=25"
        "debug.limit_train_batches=50"   # Limit to 200 batches per epoch (much faster)
        "debug.limit_val_batches=10"      # Limit validation batches too
    )

    # Limited data loading
    DEBUG_DATA_OVERRIDES=(
        "data.limit_loaded_files=2"
        "loaders.train.batch_size=16"
        "training.accumulate_grad_batches=1"
    )

    # Replace model overrides (filter out model.* and training.* we're overriding)
    local filtered_overrides=()
    for override in "${HYDRA_OVERRIDES[@]}"; do
        case "${override}" in
            model.dim_model=*|model.dim_feedforward=*|model.n_layers=*|model.n_head=*|model.dropout=*)
                ;; # Skip - replaced by debug
            training.max_steps=*|training.warmup_iters=*|training.validate_before_training=*|training.val_check_interval=*|training.checkpoint.every_n_train_steps=*)
                ;; # Skip - replaced by debug
            loaders.train.batch_size=*|training.accumulate_grad_batches=*|data.limit_loaded_files=*)
                ;; # Skip - replaced by debug
            *)
                filtered_overrides+=("${override}")
                ;;
        esac
    done

    HYDRA_OVERRIDES=(
        "${filtered_overrides[@]}"
        "${DEBUG_MODEL_OVERRIDES[@]}"
        "${DEBUG_TRAINING_OVERRIDES[@]}"
        "${DEBUG_DATA_OVERRIDES[@]}"
    )

    # Reduce resources
    NUM_GPUS=1
    NUM_NODES=1
    # Allow TIME_OVERRIDE for even shorter tests (e.g., 5 min to test requeueing)
    TIME="${TIME_OVERRIDE:-00:15:00}"

    # Add debug suffix to name
    NAME="${NAME}_debug"
}

# =============================================================================
# EXPERIMENT CONFIGURATIONS
# =============================================================================

# -----------------------------------------------------------------------------
# 1. Baseline: Current AlphaNovo settings (control)
# -----------------------------------------------------------------------------
# Purpose: Control experiment with current hyperparameters to enable
#          comparison with literature-inspired settings.
#
# Note: Uses same step count as literature experiments for fair comparison.
#       Original AlphaNovo used epoch-based training; converted to steps here.
# -----------------------------------------------------------------------------
config_baseline() {
    NAME="hparams_baseline"
    NUM_GPUS=8
    NUM_NODES=1
    TIME="23:50:00"

    # Match step count with literature experiments for fair comparison
    local MAX_STEPS=500000
    local WARMUP_STEPS=1000  # Original AlphaNovo warmup

    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "loaders.train.batch_size=256"
        "training.accumulate_grad_batches=1"
        "training.validate_before_training=false"
        "training.max_steps=${MAX_STEPS}"
        "training.max_epochs=-1"
        "training.seed.random_seed=${RANDOM_SEED}"

        # Architecture: Current AlphaNovo defaults
        "model.dim_model=768"
        "model.dim_feedforward=1024"  # Note: 1.3x ratio (atypical)
        "model.n_layers=9"
        "model.n_head=8"
        "model.dropout=0.0"
        "model.norm_first=false"      # Post-LN
        "model.activation=relu"

        # Optimizer: Current defaults
        "training.learning_rate=5e-4"
        "training.weight_decay=1e-5"
        "training.betas=[0.9,0.999]"
        "training.eps=1e-8"

        # Schedule: Cosine with warmup
        "training.schedule_type=cosine"
        "training.warmup_iters=${WARMUP_STEPS}"

        # Regularization
        "training.train_label_smoothing=0.01"
        "training.gradient_clip_val=1.0"

        # Initialization: PyTorch default (xavier_uniform)
        "training.init_std=null"
    )
}

# -----------------------------------------------------------------------------
# 2. BART/mBART Training Settings (current architecture)
# -----------------------------------------------------------------------------
# Sources:
#   - BART paper: https://arxiv.org/abs/1910.13461
#   - BART training: https://github.com/pytorch/fairseq/issues/1525
#     "500K steps, batch size 8192, 256 GPUs, 11-12 days"
#   - mBART fine-tuning: https://github.com/pytorch/fairseq/blob/master/examples/mbart/README.md
#     adam_betas=(0.9, 0.98), eps=1e-6, label_smoothing=0.2, dropout=0.3
#   - fairseq polynomial_decay: https://fairseq.readthedocs.io/en/latest/lr_scheduler.html
#
# Key BART/mBART hyperparameters:
#   - 500K training steps (pretraining)
#   - Polynomial decay LR schedule (power=1.0 for linear)
#   - Adam with betas=(0.9, 0.98), eps=1e-6
#   - Weight initialization: N(0, 0.02)
#   - Warmup: ~2500 steps for fine-tuning, longer for pretraining
#   - Label smoothing: 0.1-0.2
#   - Dropout: 0.1-0.3
#   - Gradient clipping: 0.1
# -----------------------------------------------------------------------------
config_bart_training() {
    NAME="hparams_bart_training"
    NUM_GPUS=8
    NUM_NODES=1
    TIME="23:50:00"

    # BART pretraining: 500K steps
    # Source: https://github.com/pytorch/fairseq/issues/1525
    local MAX_STEPS=500000
    # Warmup ~0.5% of total (BART-style for pretraining)
    local WARMUP_STEPS=2500

    # BART effective batch size: 8192 (from fairseq issue #1525)
    # 64 * 16 * 8 GPUs * 1 node = 8192
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "loaders.train.batch_size=256"
        "training.accumulate_grad_batches=4"
        "training.validate_before_training=false"
        "training.max_steps=${MAX_STEPS}"
        "training.max_epochs=-1"
        "training.seed.random_seed=${RANDOM_SEED}"

        # Architecture: BART-base
        # Source: https://huggingface.co/facebook/bart-base/config.json
        "model.dim_model=768"         # BART-base: 768
        "model.dim_feedforward=3072"  # BART-base: 3072 (4x ratio)
        "model.n_layers=6"            # BART-base: 6 encoder + 6 decoder
        "model.n_head=12"             # BART-base: 12 heads (768/12 = 64 per head)
        "model.dropout=0.1"           # BART: 0.1
        "model.norm_first=false"      # BART uses Post-LN
        "model.activation=gelu"       # BART uses GELU

        # BART-specific architectural features
        # Source: fairseq BART implementation
        "model.final_layer_norm=true"   # BART has final LayerNorm after all layers
        "model.scale_embeddings=true"   # BART scales embeddings by sqrt(dim_model)
        "model.tie_embeddings=true"     # BART ties decoder input/output embeddings

        # Optimizer: BART/mBART settings
        # Source: https://github.com/pytorch/fairseq/blob/master/examples/mbart/README.md
        "training.learning_rate=3e-4"  # Higher for training from scratch
        "training.weight_decay=0.01"   # BART from-scratch training
        "training.betas=[0.9,0.98]"    # mBART: adam-betas '(0.9, 0.98)'
        "training.eps=1e-6"            # mBART: adam-eps 1e-06

        # Schedule: BART uses polynomial decay
        # Source: fairseq polynomial_decay_schedule
        "training.schedule_type=polynomial"
        "training.polynomial_power=1.0"  # Linear decay (BART default)
        "training.warmup_iters=${WARMUP_STEPS}"

        # Regularization: BART/mBART settings
        "training.train_label_smoothing=0.1"  # BART: 0.1, mBART: 0.2
        "training.gradient_clip_val=0.1"      # BART from-scratch

        # Initialization: BART uses N(0, 0.02)
        # Source: fairseq BART implementation
        "training.init_std=0.02"
    )
}

# -----------------------------------------------------------------------------
# 3. T5-Small Architecture + BART Training
# -----------------------------------------------------------------------------
# Sources:
#   - T5 paper: https://arxiv.org/abs/1910.10683 (Raffel et al., 2020)
#   - T5 training: 2^19 = 524,288 steps with Adafactor + inverse sqrt LR
#     Source: https://github.com/google-research/text-to-text-transfer-transformer
#   - T5-Small architecture: d_model=512, d_ff=2048, n_layers=6, n_heads=8
#     Source: https://huggingface.co/docs/transformers/model_doc/t5
#
# T5-Small specs (~60M params):
#   - dim_model: 512
#   - dim_feedforward: 2048 (4x ratio)
#   - n_layers: 6 (encoder) + 6 (decoder)
#   - n_head: 8
#   - dropout: 0.1
#
# Note: We use BART training settings (AdamW + polynomial decay) instead of
#       T5's Adafactor + inverse sqrt, as AdamW is more standard and the
#       polynomial schedule is well-tested in fairseq.
# -----------------------------------------------------------------------------
config_t5_architecture() {
    NAME="hparams_t5_architecture"
    NUM_GPUS=8
    NUM_NODES=1
    TIME="23:50:00"

    # T5: 2^19 = 524,288 steps, we use 500K for consistency with BART
    local MAX_STEPS=500000
    local WARMUP_STEPS=2500

    # BART effective batch size: 8192 (matching bart_training experiment)
    # 64 batch size * 16 accumulate grad batches * 8 GPUs * 1 node = 8192
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "loaders.train.batch_size=256"
        "training.accumulate_grad_batches=4"
        "training.validate_before_training=false"
        "training.max_steps=${MAX_STEPS}"
        "training.max_epochs=-1"
        "training.seed.random_seed=${RANDOM_SEED}"

        # Architecture: T5-Small inspired
        # Source: https://huggingface.co/docs/transformers/model_doc/t5
        "model.dim_model=512"         # T5-Small: 512
        "model.dim_feedforward=2048"  # T5-Small: 2048 (4x ratio)
        "model.n_layers=6"            # T5-Small: 6 layers each
        "model.n_head=8"              # T5-Small: 8 heads
        "model.dropout=0.1"           # T5: 0.1
        "model.norm_first=true"       # T5 uses Pre-LN (RMSNorm, approximated with LayerNorm)
        "model.activation=relu"       # T5 uses relu variants (gelu_new in some versions)

        # T5-specific architectural features
        # Source: https://arxiv.org/abs/1910.10683
        "model.final_layer_norm=true"   # T5 has final LayerNorm after all layers
        "model.scale_embeddings=false"  # T5 does NOT scale embeddings (unlike BART)
        "model.tie_embeddings=true"     # T5 ties decoder input/output embeddings

        # Optimizer: BART-style (more stable than Adafactor for our setup)
        "training.learning_rate=3e-4"
        "training.weight_decay=0.01"
        "training.betas=[0.9,0.98]"
        "training.eps=1e-6"

        # Schedule: Polynomial decay (BART-style)
        # Note: T5 uses inverse sqrt with Adafactor, but polynomial
        # is more compatible with AdamW
        "training.schedule_type=polynomial"
        "training.polynomial_power=1.0"
        "training.warmup_iters=${WARMUP_STEPS}"

        # Regularization
        "training.train_label_smoothing=0.1"
        "training.gradient_clip_val=0.1"

        # Initialization: BART-style N(0, 0.02)
        "training.init_std=0.02"
    )
}

# -----------------------------------------------------------------------------
# 4. T5-Small with Original Adafactor Optimizer
# -----------------------------------------------------------------------------
# Sources:
#   - T5 paper: https://arxiv.org/abs/1910.10683 (Raffel et al., 2020)
#     "We use the Adafactor optimizer" (Section 3.1.4)
#   - Adafactor paper: https://arxiv.org/abs/1804.04235 (Shazeer & Stern, 2018)
#
# T5 Training Settings:
#   - Optimizer: Adafactor with relative_step=True
#   - Learning rate: Automatically determined by Adafactor (inverse sqrt decay)
#   - Warmup: 10,000 steps
#   - Total steps: 2^19 = 524,288 (we use 500K for consistency)
#   - Batch size: 128 sequences of 512 tokens
#
# Adafactor key features (from paper):
#   - "Adafactor is an Adam-like optimizer with sub-linear memory costs"
#   - "We do not store a first moment estimate"
#   - "We factor the second moment estimate... reducing memory by a factor of O(n)"
#   - Uses inverse square root LR decay when relative_step=True
# -----------------------------------------------------------------------------
config_t5_adafactor() {
    NAME="hparams_t5_adafactor"
    NUM_GPUS=8
    NUM_NODES=1
    TIME="23:50:00"

    # T5: 2^19 = 524,288 steps, we use 500K for consistency
    local MAX_STEPS=500000
    # T5 uses 10,000 warmup steps (Section 3.1.4)
    local WARMUP_STEPS=10000

    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "loaders.train.batch_size=256"
        "training.accumulate_grad_batches=4"
        "training.validate_before_training=false"
        "training.max_steps=${MAX_STEPS}"
        "training.max_epochs=-1"
        "training.seed.random_seed=${RANDOM_SEED}"

        # Architecture: T5-Small (same as config_t5_architecture)
        # Source: https://huggingface.co/google-t5/t5-small/blob/main/config.json
        "model.dim_model=512"         # T5-Small: d_model=512
        "model.dim_feedforward=2048"  # T5-Small: d_ff=2048 (4x ratio)
        "model.n_layers=6"            # T5-Small: num_layers=6
        "model.n_head=8"              # T5-Small: num_heads=8
        "model.dropout=0.1"           # T5: dropout_rate=0.1
        "model.norm_first=true"       # T5 uses Pre-LN
        "model.activation=relu"       # T5 uses relu variants

        # T5-specific architectural features
        "model.final_layer_norm=true"
        "model.scale_embeddings=false"
        "model.tie_embeddings=true"

        # Optimizer: Original T5 Adafactor settings
        # Source: T5 paper Section 3.1.4, Adafactor paper
        "training.optimizer_type=adafactor"
        "training.schedule_type=inverse_sqrt"  # Adafactor uses inverse sqrt LR decay
        "training.warmup_iters=${WARMUP_STEPS}"
        # Note: learning_rate is ignored when Adafactor uses relative_step=True
        # Adafactor automatically computes LR based on parameter scale

        # Regularization (T5 defaults)
        "training.train_label_smoothing=0.0"  # T5 doesn't use label smoothing by default
        "training.gradient_clip_val=1.0"      # Adafactor uses clip_threshold=1.0

        # Initialization: T5 uses different initialization
        # T5 uses initializer_factor=1.0 which scales Xavier init
        "training.init_std=null"  # Use PyTorch default (Xavier uniform)
    )
}

# =============================================================================
# MAIN LOOP
# =============================================================================

# Submit all experiments using the common function
# Supports: DEBUG=1, EXPERIMENT=name, EXPERIMENT_ID=x
submit_experiments "$@"
