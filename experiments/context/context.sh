#!/usr/bin/env bash
# Context Conditioning Experiments
# =============================================================================
#
# Ablation study for context conditioning with different RT encoding modes.
#
# Usage: ./context.sh [additional_args...]
#        EXPERIMENT=16gpu_context_decoder_rt_concat ./context.sh  # Run single experiment
#
# Environment Variables:
#   EXPERIMENT=name   Run only the specified experiment
#   EXPERIMENT_ID=x   Resume a specific experiment by ID
#
# Features:
#   - Automatic requeueing on preemption/timeout
#   - Checkpoint resumption from last.ckpt
#   - Persistent wandb/comet experiment IDs across restarts

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${PROJECT_DIR}"

# Source reusable training functions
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
# EXPERIMENT CONFIGURATIONS
# =============================================================================

### ================================================
### Context conditioning with RT concat encoding
### ================================================


config_16gpu_context_decoder_rt_concat() {
    NAME="16gpu_context_decoder_rt_concat"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=decoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=concat"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}

config_16gpu_context_encoder_rt_concat() {
    NAME="16gpu_context_encoder_rt_concat"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=concat"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}

config_16gpu_context_encoder_decoder_rt_concat() {
    NAME="16gpu_context_encoder_decoder_rt_concat"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder_decoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=concat"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}


### ================================================
### Context conditioning with RT sum encoding
### ================================================


config_16gpu_context_decoder_rt_sum() {
    NAME="16gpu_context_decoder_rt_sum"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=decoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=sum"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}

config_16gpu_context_encoder_rt_sum() {
    NAME="16gpu_context_encoder_rt_sum"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=sum"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}

config_16gpu_context_encoder_decoder_rt_sum() {
    NAME="16gpu_context_encoder_decoder_rt_sum"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder_decoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=sum"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}


### ================================================
### Context conditioning with no RT
### ================================================
config_16gpu_context_decoder_no_rt() {
    NAME="16gpu_context_decoder_no_rt"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=decoder"
        "model.precursor_encoding.include_rt=false"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}

config_16gpu_context_encoder_no_rt() {
    NAME="16gpu_context_encoder_no_rt"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder"
        "model.precursor_encoding.include_rt=false"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}

config_16gpu_context_encoder_decoder_no_rt() {
    NAME="16gpu_context_encoder_decoder_no_rt"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder_decoder"
        "model.precursor_encoding.include_rt=false"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}

### ================================================
### No context conditioning
### ================================================

config_16gpu_no_context_no_rt() {
    NAME="16gpu_no_context_no_rt"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=false"
        "model.precursor_encoding.include_rt=false"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}


config_16gpu_no_context_rt_sum() {
    NAME="16gpu_no_context_rt_sum"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=false"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=sum"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}


config_16gpu_no_context_rt_concat() {
    NAME="16gpu_no_context_rt_concat"
    NUM_GPUS=8
    NUM_NODES=2
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=false"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=concat"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}



# =============================================================================
# MAIN LOOP
# =============================================================================

# Submit all experiments using the common function
# Supports: EXPERIMENT=name, EXPERIMENT_ID=x
submit_experiments "$@"
