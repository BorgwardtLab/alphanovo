#!/usr/bin/env bash
# Script to submit scaling law experiments
# Each experiment is defined as a function - all config_* functions are auto-discovered
# Usage: ./scaling_laws.sh [additional_args...]
# Example: ./scaling_laws.sh
# Example: ./scaling_laws.sh --config-path custom.yaml

set -euo pipefail

# All arguments are passed to BASE_SCRIPT
SCRIPT_ARGS=("$@")

# =============================================================================
# DEFAULTS (can be overridden per-experiment)
# =============================================================================
DEFAULT_GPU_TYPE="h200"
DEFAULT_NUM_GPUS=1
DEFAULT_CPUS_PER_GPU=12
DEFAULT_MEM_PER_GPU="243G"
DEFAULT_TIME="1-00:00:00"

# Base script template
BASE_SCRIPT="scripts/training_run_dais.sh"

# Common training settings for all scaling experiments
COMMON_OVERRIDES=(
    "training.learning_rate=3e-4"
    "training.weight_decay=1e-2"
    "training.accumulate_grad_batches=8"
)

# =============================================================================
# SYMMETRIC SCALING EXPERIMENTS
# Both encoder and decoder share the same number of layers
# =============================================================================

config_sym_3L() {
    NAME="sym_3L"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_layers=3"
        "model.n_encoder_layers=null"
        "model.n_decoder_layers=null"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,symmetric,n_layers_3]"
    )
}

config_sym_6L() {
    NAME="sym_6L"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_layers=6"
        "model.n_encoder_layers=null"
        "model.n_decoder_layers=null"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,symmetric,n_layers_6]"
    )
}

config_sym_9L() {
    NAME="sym_9L"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_layers=9"
        "model.n_encoder_layers=null"
        "model.n_decoder_layers=null"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,symmetric,n_layers_9]"
    )
}

config_sym_12L() {
    NAME="sym_12L"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_layers=12"
        "model.n_encoder_layers=null"
        "model.n_decoder_layers=null"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,symmetric,n_layers_12]"
    )
}

config_sym_15L() {
    NAME="sym_15L"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_layers=15"
        "model.n_encoder_layers=null"
        "model.n_decoder_layers=null"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,symmetric,n_layers_15]"
    )
}

# =============================================================================
# ASYMMETRIC SCALING: ENCODER HEAVY
# More layers in encoder, fewer in decoder
# =============================================================================

config_enc_heavy_12_3() {
    NAME="enc_heavy_12_3"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=12"
        "model.n_decoder_layers=3"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,encoder_heavy,enc_12,dec_3]"
    )
}

config_enc_heavy_9_3() {
    NAME="enc_heavy_9_3"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=9"
        "model.n_decoder_layers=3"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,encoder_heavy,enc_9,dec_3]"
    )
}

config_enc_heavy_6_3() {
    NAME="enc_heavy_6_3"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=6"
        "model.n_decoder_layers=3"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,encoder_heavy,enc_6,dec_3]"
    )
}

# =============================================================================
# ASYMMETRIC SCALING: DECODER HEAVY
# Fewer layers in encoder, more in decoder
# =============================================================================

config_dec_heavy_3_12() {
    NAME="dec_heavy_3_12"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=3"
        "model.n_decoder_layers=12"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,decoder_heavy,enc_3,dec_12]"
    )
}

config_dec_heavy_3_9() {
    NAME="dec_heavy_3_9"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=3"
        "model.n_decoder_layers=9"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,decoder_heavy,enc_3,dec_9]"
    )
}

config_dec_heavy_3_6() {
    NAME="dec_heavy_3_6"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=3"
        "model.n_decoder_layers=6"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,decoder_heavy,enc_3,dec_6]"
    )
}

# =============================================================================
# ASYMMETRIC SCALING: MATCHED PARAMETER COUNT COMPARISONS
# Compare different enc/dec ratios with similar total layer counts
# =============================================================================

# Total 12 layers (compare with sym_6L)
config_asym_9_3() {
    NAME="asym_9_3"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=9"
        "model.n_decoder_layers=3"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,matched_params,total_12,enc_9,dec_3]"
    )
}

config_asym_3_9() {
    NAME="asym_3_9"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=3"
        "model.n_decoder_layers=9"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,matched_params,total_12,enc_3,dec_9]"
    )
}

config_asym_6_6() {
    NAME="asym_6_6"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=6"
        "model.n_decoder_layers=6"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,matched_params,total_12,enc_6,dec_6]"
    )
}

# Total 18 layers (compare with sym_9L)
config_asym_12_6() {
    NAME="asym_12_6"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=12"
        "model.n_decoder_layers=6"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,matched_params,total_18,enc_12,dec_6]"
    )
}

config_asym_6_12() {
    NAME="asym_6_12"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=6"
        "model.n_decoder_layers=12"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,matched_params,total_18,enc_6,dec_12]"
    )
}

config_asym_9_9() {
    NAME="asym_9_9"
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=(
        "${COMMON_OVERRIDES[@]}"
        "model.n_encoder_layers=9"
        "model.n_decoder_layers=9"
        "logs.prefix=./logs/scaling_laws/${NAME}"
        "logs.wandb.name=scaling_${NAME}"
        "logs.wandb.tags=[scaling_laws,asymmetric,matched_params,total_18,enc_9,dec_9]"
    )
}

# =============================================================================
# Auto-discover all config_* functions
# =============================================================================
EXPERIMENT_LIST=($(declare -F | awk '/config_/ {print $3}'))

# =============================================================================
# JOB SUBMISSION LOOP (no changes needed below)
# =============================================================================

for config_func in "${EXPERIMENT_LIST[@]}"; do
    # Reset to defaults before loading config
    NAME=""
    NUM_GPUS="${DEFAULT_NUM_GPUS}"
    HYDRA_OVERRIDES=()
    GPU_TYPE="${DEFAULT_GPU_TYPE}"
    CPUS_PER_GPU="${DEFAULT_CPUS_PER_GPU}"
    MEM_PER_GPU="${DEFAULT_MEM_PER_GPU}"
    TIME="${DEFAULT_TIME}"

    # Load experiment config
    "${config_func}"

    # Validate required fields
    if [[ -z "${NAME}" ]]; then
        echo "Error: NAME not set in ${config_func}"
        exit 1
    fi

    echo "Submitting job: ${NAME}"
    echo "  GPUs: ${NUM_GPUS} (${GPU_TYPE})"
    echo "  Hydra: ${HYDRA_OVERRIDES[*]:-none}"

    # Build sbatch args - add --exclusive BEFORE --gres for >4 GPUs
    SBATCH_ARGS=(
        --job-name="scaling_${NAME}"
    )
    if [[ "${NUM_GPUS}" -gt 4 ]]; then
        SBATCH_ARGS+=(--exclusive)
    fi
    SBATCH_ARGS+=(
        --gres="gpu:${GPU_TYPE}:${NUM_GPUS}"
        --ntasks-per-node="${NUM_GPUS}"
        --cpus-per-gpu="${CPUS_PER_GPU}"
        --mem-per-gpu="${MEM_PER_GPU}"
        --time="${TIME}"
        --parsable
    )

    # Submit job
    JOB_ID=$(sbatch "${SBATCH_ARGS[@]}" "${BASE_SCRIPT}" "${HYDRA_OVERRIDES[@]}" "${SCRIPT_ARGS[@]}")

    echo "  Submitted as job ID: ${JOB_ID}"
    echo ""
done

echo "All scaling law experiments submitted!"
