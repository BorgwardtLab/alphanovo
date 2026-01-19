#!/usr/bin/env bash
# Context experiment inference script
# Runs inference for all trained context conditioning models on all species
#
# Usage: ./context_inference.sh
#
# Features:
#   - Automatically finds checkpoints from training experiments
#   - Runs inference on all validation species
#   - Outputs one performance file per (checkpoint, species) pair
#   - Model configs mirror exactly the training configs in context.sh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${PROJECT_DIR}"

# =============================================================================
# CONFIGURATION
# =============================================================================

# Validation data directory
VALIDATION_DIR="/dais/fs/scratch/phih/alphanovo/metaptcm/v0.7/filtered_validation"

# Context file for context-conditioned models
CONTEXT_PATH="/dais/fs/scratch/phih/alphanovo/metaptcm/v0.7/context/contexts_PTCM598.json"

# Output directory for inference results
OUTPUT_BASE_DIR="${PROJECT_DIR}/logs/experiments/context_inference_results"

# Experiment directories (from training runs on Jan 16-18, 2026)
EXPERIMENT_BASE="${PROJECT_DIR}/logs/experiments"

# All validation species
SPECIES=(
    "Chromera_Velia"
    "Monodelphis_domestica"
    "N_crassa"
    "Oryzias_latipes"
    "Phaeodactylum_tricornutum"
)

# =============================================================================
# EXPERIMENT CONFIGURATIONS (mirroring context.sh training configs)
# =============================================================================
# Each config function sets:
#   - CHECKPOINT: path to checkpoint file
#   - MODEL_OVERRIDES: array of model hydra overrides (identical to training)
#   - USE_CONTEXT: whether to pass context_path for inference

### Context conditioning with RT concat encoding

config_16gpu_context_decoder_rt_concat() {
    NAME="16gpu_context_decoder_rt_concat"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131236_16gpu_context_decoder_rt_concat/checkpoints/last.ckpt"
    USE_CONTEXT=true
    MODEL_OVERRIDES=(
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=decoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=concat"
    )
}

config_16gpu_context_encoder_rt_concat() {
    NAME="16gpu_context_encoder_rt_concat"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131236_16gpu_context_encoder_rt_concat/checkpoints/last.ckpt"
    USE_CONTEXT=true
    MODEL_OVERRIDES=(
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=concat"
    )
}

config_16gpu_context_encoder_decoder_rt_concat() {
    NAME="16gpu_context_encoder_decoder_rt_concat"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131236_16gpu_context_encoder_decoder_rt_concat/checkpoints/last.ckpt"
    USE_CONTEXT=true
    MODEL_OVERRIDES=(
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder_decoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=concat"
    )
}

### Context conditioning with RT sum encoding

config_16gpu_context_decoder_rt_sum() {
    NAME="16gpu_context_decoder_rt_sum"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131236_16gpu_context_decoder_rt_sum/checkpoints/last.ckpt"
    USE_CONTEXT=true
    MODEL_OVERRIDES=(
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=decoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=sum"
    )
}

config_16gpu_context_encoder_rt_sum() {
    NAME="16gpu_context_encoder_rt_sum"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131237_16gpu_context_encoder_rt_sum/checkpoints/last.ckpt"
    USE_CONTEXT=true
    MODEL_OVERRIDES=(
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=sum"
    )
}

config_16gpu_context_encoder_decoder_rt_sum() {
    NAME="16gpu_context_encoder_decoder_rt_sum"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131236_16gpu_context_encoder_decoder_rt_sum/checkpoints/last.ckpt"
    USE_CONTEXT=true
    MODEL_OVERRIDES=(
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder_decoder"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=sum"
    )
}

### Context conditioning with no RT

config_16gpu_context_decoder_no_rt() {
    NAME="16gpu_context_decoder_no_rt"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131236_16gpu_context_decoder_no_rt/checkpoints/last.ckpt"
    USE_CONTEXT=true
    MODEL_OVERRIDES=(
        "model.dim_model=768"
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=decoder"
        "model.precursor_encoding.include_rt=false"
    )
}

config_16gpu_context_encoder_no_rt() {
    NAME="16gpu_context_encoder_no_rt"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131236_16gpu_context_encoder_no_rt/checkpoints/last.ckpt"
    USE_CONTEXT=true
    MODEL_OVERRIDES=(
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder"
        "model.precursor_encoding.include_rt=false"
    )
}

config_16gpu_context_encoder_decoder_no_rt() {
    NAME="16gpu_context_encoder_decoder_no_rt"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131236_16gpu_context_encoder_decoder_no_rt/checkpoints/last.ckpt"
    USE_CONTEXT=true
    MODEL_OVERRIDES=(
        "model.context_conditioning.enabled=true"
        "model.context_conditioning.location=encoder_decoder"
        "model.precursor_encoding.include_rt=false"
    )
}

### No context conditioning

config_16gpu_no_context_no_rt() {
    NAME="16gpu_no_context_no_rt"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131237_16gpu_no_context_no_rt/checkpoints/last.ckpt"
    USE_CONTEXT=false
    MODEL_OVERRIDES=(
        "model.context_conditioning.enabled=false"
        "model.precursor_encoding.include_rt=false"
    )
}

config_16gpu_no_context_rt_sum() {
    NAME="16gpu_no_context_rt_sum"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131237_16gpu_no_context_rt_sum/checkpoints/last.ckpt"
    USE_CONTEXT=false
    MODEL_OVERRIDES=(
        "model.context_conditioning.enabled=false"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=sum"
    )
}

config_16gpu_no_context_rt_concat() {
    NAME="16gpu_no_context_rt_concat"
    CHECKPOINT="${EXPERIMENT_BASE}/20260116_131237_16gpu_no_context_rt_concat/checkpoints/last.ckpt"
    USE_CONTEXT=false
    MODEL_OVERRIDES=(s
        "model.context_conditioning.enabled=false"
        "model.precursor_encoding.include_rt=true"
        "model.precursor_encoding.mode=concat"
    )
}

# =============================================================================
# SLURM CONFIGURATION
# =============================================================================

# Detect cluster for GPU type
HOSTNAME=$(hostname)
case "$HOSTNAME" in
    hpcl*)        GPU_TYPE="h100"; PARTITION="p.hpcl94g" ;;
    *dais*|dnode*) GPU_TYPE="h200"; PARTITION="" ;;
    *raven*|r*)   GPU_TYPE="a100"; PARTITION="" ;;
    *)            GPU_TYPE=""; PARTITION="" ;;
esac

# =============================================================================
# MAIN LOOP
# =============================================================================

# Auto-discover config functions (same pattern as context.sh)
EXPERIMENT_LIST=($(declare -F | awk '/config_/ {print $3}'))

# Create output directory
mkdir -p "${OUTPUT_BASE_DIR}"
mkdir -p "${PROJECT_DIR}/logs/slurm_logs"

echo "================================================================"
echo "Context Conditioning Inference"
echo "================================================================"
echo "Validation directory: ${VALIDATION_DIR}"
echo "Output directory: ${OUTPUT_BASE_DIR}"
echo "Number of experiments: ${#EXPERIMENT_LIST[@]}"
echo "Number of species: ${#SPECIES[@]}"
echo "================================================================"

# Validate checkpoints exist
echo ""
echo "Validating checkpoints..."
VALID_CONFIGS=()
for config_func in "${EXPERIMENT_LIST[@]}"; do
    # Reset and load config
    NAME=""
    CHECKPOINT=""
    USE_CONTEXT=false
    MODEL_OVERRIDES=()
    "${config_func}"

    if [[ -f "${CHECKPOINT}" ]]; then
        echo "  [OK] ${NAME}"
        VALID_CONFIGS+=("${config_func}")
    else
        echo "  [MISSING] ${NAME}: ${CHECKPOINT}"
    fi
done

echo ""
echo "Found ${#VALID_CONFIGS[@]} valid checkpoints"

if [[ ${#VALID_CONFIGS[@]} -eq 0 ]]; then
    echo "ERROR: No valid checkpoints found"
    exit 1
fi

# Submit inference jobs
JOB_COUNT=0
for config_func in "${VALID_CONFIGS[@]}"; do
    # Reset and load config
    NAME=""
    CHECKPOINT=""
    USE_CONTEXT=false
    MODEL_OVERRIDES=()
    "${config_func}"

    for species in "${SPECIES[@]}"; do
        species_file="${VALIDATION_DIR}/${species}.hdf"

        if [[ ! -f "${species_file}" ]]; then
            echo "  [SKIP] Species file not found: ${species_file}"
            continue
        fi

        # Output directory for this (checkpoint, species) pair
        output_dir="${OUTPUT_BASE_DIR}/${NAME}"
        mkdir -p "${output_dir}"

        JOB_NAME="infer_${NAME}_${species}"

        echo "----------------------------------------------------------------"
        echo "Submitting: ${JOB_NAME}"
        echo "  Checkpoint: ${CHECKPOINT}"
        echo "  Species: ${species}"
        echo "  Output: ${output_dir}"
        echo "  Model overrides: ${MODEL_OVERRIDES[*]}"

        # Build sbatch command
        SBATCH_ARGS=(
            --job-name="${JOB_NAME}"
            --nodes=1
            --ntasks=1
            --cpus-per-task=12
            --mem=64G
            --time="02:00:00"
            --output="logs/slurm_logs/%j_%x.out"
            --error="logs/slurm_logs/%j_%x.err"
        )
        [[ -n "${GPU_TYPE}" ]] && SBATCH_ARGS+=(--gres="gpu:${GPU_TYPE}:1")
        [[ -n "${PARTITION}" ]] && SBATCH_ARGS+=(--partition="${PARTITION}")

        # Hydra args for inference
        HYDRA_ARGS=(
            "inference.model.checkpoint=${CHECKPOINT}"
            "inference.peak_path=${species_file}"
            "inference.output_path=${output_dir}"
            "inference.compute_metrics=true"
            "inference.save_speclib=false"
            "logs.wandb.enable=false"
            "logs.comet.enable=false"
            "${MODEL_OVERRIDES[@]}"
        )

        # Add context path if this experiment uses context
        # Note: Must set both data.context_path (used by dataset) and inference.context_path
        if [[ "${USE_CONTEXT}" == "true" ]]; then
            HYDRA_ARGS+=("data.context_path=${CONTEXT_PATH}")
            HYDRA_ARGS+=("inference.context_path=${CONTEXT_PATH}")
            echo "  Context path: ${CONTEXT_PATH}"
        else
            # Explicitly disable context in data config for non-context models
            HYDRA_ARGS+=("data.context_path=null")
        fi

        sbatch "${SBATCH_ARGS[@]}" --wrap="cd ${PROJECT_DIR} && uv run scripts/inference.py ${HYDRA_ARGS[*]}"

        JOB_COUNT=$((JOB_COUNT + 1))
    done
done

echo ""
echo "================================================================"
echo "Submitted ${JOB_COUNT} inference jobs"
echo "Results will be saved to: ${OUTPUT_BASE_DIR}"
echo "================================================================"
