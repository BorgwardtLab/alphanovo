#!/usr/bin/env bash
# =============================================================================
# Hyperparameter Experiments for Hyde Cluster (H100 GPUs)
# =============================================================================
#
# Sequential version of h_params experiments for the MPIB "hyde" cluster.
# Jobs run one at a time using SLURM dependencies.
#
# Usage: ./h_params_hyde.sh [additional_args...]
#        DEBUG=1 ./h_params_hyde.sh                       # Run ALL experiments in debug mode
#        DEBUG=1 EXPERIMENT=baseline ./h_params_hyde.sh   # Run single experiment in debug mode
#        PARTITION=p.hpcl91 ./h_params_hyde.sh            # Use alternative partition
#
# Environment Variables:
#   DEBUG=1           Enable debug mode (tiny model, limited data, short runs)
#   EXPERIMENT=name   Run only the specified experiment (e.g., baseline, bart_training)
#   EXPERIMENT_ID=x   Resume a specific experiment by ID
#   TIME_OVERRIDE=t   Override time limit in debug mode (e.g., 00:05:00 for 5 min)
#   PARTITION=...     Override partition (default: p.hpcl94g, alternative: p.hpcl91)
#
# =============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${PROJECT_DIR}"

source "${PROJECT_DIR}/scripts/training_functions.sh"

# Force Hyde cluster settings (H100)
DEFAULT_GPU_TYPE="h100"
DEFAULT_PARTITION="${PARTITION:-p.hpcl94g}"

# =============================================================================
# DEBUG MODE CONFIGURATION
# =============================================================================
DEBUG="${DEBUG:-0}"

if [[ "${DEBUG}" -eq 1 ]]; then
    echo "========================================"
    echo "DEBUG MODE ENABLED (Hyde Cluster)"
    echo "  - Tiny model architecture"
    echo "  - Limited files (2)"
    echo "  - Short training (100 steps)"
    echo "  - 15 minute time limit (override with TIME_OVERRIDE)"
    echo "  - Single GPU, reduced memory"
    echo "  - No compilation"
    echo ""
    echo "Quick requeue test (force timeout after 5 min):"
    echo "  DEBUG=1 EXPERIMENT=baseline TIME_OVERRIDE=00:05:00 ./h_params_hyde.sh"
    echo "========================================"
fi

# =============================================================================
# SHARED CONFIGURATION
# =============================================================================
RANDOM_SEED=3407

# =============================================================================
# DEBUG OVERRIDES
# =============================================================================
apply_debug_overrides() {
    DEBUG_MODEL_OVERRIDES=(
        "model.dim_model=32"
        "model.dim_feedforward=64"
        "model.n_layers=1"
        "model.n_head=2"
        "model.dropout=0.0"
    )

    DEBUG_TRAINING_OVERRIDES=(
        "training.max_steps=100"
        "training.max_epochs=null"
        "training.warmup_iters=10"
        "training.validate_before_training=false"
        "training.val_check_interval=50"
        "training.checkpoint.every_n_train_steps=25"
    )

    DEBUG_DATA_OVERRIDES=(
        "data.limit_loaded_files=2"
        "loaders.train.batch_size=16"
        "training.accumulate_grad_batches=1"
        "compute.compile=false"
        # Disable RichProgressBar to avoid Lightning resume bug
        # (assertion error when progress_bar_id is None on resume)
        "logs.rich_progress_bar=false"
    )

    local filtered_overrides=()
    for override in "${HYDRA_OVERRIDES[@]}"; do
        case "${override}" in
            model.dim_model=*|model.dim_feedforward=*|model.n_layers=*|model.n_head=*|model.dropout=*)
                ;;
            training.max_steps=*|training.max_epochs=*|training.warmup_iters=*|training.validate_before_training=*|training.val_check_interval=*|training.checkpoint.every_n_train_steps=*)
                ;;
            loaders.train.batch_size=*|training.accumulate_grad_batches=*|data.limit_loaded_files=*)
                ;;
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

    NUM_GPUS=1
    NUM_NODES=1
    TIME="${TIME_OVERRIDE:-00:15:00}"
    NAME="${NAME}_debug"
}

# =============================================================================
# EXPERIMENT CONFIGURATIONS
# =============================================================================

config_baseline() {
    NAME="hparams_baseline"
    NUM_GPUS=4
    NUM_NODES=1
    TIME="23:50:00"

    local MAX_STEPS=500000
    local WARMUP_STEPS=1000

    # Effective batch size: 256 * 2 * 4 GPUs = 2048 (same as 8 GPU with accum=1)
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "loaders.train.batch_size=256"
        "training.accumulate_grad_batches=2"
        "training.validate_before_training=false"
        "training.max_steps=${MAX_STEPS}"
        "training.max_epochs=-1"
        "training.seed.random_seed=${RANDOM_SEED}"
        "model.dim_model=768"
        "model.dim_feedforward=1024"
        "model.n_layers=9"
        "model.n_head=8"
        "model.dropout=0.0"
        "model.norm_first=false"
        "model.activation=relu"
        "training.learning_rate=5e-4"
        "training.weight_decay=1e-5"
        "training.betas=[0.9,0.999]"
        "training.eps=1e-8"
        "training.schedule_type=cosine"
        "training.warmup_iters=${WARMUP_STEPS}"
        "training.train_label_smoothing=0.01"
        "training.gradient_clip_val=1.0"
        "training.init_std=null"
    )
}

config_bart_training() {
    NAME="hparams_bart_training"
    NUM_GPUS=4
    NUM_NODES=1
    TIME="23:50:00"

    local MAX_STEPS=500000
    local WARMUP_STEPS=2500

    # Effective batch size: 256 * 8 * 4 GPUs = 8192 (same as 8 GPU with accum=4)
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "loaders.train.batch_size=256"
        "training.accumulate_grad_batches=8"
        "training.validate_before_training=false"
        "training.max_steps=${MAX_STEPS}"
        "training.max_epochs=-1"
        "training.seed.random_seed=${RANDOM_SEED}"
        "model.dim_model=768"
        "model.dim_feedforward=3072"
        "model.n_layers=6"
        "model.n_head=12"
        "model.dropout=0.1"
        "model.norm_first=false"
        "model.activation=gelu"
        "model.final_layer_norm=true"
        "model.scale_embeddings=true"
        "model.tie_embeddings=true"
        "training.learning_rate=3e-4"
        "training.weight_decay=0.01"
        "training.betas=[0.9,0.98]"
        "training.eps=1e-6"
        "training.schedule_type=polynomial"
        "training.polynomial_power=1.0"
        "training.warmup_iters=${WARMUP_STEPS}"
        "training.train_label_smoothing=0.1"
        "training.gradient_clip_val=0.1"
        "training.init_std=0.02"
    )
}

config_t5_architecture() {
    NAME="hparams_t5_architecture"
    NUM_GPUS=4
    NUM_NODES=1
    TIME="23:50:00"

    local MAX_STEPS=500000
    local WARMUP_STEPS=2500

    # Effective batch size: 256 * 8 * 4 GPUs = 8192 (same as 8 GPU with accum=4)
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "loaders.train.batch_size=256"
        "training.accumulate_grad_batches=8"
        "training.validate_before_training=false"
        "training.max_steps=${MAX_STEPS}"
        "training.max_epochs=-1"
        "training.seed.random_seed=${RANDOM_SEED}"
        "model.dim_model=512"
        "model.dim_feedforward=2048"
        "model.n_layers=6"
        "model.n_head=8"
        "model.dropout=0.1"
        "model.norm_first=true"
        "model.activation=relu"
        "model.final_layer_norm=true"
        "model.scale_embeddings=false"
        "model.tie_embeddings=true"
        "training.learning_rate=3e-4"
        "training.weight_decay=0.01"
        "training.betas=[0.9,0.98]"
        "training.eps=1e-6"
        "training.schedule_type=polynomial"
        "training.polynomial_power=1.0"
        "training.warmup_iters=${WARMUP_STEPS}"
        "training.train_label_smoothing=0.1"
        "training.gradient_clip_val=0.1"
        "training.init_std=0.02"
    )
}

config_t5_adafactor() {
    NAME="hparams_t5_adafactor"
    NUM_GPUS=4
    NUM_NODES=1
    TIME="23:50:00"

    local MAX_STEPS=500000
    local WARMUP_STEPS=10000

    # Effective batch size: 256 * 8 * 4 GPUs = 8192 (same as 8 GPU with accum=4)
    HYDRA_OVERRIDES=(
        "data=mpib_metaptcm_v07"
        "loaders.train.batch_size=256"
        "training.accumulate_grad_batches=8"
        "training.validate_before_training=false"
        "training.max_steps=${MAX_STEPS}"
        "training.max_epochs=-1"
        "training.seed.random_seed=${RANDOM_SEED}"
        "model.dim_model=512"
        "model.dim_feedforward=2048"
        "model.n_layers=6"
        "model.n_head=8"
        "model.dropout=0.1"
        "model.norm_first=true"
        "model.activation=relu"
        "model.final_layer_norm=true"
        "model.scale_embeddings=false"
        "model.tie_embeddings=true"
        "training.optimizer_type=adafactor"
        "training.schedule_type=inverse_sqrt"
        "training.warmup_iters=${WARMUP_STEPS}"
        "training.train_label_smoothing=0.0"
        "training.gradient_clip_val=1.0"
        "training.init_std=null"
    )
}

# =============================================================================
# SEQUENTIAL SUBMISSION (overrides default parallel submission)
# =============================================================================
# Submit experiments one at a time using SLURM dependencies
submit_experiments_sequential() {
    local script_args=("$@")
    local previous_job_id=""

    # Auto-discover config functions
    local all_experiments
    all_experiments=($(declare -F | awk '/config_/ {print $3}'))

    # Handle single experiment selection
    local experiment_list=()
    local experiment_filter="${EXPERIMENT:-}"

    if [[ -n "${experiment_filter}" ]]; then
        local matched=""
        for exp in "${all_experiments[@]}"; do
            if [[ "${exp}" == "config_${experiment_filter}" || "${exp}" == "${experiment_filter}" ]]; then
                matched="${exp}"
                break
            fi
        done
        if [[ -z "${matched}" ]]; then
            echo "Error: Unknown experiment '${experiment_filter}'"
            echo "Available experiments:"
            for exp in "${all_experiments[@]}"; do
                echo "  - ${exp#config_}"
            done
            exit 1
        fi
        experiment_list=("${matched}")
        echo "Running single experiment: ${matched}"
    else
        experiment_list=("${all_experiments[@]}")
        echo "Running experiments SEQUENTIALLY (one job at a time)"
    fi

    local calling_script="${BASH_SOURCE[0]:-$0}"

    for config_func in "${experiment_list[@]}"; do
        # Reset defaults
        NAME=""
        NUM_GPUS=4
        NUM_NODES=1
        TIME="23:50:00"
        HYDRA_OVERRIDES=()
        GPU_TYPE="${DEFAULT_GPU_TYPE}"
        PARTITION="${DEFAULT_PARTITION}"

        # Load config
        "${config_func}"

        if [[ -z "${NAME}" ]]; then
            echo "Error: NAME not set in ${config_func}"
            exit 1
        fi

        # Apply debug overrides if DEBUG=1
        if [[ "${DEBUG:-0}" -eq 1 ]] && declare -F apply_debug_overrides > /dev/null; then
            apply_debug_overrides
        fi

        # Setup experiment state
        setup_experiment "${NAME}"

        echo "----------------------------------------------------------------"
        echo "Submitting: ${NAME}"
        echo "  Partition: ${PARTITION}"
        echo "  GPUs: ${NUM_GPUS} x ${GPU_TYPE}"
        echo "  Nodes: ${NUM_NODES}"
        echo "  Experiment ID: ${EXPERIMENT_ID}"
        if [[ -n "${previous_job_id}" ]]; then
            echo "  Depends on: ${previous_job_id}"
        fi
        echo "----------------------------------------------------------------"

        # Set resource limits
        local mem_per_gpu="${MEM_PER_GPU:-243G}"
        local cpus_per_gpu="${CPUS_PER_GPU:-12}"

        if [[ "${DEBUG:-0}" -eq 1 ]]; then
            mem_per_gpu="${MEM_PER_GPU:-32G}"
            cpus_per_gpu="${CPUS_PER_GPU:-4}"
        fi

        # Build sbatch command
        SBATCH_ARGS=(
            --job-name="anovo_${NAME}"
            --nodes="${NUM_NODES}"
            --ntasks-per-node="${NUM_GPUS}"
            --cpus-per-gpu="${cpus_per_gpu}"
            --mem-per-gpu="${mem_per_gpu}"
            --time="${TIME}"
            --output="logs/slurm_logs/%j_%x.out"
            --error="logs/slurm_logs/%j_%x.err"
            --gres="gpu:${GPU_TYPE}:${NUM_GPUS}"
            --partition="${PARTITION}"
            $(get_requeue_sbatch_args)
        )

        # Add dependency if there's a previous job
        if [[ -n "${previous_job_id}" ]]; then
            SBATCH_ARGS+=(--dependency="afterany:${previous_job_id}")
        fi

        [[ "${NUM_GPUS}" -gt 4 && "${DEBUG:-0}" -ne 1 ]] && SBATCH_ARGS+=(--exclusive)

        # Build Hydra args
        HYDRA_ARGS=(
            "${HYDRA_OVERRIDES[@]}"
            "compute.devices=${NUM_GPUS}"
            "compute.num_nodes=${NUM_NODES}"
            $(get_experiment_hydra_args "${NAME}")
        )

        # Submit and capture job ID
        local submit_output
        submit_output=$(sbatch "${SBATCH_ARGS[@]}" scripts/train_slurm.sh "${HYDRA_ARGS[@]}" "${script_args[@]}")
        previous_job_id=$(echo "${submit_output}" | grep -oP '\d+$')

        echo "${submit_output}"
        print_resume_instructions "${calling_script}"
        echo ""
    done

    echo "All experiments submitted (running sequentially)."
}

# =============================================================================
# MAIN
# =============================================================================
submit_experiments_sequential "$@"
