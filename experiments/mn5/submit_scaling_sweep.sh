#!/bin/bash
# =============================================================================
# AlphaNovo scaling sweep driver on MareNostrum 5
# =============================================================================
#
# Submits a strong-scaling and a weak-scaling sweep over 1, 2, 4, 8, 16, 32
# H100 GPUs using experiments/mn5/scaling_benchmark.sh.
#
# - Weak scaling:   per-GPU batch = 128, accum = 1.
#                   Global batch grows with GPU count: 128 * N.
# - Strong scaling: fixed global batch = 1024 across all runs.
#                   per-GPU batch and accum are derived per run so the
#                   per-GPU micro-batch never exceeds 128.
#
# Usage:
#   bash experiments/mn5/submit_scaling_sweep.sh [weak|strong|both]
#
# The argument defaults to "both". Submits 6 jobs per mode.
#
# All jobs use acc_ehpc QoS (up to 3 days). Small jobs finish fast; large
# jobs (16/32 GPU strong) are the expensive ones.
# =============================================================================

set -euo pipefail

MODE="${1:-both}"
SCRIPT="experiments/mn5/scaling_benchmark.sh"

if [[ ! -f "${SCRIPT}" ]]; then
    echo "ERROR: ${SCRIPT} not found (run from project root)"
    exit 1
fi

mkdir -p logs/mn5/scaling/slurm
mkdir -p logs/mn5/scaling/jobids

JOBLIST="logs/mn5/scaling/jobids/$(date +%Y%m%d_%H%M%S)_sweep.tsv"
echo -e "mode\tn_gpus\tper_gpu_bs\taccum\tglobal_bs\tnodes\tntasks_per_node\tjob_id\tjob_name" > "${JOBLIST}"

submit_one() {
    local MODE_NAME="$1"
    local N_GPUS="$2"
    local PER_GPU_BS="$3"
    local ACCUM="$4"

    local NODES
    local NTASKS_PER_NODE
    local GRES
    if (( N_GPUS <= 4 )); then
        NODES=1
        NTASKS_PER_NODE=${N_GPUS}
        GRES="gpu:${N_GPUS}"
    else
        NODES=$(( N_GPUS / 4 ))
        NTASKS_PER_NODE=4
        GRES="gpu:4"
    fi

    local GLOBAL_BS=$(( PER_GPU_BS * N_GPUS * ACCUM ))
    local TIME
    case "${N_GPUS}" in
        1)  TIME="02:00:00" ;;
        2)  TIME="01:30:00" ;;
        4)  TIME="01:00:00" ;;
        8)  TIME="00:45:00" ;;
        16) TIME="00:30:00" ;;
        32) TIME="00:30:00" ;;
    esac

    local NAME="scale_${MODE_NAME}_${N_GPUS}gpu"

    echo ">>> submitting ${NAME}: nodes=${NODES} ntasks_per_node=${NTASKS_PER_NODE} gres=${GRES}"
    echo "    per_gpu_bs=${PER_GPU_BS} accum=${ACCUM} global_bs=${GLOBAL_BS} walltime=${TIME}"

    local JOB_ID
    JOB_ID=$(sbatch --parsable \
        --job-name="${NAME}" \
        --nodes="${NODES}" \
        --ntasks-per-node="${NTASKS_PER_NODE}" \
        --cpus-per-task=20 \
        --gres="${GRES}" \
        --time="${TIME}" \
        "${SCRIPT}" \
        "loaders.train_batch_size=${PER_GPU_BS}" \
        "training.accumulate_grad_batches=${ACCUM}")

    echo "    job_id=${JOB_ID}"
    echo -e "${MODE_NAME}\t${N_GPUS}\t${PER_GPU_BS}\t${ACCUM}\t${GLOBAL_BS}\t${NODES}\t${NTASKS_PER_NODE}\t${JOB_ID}\t${NAME}" >> "${JOBLIST}"
}

submit_weak() {
    for N in 1 2 4 8 16 32; do
        submit_one weak "${N}" 128 1
    done
}

submit_strong() {
    # Global batch = 1024 across all runs.
    # per_gpu_bs * n_gpus * accum = 1024, with per_gpu_bs capped at 128.
    submit_one strong 1  128 8
    submit_one strong 2  128 4
    submit_one strong 4  128 2
    submit_one strong 8  128 1
    submit_one strong 16 64  1
    submit_one strong 32 32  1
}

case "${MODE}" in
    weak)   submit_weak ;;
    strong) submit_strong ;;
    both)   submit_weak; submit_strong ;;
    *)      echo "unknown mode: ${MODE} (expected weak|strong|both)"; exit 1 ;;
esac

echo ""
echo "Joblist written to: ${JOBLIST}"
cat "${JOBLIST}"
