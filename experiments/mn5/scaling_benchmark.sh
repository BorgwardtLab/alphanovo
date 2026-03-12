#!/bin/bash
# =============================================================================
# AlphaNovo GPU Scaling Benchmark on MareNostrum 5
# =============================================================================
#
# Measures stabilized training throughput (samples/second) for different
# GPU counts. Each node has 4x H100 64GB GPUs.
#
# Usage:
#   sbatch --nodes=8 experiments/mn5/scaling_benchmark.sh  # 32 GPUs
#   sbatch --nodes=4 experiments/mn5/scaling_benchmark.sh  # 16 GPUs
#   sbatch --nodes=2 experiments/mn5/scaling_benchmark.sh  # 8 GPUs
#   sbatch --nodes=1 experiments/mn5/scaling_benchmark.sh  # 4 GPUs
#
# =============================================================================
#SBATCH --job-name=scaling
#SBATCH --account=ehpc608
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:4
#SBATCH --time=00:30:00
#SBATCH --output=logs/mn5/scaling/slurm/%j.out
#SBATCH --error=logs/mn5/scaling/slurm/%j.err

set -euo pipefail

# === Configuration ===
PROJECT_DIR="${SLURM_SUBMIT_DIR}"
CONTAINER="/gpfs/projects/ehpc608/containers/python-3.12.sif"
VENV_DIR="/gpfs/projects/ehpc608/${USER}/alphanovo_venv"
NUM_NODES="${SLURM_JOB_NUM_NODES}"
TOTAL_GPUS=$((NUM_NODES * 4))
LOG_DIR="/gpfs/projects/ehpc608/bioc845385/logs/mn5/scaling/${TOTAL_GPUS}gpu_${SLURM_JOB_ID}"

# === Pre-flight ===
echo "============================================"
echo "SCALING BENCHMARK"
echo "Job ${SLURM_JOB_ID} started on $(hostname) at $(date)"
echo "Nodes: ${NUM_NODES} (${SLURM_JOB_NODELIST})"
echo "Total GPUs: ${TOTAL_GPUS}"
echo "Batch size per GPU: 128"
echo "Forward passes: 200"
echo "Log dir: ${LOG_DIR}"
echo "============================================"

if [[ ! -f "${CONTAINER}" ]]; then
    echo "ERROR: Container not found at ${CONTAINER}"
    exit 1
fi

mkdir -p "${LOG_DIR}"
mkdir -p "${PROJECT_DIR}/logs/mn5/scaling/slurm"

# === Load modules ===
module load singularity/3.11.5

# === NCCL configuration for InfiniBand ===
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0

# === Run benchmark ===
srun singularity exec \
    --nv \
    --bind /gpfs:/gpfs \
    --bind /etc/libibverbs.d:/etc/libibverbs.d:ro \
    --bind /gpfs/projects/ehpc608/${USER}/ib_libs:/opt/ib:ro \
    --pwd "${PROJECT_DIR}" \
    --env SINGULARITY_TMPDIR="/tmp/${USER}_singularity" \
    --env TMPDIR="/tmp/${USER}_singularity" \
    --env WANDB_MODE="disabled" \
    --env NCCL_DEBUG="${NCCL_DEBUG}" \
    --env NCCL_IB_DISABLE="${NCCL_IB_DISABLE}" \
    --env LD_LIBRARY_PATH="\${LD_LIBRARY_PATH:-}:/opt/ib:/opt/ib/libibverbs" \
    "${CONTAINER}" \
    bash -c "
        mkdir -p /tmp/${USER}_singularity
        source ${VENV_DIR}/bin/activate
        python scripts/train.py \
            +mn5=scaling_benchmark \
            compute.num_nodes=${NUM_NODES} \
            logs.path=${LOG_DIR} \
            \$*
    "

echo "============================================"
echo "Job ${SLURM_JOB_ID} finished at $(date)"
echo "Total GPUs: ${TOTAL_GPUS}"
echo "============================================"
echo ""
echo "To extract throughput, look for the Epoch 0 progress bar line above."
echo "  throughput = it/s * 128 * ${TOTAL_GPUS}"
