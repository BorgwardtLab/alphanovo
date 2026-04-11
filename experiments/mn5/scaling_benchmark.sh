#!/bin/bash
# =============================================================================
# AlphaNovo GPU Scaling Benchmark on MareNostrum 5
# =============================================================================
#
# Generic job script for the scaling sweep. Resource flags (nodes, tasks,
# cpus, gres) are provided per-job by the submit_scaling_sweep.sh driver.
# Additional arguments are forwarded as Hydra overrides to train.py.
#
# Example:
#   sbatch --nodes=1 --ntasks-per-node=1 --cpus-per-task=20 --gres=gpu:1 \
#       --time=00:30:00 \
#       experiments/mn5/scaling_benchmark.sh \
#       loaders.train_batch_size=128 training.accumulate_grad_batches=1
#
# =============================================================================
#SBATCH --job-name=scaling
#SBATCH --account=ehpc608
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --output=logs/mn5/scaling/slurm/%x_%j.out
#SBATCH --error=logs/mn5/scaling/slurm/%x_%j.err

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
CONTAINER="/gpfs/projects/ehpc608/containers/python-3.12.sif"
VENV_DIR="/gpfs/projects/ehpc608/${USER}/alphanovo_venv"
NUM_NODES="${SLURM_JOB_NUM_NODES}"
TOTAL_GPUS="${SLURM_NTASKS}"
LOG_DIR="/gpfs/projects/ehpc608/${USER}/logs/mn5/scaling/${TOTAL_GPUS}gpu_${SLURM_JOB_ID}"

echo "============================================"
echo "SCALING BENCHMARK"
echo "Job ${SLURM_JOB_ID} (${SLURM_JOB_NAME}) on $(hostname) at $(date)"
echo "Nodes: ${NUM_NODES} (${SLURM_JOB_NODELIST})"
echo "Total GPUs: ${TOTAL_GPUS}"
echo "Hydra overrides: $*"
echo "Log dir: ${LOG_DIR}"
echo "============================================"

if [[ ! -f "${CONTAINER}" ]]; then
    echo "ERROR: Container not found at ${CONTAINER}"
    exit 1
fi

mkdir -p "${LOG_DIR}"
mkdir -p "${PROJECT_DIR}/logs/mn5/scaling/slurm"

module load singularity/3.11.5

export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0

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
    --env PYTHONPATH="${PROJECT_DIR}" \
    --env LD_LIBRARY_PATH="\${LD_LIBRARY_PATH:-}:/opt/ib:/opt/ib/libibverbs" \
    "${CONTAINER}" \
    bash -c "
        mkdir -p /tmp/${USER}_singularity
        source ${VENV_DIR}/bin/activate
        export PYTHONPATH=${PROJECT_DIR}
        echo 'sys.path[0:3]:'
        python -c 'import sys, alphanovo; print(sys.path[:4]); print(alphanovo.__file__)'
        python scripts/train.py \
            +mn5=scaling_benchmark \
            compute.num_nodes=${NUM_NODES} \
            compute.devices=$((TOTAL_GPUS / NUM_NODES)) \
            logs.path=${LOG_DIR} \
            $*
    "

echo "============================================"
echo "Job ${SLURM_JOB_ID} finished at $(date)"
echo "Total GPUs: ${TOTAL_GPUS}"
echo "============================================"
echo ""
echo "Extract throughput with:"
echo "  grep BENCHMARK_RESULT logs/mn5/scaling/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
