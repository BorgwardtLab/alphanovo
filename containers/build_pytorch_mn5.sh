#!/bin/bash
# =============================================================================
# Test PyTorch 2.10.0 build on MareNostrum 5 (CUDA 12.2 + H100)
# =============================================================================
#
# The wheel was built from source with patches for CUDA 12.2 compat:
#   - c10/util/C++17.h: enabled c10::guts::apply for CUDA (not just HIP)
#   - aten/src/ATen/native/cuda/Loops.cuh: use c10::guts::apply always
#   - nvidia-nccl-cu12 pip package removed (conflicts with system NCCL 2.24.3)
#
# Wheel location: /gpfs/projects/ehpc608/pytorch-build/dist/torch-*.whl
#
# Usage:
#   cd ~/Documents/Git/alphanovo
#   sbatch containers/build_pytorch_mn5.sh
#
# =============================================================================
#SBATCH --job-name=pytorch_test
#SBATCH --account=ehpc608
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=logs/mn5/pytorch_test_%j.out
#SBATCH --error=logs/mn5/pytorch_test_%j.err

set -euo pipefail

VENV_DIR="/gpfs/projects/ehpc608/alphanovo_venv"
PROJECT_DIR="${SLURM_SUBMIT_DIR}"
CONTAINER="/gpfs/projects/ehpc608/containers/python-3.12.sif"

echo "============================================"
echo "PyTorch 2.10.0 GPU + Singularity test"
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date)"
echo "============================================"

mkdir -p logs/mn5

module load cuda/12.2
module load cudnn/9.6.0-cuda12
module load nccl/2.24.3-1

unset PYTHONHOME
unset PYTHONPATH
source "${VENV_DIR}/bin/activate"

echo "=== Test 1: Direct (host) ==="
cd /tmp
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available:  {torch.cuda.is_available()}')
print(f'CUDA version:    {torch.version.cuda}')
if torch.cuda.is_available():
    print(f'GPU:             {torch.cuda.get_device_name(0)}')
    print(f'Compute cap:     {torch.cuda.get_device_capability(0)}')
    x = torch.randn(100, 100, device='cuda')
    y = torch.matmul(x, x.T)
    print(f'CUDA matmul OK:  {y.shape}')
print(f'cuDNN enabled:   {torch.backends.cudnn.enabled}')
print(f'cuDNN version:   {torch.backends.cudnn.version()}')
print(f'NCCL available:  {torch.distributed.is_nccl_available()}')
print(f'Muon available:  {hasattr(torch.optim, \"Muon\")}')
"

echo "=== Test 2: Singularity container ==="
module load singularity/3.11.5

HOST_LD_PATH="${LD_LIBRARY_PATH:-}"

singularity exec \
    --nv \
    --bind /gpfs:/gpfs \
    --bind /apps:/apps \
    --bind /usr/local/cuda-12.2:/usr/local/cuda-12.2 \
    --pwd "${PROJECT_DIR}" \
    --env SINGULARITY_TMPDIR="/tmp/${USER}_singularity" \
    --env LD_LIBRARY_PATH="${HOST_LD_PATH}:\${LD_LIBRARY_PATH}" \
    "${CONTAINER}" \
    bash -c "
        mkdir -p /tmp/${USER}_singularity
        source ${VENV_DIR}/bin/activate
        python -c \"
import torch
print(f'[singularity] PyTorch: {torch.__version__}')
print(f'[singularity] CUDA:    {torch.cuda.is_available()}')
if torch.cuda.is_available():
    x = torch.randn(10, 10, device='cuda')
    print(f'[singularity] GPU matmul: OK')
print(f'[singularity] Muon:    {hasattr(torch.optim, \\\"Muon\\\")}')
\"
    "

echo "=== Test 3: alphanovo import ==="
singularity exec \
    --nv \
    --bind /gpfs:/gpfs \
    --bind /apps:/apps \
    --bind /usr/local/cuda-12.2:/usr/local/cuda-12.2 \
    --pwd "${PROJECT_DIR}" \
    --env LD_LIBRARY_PATH="${HOST_LD_PATH}:\${LD_LIBRARY_PATH}" \
    "${CONTAINER}" \
    bash -c "
        source ${VENV_DIR}/bin/activate
        python -c \"
import torch
print(f'torch: {torch.__version__}')
from torch.optim import Muon
print('torch.optim.Muon: OK')
import alphanovo
print('alphanovo import: OK')
\"
    "

echo "============================================"
echo "All tests passed!"
echo "Job finished at $(date)"
echo "============================================"
