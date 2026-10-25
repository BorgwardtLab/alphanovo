# MareNostrum 5 Setup Guide

Setup for [MareNostrum 5 (MN5)](https://www.bsc.es/marenostrum/marenostrum-5)
at the Barcelona Supercomputing Center.

## Prerequisites

- SSH access to MN5 (`alogin1.bsc.es`)
- A local HTTP proxy (e.g. [tinyproxy](https://tinyproxy.github.io/)) for
  internet access — MN5 login nodes have no direct internet. Use a reverse SSH
  tunnel on port 8889 (avoid 8888, it conflicts with Claude Code):

```
# ~/.ssh/config
Host mn5
  HostName alogin1.bsc.es
  RemoteForward 8889 localhost:8889
```

On MN5, set the proxy env vars when the tunnel is active:

```bash
# ~/.bashrc
if ss -tln 2>/dev/null | grep -q ':8889\b'; then
  export http_proxy=http://localhost:8889
  export https_proxy=http://localhost:8889
fi
```

## Container and Environment Setup

From the project root on the MN5 login node:

```bash
module load singularity/3.11.5
bash containers/setup_mn5.sh
```

This pulls a Python 3.12 Singularity container, creates a venv at
`/gpfs/projects/ehpc608/$USER/alphanovo_venv`, and installs all dependencies.

## Running Tests

Submit the runtime smoke test directly from the repository root:

```bash
mkdir -p logs/mn5
sbatch --partition=acc --account=ehpc608 --qos=acc_debug --nodes=1 \
  --ntasks=1 --gres=gpu:1 --cpus-per-task=20 --time=00:10:00 \
  --output=logs/mn5/%j_smoke.out \
  --wrap='module load cuda/12.6 cudnn/9.6.0-cuda12 nccl/2.24.3-1 singularity/3.11.5; unset PYTHONHOME PYTHONPATH; uv run --no-sync python containers/test_pytorch_mn5.py'
```

It checks CUDA operations and required imports on the host and inside Singularity.
The general GPU test runner is `tests/run_cluster.py`.

## Training

Set `MN5_CONTAINER` and `MN5_VENV` to the prepared runtime paths. Submit one
training rank per GPU using `srun`:

```bash
sbatch --partition=acc --account=ehpc608 --qos=acc_ehpc --nodes=2 \
  --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=20 --time=3-00:00:00 \
  --output=logs/mn5/%j_train.out \
  --wrap='module load singularity/3.11.5; srun uv run --no-sync python experiments/mn5/train.py --data-root /shared/metaptcm --checkpoint-root /shared/checkpoints -- training.max_epochs=30'
```

For a short run, append `data.limit_loaded_files=20 training.max_epochs=2` to the
training command. The launcher enters Singularity once per rank and forwards
Hydra overrides literally. Model settings live in `experiments/mn5/multinode.yaml`.
Training logs are written under `logs/mn5/` and checkpoints under the configured
checkpoint root and job ID. W&B defaults to offline mode.
