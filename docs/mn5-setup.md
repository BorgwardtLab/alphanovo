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

Run the MN5 runtime smoke test through Submitit:

```bash
uv run python -m alphanovo.cli.submit mn5/pytorch_smoke
```

It checks CUDA operations and required imports on the host and inside Singularity.
The general GPU test runner is `tests/run_cluster.py`; it uses its current interpreter.
Running that suite inside an MN5 container remains untested.

## Training

```bash
# Full training (2 nodes, 8x H100, effective batch size 4096, 30 epochs)
uv run python -m alphanovo.cli.submit mn5/train

# Smoke test (2 epochs, 20 files)
uv run python -m alphanovo.cli.submit mn5/train -- \
    data.limit_loaded_files=20 training.max_epochs=2

# Override any parameter
uv run python -m alphanovo.cli.submit mn5/train -- training.max_epochs=50
```

The launcher in `config/hydra/launcher/slurm_mn5_h100_train.yaml` owns the
allocation and module setup. Submitit starts each training rank; the Python
launcher enters Singularity directly. Set `MN5_CONTAINER` or `MN5_VENV` to select
an existing runtime. Use `--dry-run` to inspect resources and literal arguments.

### Monitoring

- **Logs:** Submitit output below `logs/submitit/`; training logs in `logs/mn5/`
- **Checkpoints:** `/gpfs/projects/ehpc608/checkpoints/<JOB_ID>/`
- **W&B:** Set `WANDB_API_KEY` before submitting; defaults to offline mode
