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

No MN5-specific test script ships any more. `tests/test.sh` is the single portable entry
point, but it activates a venv directly rather than entering a container, so on MN5 it has
to be invoked inside the Singularity container with `VENV_DIR` pointing at the venv from
the previous section. That combination is untested.

## Training

```bash
# Full training (2 nodes, 8x H100, effective batch size 4096, 30 epochs)
sbatch experiments/mn5/train_multinode.sh +mn5=multinode

# Smoke test (2 epochs, 20 files)
sbatch experiments/mn5/train_multinode.sh +mn5=multinode \
    data.limit_loaded_files=20 training.max_epochs=2

# Override any parameter
sbatch experiments/mn5/train_multinode.sh +mn5=multinode training.max_epochs=50
```

### Monitoring

- **Logs:** `logs/mn5/train_multinode_<JOB_ID>.{out,err}`
- **Checkpoints:** `/gpfs/projects/ehpc608/checkpoints/<JOB_ID>/`
- **W&B:** Set `WANDB_API_KEY` before submitting; defaults to offline mode
