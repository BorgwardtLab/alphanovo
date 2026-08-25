# SLURM Launcher Configs

Hydra launcher configs for submitting jobs to our SLURM clusters via
`hydra-submitit-launcher`. Select a launcher with:

```bash
python scripts/train.py hydra/launcher=slurm_dais_b200_gpu1 -m
```

## Naming Convention

```
slurm_<cluster>_<gputype>_<partition>
```

For MPIB, where a single partition can run both single- and multi-node jobs,
a `_2node` suffix distinguishes the multi-node variant.

For the DAIS and Raven clusters, `gpu` is the multi-node exclusive partition
and `gpu1` is the single-node shared partition; MPIB instead uses partitions
`p.hpcl91`, `p.hpcl93`, and `p.hpcl94g`, with multi-node launchers marked
by a `_2node` suffix.

## Available Launchers

### DAIS

| Config | GPU | Partition | Nodes | GPUs/node | Notes |
|--------|-----|-----------|-------|-----------|-------|
| `slurm_dais_h200_gpu` | H200 | gpu | 2 | 8 | Multi-node, exclusive |
| `slurm_dais_h200_gpu1` | H200 | gpu1 | 1 | 1 | Single node, shared |
| `slurm_dais_h200_gpu1_2gpu` | H200 | gpu1 | 1 | 2 | Two tasks, one GPU each |
| `slurm_dais_b200_gpu` | B200 | gpu | 2 | 8 | Multi-node, exclusive |
| `slurm_dais_b200_gpu1` | B200 | gpu1 | 1 | 8 | Single node, shared |

`gpu` grants exclusive node access for multi-node jobs. `gpu1` is shared,
single-node only. Both partitions contain all GPU types; the `gres`
parameter selects the hardware.

### Raven

| Config | GPU | Partition | Nodes | GPUs/node | Notes |
|--------|-----|-----------|-------|-----------|-------|
| `slurm_raven_a100_gpu` | A100 | gpu | 4 | 4 | Multi-node, exclusive |
| `slurm_raven_a100_gpu1` | A100 | gpu1 | 1 | 1 | Single node, shared |

### MPIB (hyde)

| Config | GPU | Partition | Nodes | GPUs/node | Notes |
|--------|-----|-----------|-------|-----------|-------|
| `slurm_mpib_h100_hpcl91` | H100 | p.hpcl91 | 1 | 4 | |
| `slurm_mpib_h100_hpcl91_2node` | H100 | p.hpcl91 | 2 | 4 | |
| `slurm_mpib_l40s_hpcl93` | L40S | p.hpcl93 | 1 | 4 | |
| `slurm_mpib_l40s_hpcl93_2node` | L40S | p.hpcl93 | 2 | 4 | |
| `slurm_mpib_h100_hpcl94g` | H100 | p.hpcl94g | 1 | 4 | |
| `slurm_mpib_h100_hpcl94g_2node` | H100 | p.hpcl94g | 2 | 4 | |
| `slurm_mpib_mig2g_hpcl91` | MIG 2g.20gb | p.hpcl91 | 1 | 6 | Single node only (NCCL limitation) |
| `slurm_mpib_mig1g_hpcl91` | MIG 1g.10gb | p.hpcl91 | 1 | 16 | Single node only (NCCL limitation) |

### Local

`local` runs jobs locally without SLURM (for debugging).

## Common Settings

All SLURM launchers share these defaults:

- `name: anovo` — SLURM job name
- `signal_delay_s: 120` — seconds before timeout to send SIGUSR1 for checkpointing
- `max_num_timeout: 3` — max requeue attempts on timeout
- `additional_parameters.requeue: true` — auto-requeue on preemption
- `submitit_folder: ${hydra.sweep.dir}/.submitit/%j` — Hydra-resolved output path
- `array_parallelism: 256` — max concurrent array jobs
- `mem_gb` — total node memory; all configs use `mem_gb` (not `mem_per_cpu`)
