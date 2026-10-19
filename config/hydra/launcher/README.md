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

Training launcher presets share these defaults:

- `name: anovo` — SLURM job name
- `signal_delay_s: 120` — seconds before timeout to send SIGUSR1 for checkpointing
- `max_num_timeout: 3` — max requeue attempts on timeout
- `additional_parameters.requeue: true` — auto-requeue on preemption
- `submitit_folder: ${hydra.sweep.dir}/.submitit/%j` — Hydra-resolved output path
- `array_parallelism: 256` — max concurrent array jobs
- `mem_gb` — total node memory; all configs use `mem_gb` (not `mem_per_cpu`)

## Shared workflow presets

The [named Submitit workflows](../../jobs/README.md) select these smaller profiles
and override workload CPU, memory, time and array concurrency in their recipes:

| Preset | Hardware |
| --- | --- |
| `slurm_mpib_cpu` | Hyde CPU jobs on `p.hpcl94c` |
| `slurm_mpib_h100_single` | One full H100 on `p.hpcl91,p.hpcl94g` |
| `slurm_mpib_h100_tests` | One task holding two H100 GPUs |
| `slurm_dais_h200_tests` | One task holding two H200 GPUs |
| `slurm_raven_a100_tests` | One task holding four A100 GPUs |
| `slurm_mn5_h100_train`, `slurm_mn5_h100_smoke` | MN5 container training and smoke resources |

Named workflows disable automatic requeue and preserve their submitting Python
environment. MN5's Python runner launches one container per Submitit rank.

### Access fallbacks

One policy, [submission_fallbacks.yaml](../../compute/submission_fallbacks.yaml),
controls access fallbacks for every caller of the shared Submitit executor:

- CPU jobs: `p.hpcl94c` → `p.hpcl93`.
- H100 jobs on `p.hpcl91`/`p.hpcl94g`: L40S on `p.hpcl93`.

The executor validates the preferred request using `sbatch --test-only`, which
does not submit a job. Only configured access/unsupported-resource rejections
activate the fallback. Queued or busy hardware keeps the preferred request;
timeouts, controller failures and unrelated errors fail visibly. The fallback
retains CPU, memory, GPU count, nodes and wall time and must pass validation
before the real submission. A failed real submission is never retried implicitly.

Each switch is logged to stdout and the Submitit directory's `submission.log`.
For named workflows this is `logs/submitit/<workflow>/submission.log`.
`--dry-run` prints the eligible fallback and policy path without contacting SLURM.
