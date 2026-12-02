# SLURM launcher configs

Keep one launcher per cluster and partition. From the repository root, select the
launcher for the allocation. Training batch sizes come from `config/train.yaml`, and
`hardware=<card>` selects inference batch sizes, precision and attention settings.

```bash
uv run python scripts/train.py hydra/launcher=slurm_dais_h200_gpu1 -m
```

## Queue presets

The GPU type in a preset's name describes its default hardware.

| Config | Cluster | Partition | Default GPU | Nodes | GPUs/node |
|--------|---------|-----------|-------------|-------|-----------|
| `slurm_dais_h200_gpu` | DAIS | gpu | H200 | 2 | 8 |
| `slurm_dais_h200_gpu1` | DAIS | gpu1 | H200 | 1 | 1 |
| `slurm_raven_a100_gpu` | Raven | gpu | A100 | 4 | 4 |
| `slurm_raven_a100_gpu1` | Raven | gpu1 | A100 | 1 | 1 |
| `slurm_mpib_h100_hpcl91` | MPIB | p.hpcl91 | H100 | 1 | 4 |
| `slurm_mpib_l40s_hpcl93` | MPIB | p.hpcl93 | L40S | 1 | 4 |
| `slurm_mpib_h100_hpcl94g` | MPIB | p.hpcl94g | H100 | 1 | 4 |
| `slurm_viper_cpu_small` | Viper | small | CPU | 1 | 0 |
| `slurm_viper_cpu_general` | Viper | general | CPU | 1 | 0 |
| `slurm_viper_mi300a_apu1` | Viper | apu1 | MI300A | 1 | 1 |
| `slurm_viper_mi300a_apu` | Viper | apu | MI300A | 1 | 2 |

`local` runs jobs locally. DAIS and Raven use `gpu` for exclusive allocations and
`gpu1` for shared, single-node allocations.

Viper uses `small` for shared CPU jobs and `general` for exclusive CPU nodes.
`apu1` requests one MI300A; `apu` requests an exclusive node with two.
APU requests use Viper's `constraint: apu` and GRES interface.
Use a ROCm environment for the MI300A presets. See the
[Viper CPU guide](https://docs.mpcdf.mpg.de/doc/computing/viper-user-guide.html)
and [Viper GPU guide](https://docs.mpcdf.mpg.de/doc/computing/viper-gpu-user-guide.html).

## Resource overrides

Use overrides for GPU types, node counts, tests, and experiment resources.
Select a B200 on DAIS with the shared queue preset:

```bash
uv run python scripts/train.py hydra/launcher=slurm_dais_h200_gpu1 \
  hydra.launcher.additional_parameters.gres=gpu:b200:1 -m
```

Request two MPIB nodes by overriding the queue preset and training configuration:

```bash
uv run python scripts/train.py hydra/launcher=slurm_mpib_h100_hpcl94g \
  hydra.launcher.nodes=2 compute.num_nodes=2 -m
```

For two H200 GPUs with one SLURM task per GPU, remove the preset's per-node and
per-task GPU fields and specify the total through `gres`:

```bash
uv run python scripts/train.py hydra/launcher=slurm_dais_h200_gpu1 \
  hydra.launcher.cpus_per_task=8 hydra.launcher.tasks_per_node=2 \
  hydra.launcher.mem_gb=480 \
  '~hydra.launcher.gpus_per_node' '~hydra.launcher.gpus_per_task' \
  hydra.launcher.additional_parameters.gres=gpu:h200:2 compute.devices=2 -m
```

MIG selections use the `p.hpcl91` preset with an explicit slice type. A slice holds
fewer spectra than the default training batch, so set the batch sizes explicitly:

```bash
uv run python scripts/train.py hydra/launcher=slurm_mpib_h100_hpcl91 \
  loaders.train_batch_size=16 loaders.val_batch_size=96 \
  hydra.launcher.gpus_per_node=6 hydra.launcher.gpus_per_task=6 \
  +hydra.launcher.additional_parameters.gres=gpu:h100_pcie_2g.20gb:6 \
  compute.devices=6 -m
```

For the smaller slices, use `gpu:h100_pcie_1g.10gb:16` with smaller batch sizes,
and set both GPU counts and `compute.devices` to `16`. Keep MIG jobs on one node.
