# Slurm launchers

Hydra/Submitit presets define cluster partitions, GPU requests, CPU/memory,
wall time and node counts. Training batch sizes come from `config/train.yaml`, and
`hardware=<card>` selects inference batch sizes, precision and attention settings.
Select a preset from the repository root:

```bash
uv run python scripts/train.py hydra/launcher=slurm_raven_a100_gpu1 --multirun
```

Keep one preset per cluster and partition. GPU types in preset names describe
the default hardware. Use overrides for GPU types, node counts, tests and
experiment resources.

## Workflow submission

Use [Hydra entry points or direct sbatch commands](../../../experiments/README.md).
For dependent stages, see the [Submitit workflow settings](../../../experiments/benchmark/preparation.md#workflow-submission).

## Viper

CPU presets use `small` for shared jobs and `general` for exclusive nodes.
MI300A presets use `apu1` for one APU and `apu` for two; prepare a ROCm
environment for accelerator jobs. APU requests use Viper's `constraint: apu`
and GRES interface. See the
[Viper CPU guide](https://docs.mpcdf.mpg.de/doc/computing/viper-user-guide.html)
and [Viper GPU guide](https://docs.mpcdf.mpg.de/doc/computing/viper-gpu-user-guide.html).
