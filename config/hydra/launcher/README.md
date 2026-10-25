# Slurm launchers

Hydra/Submitit presets define cluster partitions, GPU requests, CPU/memory,
wall time and node counts. Select one from the repository root:

```bash
uv run python scripts/train.py hydra/launcher=slurm_raven_a100_gpu1 --multirun
```

Keep one preset per cluster and partition. GPU types in preset names describe
the default hardware. Use overrides for GPU types, node counts, tests and
experiment resources.

## Workflow submission

Use [Hydra entry points or direct sbatch commands](../../../experiments/README.md).
DIA and entrapment dependency chains use the native presets in `config/submitit/`.
Submission errors propagate for the selected partition and GPU request.

## Viper

CPU presets use `small` for shared jobs and `general` for exclusive nodes.
MI300A presets use `apu1` for one APU and `apu` for two; prepare a ROCm
environment for accelerator jobs. APU requests use Viper's `constraint: apu`
and GRES interface. Each queue has matching presets under
`config/hydra/launcher/` and `config/submitit/`. See the
[Viper CPU guide](https://docs.mpcdf.mpg.de/doc/computing/viper-user-guide.html)
and [Viper GPU guide](https://docs.mpcdf.mpg.de/doc/computing/viper-gpu-user-guide.html).
