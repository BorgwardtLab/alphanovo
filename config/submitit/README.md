# Submitit resource presets

These mappings pass directly to `submitit.AutoExecutor.update_parameters`.
Select one with `alphanovo.cli.submit --launcher NAME`; add workload overrides
under the recipe's `resources` mapping. Constructor options such as the log
folder, interpreter and timeout retry limit stay separate from job resources.

SLURM-only keys use `slurm_`, including `slurm_partition`, `slurm_gpus_per_task`,
`slurm_array_parallelism` and `slurm_additional_parameters`. Keys inside
`slurm_additional_parameters` retain their `sbatch` names.

The profiles cover the recipe CLI's supported sites. Hydra training multiruns
continue using `config/hydra/launcher/`, whose plugin expects a different schema.
The recipe CLI does not translate Hydra launcher configurations.
