# Slurm launchers

Hydra/Submitit presets define cluster partitions, GPU requests, CPU/memory,
wall time and node counts. Select one from the repository root:

```bash
uv run python scripts/train.py hydra/launcher=slurm_raven_a100_gpu1 --multirun
```

Keep one preset per cluster and partition. GPU types in preset names describe
the default hardware. Use overrides for GPU types, node counts, tests and
experiment resources.

## Named workflows

[Workflow recipes](../../../experiments/README.md) select a launcher and override workload
resources. Common choices are `slurm_mpib_cpu`, `slurm_mpib_h100_single`, and the
`slurm_{mpib,dais,raven}_*_tests` presets. MN5 presets use its container runner.

```bash
uv run python -m alphanovo.cli.submit tests \
  --launcher slurm_raven_a100_tests --dry-run
```

Named workflows preserve the submitting Python environment and disable automatic
requeue. Training presets configure their own requeue policy. GPU counts in
`gpus_per_node`, `gpus_per_task` and typed `gres` must agree.

## Access fallbacks

[submission_fallbacks.yaml](../../compute/submission_fallbacks.yaml) controls the
shared executor's fallback requests:

- Hyde CPU: `p.hpcl94c` to `p.hpcl93`.
- Hyde H100: `p.hpcl91`/`p.hpcl94g` to L40S on `p.hpcl93`.

`sbatch --test-only` validates access before submission. Only configured access
or unsupported-resource rejections activate a fallback; busy hardware stays
queued on the preferred request. A fallback preserves CPU, memory, GPU/node
counts and wall time, and must pass validation. Failed real submissions are
not retried implicitly.

Switches are logged to stdout and the Submitit directory's `submission.log`.
`--dry-run` shows eligible fallbacks without contacting Slurm.
