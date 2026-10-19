# Named cluster workflows

Run from the repository root in the prepared uv environment:

```bash
uv run python -m alphanovo.cli.submit benchmark/extract_massivekb --dry-run
uv run python -m alphanovo.cli.submit preprocessing/extract_capped20_sequences --dry-run
uv run python -m alphanovo.cli.submit tests --launcher slurm_dais_h200_tests --dry-run
```

Remove `--dry-run` to submit with Submitit. The preview prints each task's literal
arguments, working directory, environment and resolved resources. Logs go below
`logs/submitit/<workflow>/`; workflows never resubmit automatically after a timeout
or preemption.

Select hardware through `--launcher <config/hydra/launcher preset>`. Change workload
settings with repeated `--override KEY=VALUE`, for example
`--override resources.mem_gb=96 --override resources.timeout_min=120`.
GPU counts in `gpus_per_node`, `gpus_per_task` and typed `gres` must agree; choose
the corresponding workload preset when changing sites.

Access fallbacks are defined once in
[`config/compute/submission_fallbacks.yaml`](../compute/submission_fallbacks.yaml):
Hyde CPU requests can use `p.hpcl93` when `p.hpcl94c` is inaccessible, and H100
requests can use L40S there when the preferred request is rejected. Busy hardware
does not trigger a fallback. Each switch is logged to stdout and the workflow's
`submission.log`; dry runs show the policy without contacting SLURM.

Arguments after `--` are passed literally to the workflow, without shell expansion:

```bash
uv run python -m alphanovo.cli.submit benchmark/rescore --dry-run -- /shared/rescore.tsv
uv run python -m alphanovo.cli.submit benchmark/build_ptm --dry-run -- \
  /shared/observed_arrow /shared/new_ptm_benchmark --cap 5000
uv run python -m alphanovo.cli.submit benchmark/ptm_finalize \
  --dependency 123 --dependency 456 --dependency-type afterany --dry-run
```

Dependencies default to `afterok`. PTM finalization uses `afterany` when failed
inference tasks should be reported as gaps while available strata are scored.
Allele aggregation uses `afterok` on the complete producer array.

A recipe selects a launcher and adds workload resource overrides. It provides
either a literal `command` argv list or a `factory` that expands an input manifest
into `SlurmCommand` tasks. `python` resolves to the submitting environment's
interpreter. Optional `environment`, `cwd` and workflow `options` are explicit.
`extends: family/base` shares recipe defaults; inheritance is bounded and cycles
fail before submission. Manifest indices are assigned centrally from zero, and
each task carries its actual inputs rather than reading a SLURM index at runtime.
