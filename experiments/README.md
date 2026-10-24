# Experiment workflows

Keep job-specific commands, input paths and resource overrides beside their
experiment under `experiments/`. Native hardware presets live in
[`config/submitit/`](../config/submitit/).
These presets use native Submitit resource keys; Hydra training multiruns retain
their separate `config/hydra/launcher/` plugin configurations.
The submission command takes the recipe's path relative to `experiments/`,
without `.yaml`; for example, `benchmark/run_alphanovo` loads
[`benchmark/run_alphanovo.yaml`](benchmark/run_alphanovo.yaml).

Run from the repository root in the prepared uv environment:

```bash
uv run python -m alphanovo.cli.submit benchmark/run_alphanovo --dry-run --override options.checkpoint=/shared/model.ckpt
uv run python -m alphanovo.cli.submit preprocessing/extract_capped20_sequences --dry-run
make test-cluster SITE=dais SUBMIT_ARGS="--dry-run"
```

Remove `--dry-run` to submit with Submitit. The preview prints each task's literal
arguments, working directory, environment and resolved resources. Logs go below
`logs/submitit/<workflow>/`; workflows never resubmit automatically after a timeout
or preemption.

Select hardware through `--launcher <config/submitit preset>`. Change workload
settings with repeated `--override KEY=VALUE`, for example
`--override resources.mem_gb=96 --override resources.timeout_min=120`.
GPU counts in `gpus_per_node`, `slurm_gpus_per_task` and typed `slurm_gres` must agree; choose
a queue preset and supply the workload overrides when changing sites.
For cluster tests, `make test-cluster SITE=hyde|dais|raven|viper` supplies those overrides.

Access fallbacks are defined once in
[`config/compute/submission_fallbacks.yaml`](../config/compute/submission_fallbacks.yaml):
Hyde CPU requests can use `p.hpcl93` when `p.hpcl94c` is inaccessible, and H100
requests can use L40S there when the preferred request is rejected. Busy hardware
does not trigger a fallback. Each switch is logged to stdout and the workflow's
`submission.log`; dry runs show the policy without contacting SLURM.

Arguments after `--` are passed literally to the workflow, without shell expansion:

```bash
uv run python -m alphanovo.cli.submit joint_eval --dry-run -- \
  --checkpoint /shared/model.ckpt --peak-dir /shared/curated_hdf \
  --output-csv outputs/metrics.csv --predictions-dir outputs/predictions
```

Dependencies default to `afterok`; set `--dependency-type` explicitly when
another condition is required. Preparation and native prediction formatting
live in the private baseline repository. Scoring standardized predictions and
rendering figures are described in the [benchmark guide](benchmark/README.md).

Each recipe selects a shared launcher directly and adds workload resource overrides. It provides
either a literal `command` argv list or a `factory` that expands an input manifest
into `alphanovo.cli.submit.SlurmCommand` tasks. `python` resolves to the submitting environment's
interpreter. Optional `environment`, `cwd` and workflow `options` are explicit.
Manifest indices are assigned centrally from zero, and each task carries its
actual inputs rather than reading a SLURM index at runtime.
