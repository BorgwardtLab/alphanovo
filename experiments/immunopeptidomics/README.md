# PXD006939 HLA benchmark

HLA-I/HLA-II reference selection, PTM-aware scoring, backbone recovery and paired
motifs for the species/HLA benchmark. See the [reference description](../../docs/pxd006939_dataset.md)
for search settings and holdout construction, and the [benchmark guide](../benchmark/README.md#latest-results)
for current results.

## Workflow

1. Prepare references, acquisition inputs and binding annotations in the
   [private preparation workflow](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/hla).
2. Select the curated references, cohorts and input files with the [shared configuration](shared/README.md).
3. Run AlphaNovo here and native baselines through the
   [private HLA workflow](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/hla).
4. Normalize saved outputs with `shared.external_to_predictions`; score with
   `shared.eval_model` and `shared.search_recovery`.
5. Render [HLA-I](hla_1/README.md), [HLA-II](hla_2/README.md), or the assembled
   `experiments.benchmark.compositing.render_benchmark` figure.

## Scheduled commands

Set `HLA_CAMPAIGN_CONFIG` to the selected configuration, then run from the
repository root:

```bash
uv run python -m alphanovo.cli.submit hla/eval --dry-run
uv run python -m alphanovo.cli.submit hla/eval
uv run python -m alphanovo.cli.submit hla/render --dependency EVAL_JOB_ID
```

Dependencies default to `afterok`; use the parent array ID. Arguments after `--`
select matrix indices for partial reruns, for example `hla/eval -- 2 14`.
`--launcher PRESET`, `--override resources.KEY=VALUE` and
`--override options.KEY=VALUE` select hardware, resources and workflow inputs.
Recipes live under `config/jobs/hla/`; `hla/render -- --jobs 4` sets render workers.

Binding annotations are curated inputs; their licensed predictor setup lives in the private repository.

## Interpretation

Declared runs define the cohort independently of prediction availability. Missing
predictions remain recall misses; invalid emissions remain precision errors.
HLA-I length panels use reference lengths 8–11 aa. Motifs describe paired,
binding-predictor-conditioned populations. See the
[evaluation methods](../../docs/benchmark_methodology.md) for mass matching,
denominators and limits on checkpoint independence.
