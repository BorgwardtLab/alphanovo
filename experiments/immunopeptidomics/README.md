# PXD006939 HLA benchmark

This directory implements the PXD006939 **HLA-I and HLA-II** comparison used by the benchmark suite
and species/HLA composite: reference ingestion, input staging, native inference and adaptation,
PTM-aware scoring, reference-backbone recovery, length panels and paired motif panels.

The separate IFN-gamma and A375 studies, additional dataset pipelines, augmented FASTA searches,
checkpoint comparisons, legacy standalone RNoVA HLA scoring, extra predictor comparisons and external
motif-atlas analyses are archived outside the source tree. The PTM benchmark and species/HLA
composite remain active. Shared datasets and reported results remain available.

## Workflow

1. `shared/PXD006939/build_gt.py` reads the existing Chong-2018 reproduction and its released
   construction-time holdout, preserving reference modifications and sites.
2. `shared/campaign.py`, `shared/input_evidence.py`, `shared/convert_slice.py` and `shared/hdf_to_mgf.py`
   freeze the declared runs and require every reference-labelled spectrum as input to each model.
3. Native model runners in the
   [shared baseline runtime](../benchmark/README.md#baseline-execution-source)
   and `shared/external_to_predictions.py` preserve spectrum identity, saved token
   semantics and unresolved emissions. That runtime orchestrates baseline campaigns;
   local `../benchmark/repair_products.py` builds scored products.
4. `shared/eval_model.py` and `shared/novor.py` produce PTM-aware same-spectrum metrics.
   `shared/search_recovery.py` reports unique reference-backbone recovery from matching PSMs.
5. `hla_1/` and `hla_2/` produce length and motif panels. The species/HLA benchmark
   composite producer is `../benchmark/compositing/render_benchmark.py`.
   The `hla/render` Submitit workflow renders the standalone panel families.

## Scheduled commands

Run named workflows from the selected checkout on the cluster login node:

```bash
uv run python -m alphanovo.cli.submit hla/eval --dry-run
uv run python -m alphanovo.cli.submit hla/eval
uv run python -m alphanovo.cli.submit hla/audit --dependency EVALUATION_ARRAY_ID
uv run python -m alphanovo.cli.submit hla/render --dependency AUDIT_JOB_ID
```

Dependencies default to `afterok`; an evaluation or denominator-audit failure blocks its downstream
render. Use the parent array ID reported by Submitit for array dependencies. `hla/eval` derives every
task from the campaign registry. Arguments after `--` select explicit matrix indices for partial
reruns, for example `hla/eval -- 2 14`; they are remapped to a new contiguous array.

The recipes under `config/jobs/hla/` inherit CPU or single-GPU launchers and shared workload defaults.
`--launcher PRESET` selects another cluster; repeat `--override resources.KEY=VALUE` to change an
allocation, and `--override options.KEY=VALUE` to change a dynamic inventory. Set
`HLA_CAMPAIGN_CONFIG` before submission to select the frozen campaign, including its cohort and
saved native alphabet. The selected checkout is the job working directory; use
`--override cwd=/shared/source/checkout` to select a different source root.

CPU work uses the Hyde CPU partition. Inference arrays cap concurrency at four single-GPU tasks;
this cap does not account for other jobs already running under the same account. Original per-task
CPU, memory and wall-time requests are retained. `hla/render -- --jobs 4` runs its bounded rendering
workers inside one allocation.

The class-I motif population uses NetMHCpan-4.2 reference binder membership. Class-II motifs use
NetMHCIIpan-4.3 binding cores. Install both licensed predictors separately. MHCflurry, MHCnuggets,
BigMHC and the archived predictor-comparison environments are no longer dependencies.

## Cohorts and interpretation

The declared run lists define the cohort independently of prediction availability. Scoring selects
the existing held-out reference spectra within those runs. The HLA-I length panels additionally
use reference lengths 8–11 aa.

Missing predictions remain recall misses. Invalid or unresolved emissions remain precision errors.
Correctness uses PTM-aware mass equivalence at the configured tolerances. Mass-equivalent matches
can differ in chemical identity or PTM localization. Backbone agreement is a separate diagnostic.

The source holdout was constructed for MetaPTCM `v0.8.3_holdout10`. Assessing checkpoint independence
also requires its initialization, training and model-selection records. Motif panels describe
agreement with binding predictions; binding validation requires experimental evidence. See
the [benchmark guide](../benchmark/README.md#what-the-results-support) for interpretation.

## Configuration and regeneration

`HLA_CAMPAIGN_CONFIG` selects explicit PXD006939 references, frozen cohorts, native/prediction
paths and saved AlphaNovo alphabet contracts. Both `hla1_pxd6939` and `hla2_pxd6939` are supported.
Supply the declared cohort and inference vocabulary explicitly.

See [shared workflow instructions](shared/README.md), [HLA-I producers](hla_1/README.md),
[HLA-II producers](hla_2/README.md), and [reference construction](shared/PXD006939/README.md).
Store generated artifacts in configurable ignored staging directories or the shared publication
directory.
