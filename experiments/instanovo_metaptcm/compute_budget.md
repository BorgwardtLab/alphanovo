# InstaNovo budget for the selected batch-128 comparisons

Revised 2026-10-13 against [the comparison note](/dais/u/phih/Documents/Git/instanovo_training_comparison_note.md) and the selected AlphaNovo ablation protocol.

**Plan 181 B200-hours of training for two independent models: 108 hours for the
primary equal-exposure run and 73 hours for the published-recipe run.** A
provisional reservation is **216 B200-hours**, split into five and four
24-hour allocations. Validation, full-corpus setup, checkpoint publication and
resume replay remain unmeasured; the reservation may need extension. Queue time
is additional. These are single-B200 estimates, not eight-GPU node estimates.

## Selected experiments

| Comparison | Profile | Batch | Native batch budget / cosine endpoint | Warmup | Training presentations |
|---|---|---:|---:|---:|---:|
| Primary: equal exposure | `config/equal_exposure.yaml` | 128 | 3,721,216 | 100,000 | **476,315,648 exactly** |
| Secondary: published recipe | `config/published_recipe.yaml` | 128 | 2,500,000 | 100,000 | **320,000,000 exactly** |

Both use InstaNovo **1.2.2**, native Adam, peak learning rate **5e-5**, weight
decay zero, gradient clip 10, FP16, one GPU and accumulation one. The released
model architecture, native peak processing and published 40-token validation
decoding limit are retained. Training labels are not truncated to that limit. The primary
explicitly sets the native cosine endpoint to 3,721,216; the secondary retains
2,500,000. Warmup remains the released 100,000 updates in both. After warmup,
the decay durations are 3,621,216 and 2,400,000 successful scheduler steps.

Both stop on **consumed spectrum presentations**, including AMP-skipped batches.
The primary preserves 3,721,216 attempted native batches and the secondary
preserves the release's exact 2,500,000 attempted-batch limit. These are the
numbers of successful Adam updates only if no skips occur.
Native Accelerate skips scheduler advancement alongside skipped Adam steps;
with skips, either model can finish before reaching its nominal cosine endpoint,
as the released pipeline does. Report attempted batches, successful updates,
presentations and skips separately.
Native `drop_last=True` keeps each consumed training batch at 128. Loader replay
performs no forward pass and does not add exposure. A hard-kill rollback can
repeat computation beyond the checkpointed budget; record that cost separately.

These are **two independent from-scratch runs**. The primary has a different LR
decay curve after the shared warmup, so its first 2.5 million updates cannot
also represent the original published schedule. The secondary applies the released training
recipe to this corpus and vocabulary; it is not a reproduction of released
weights or their original training corpus.

The AlphaNovo reference is its separate component ablation: 58,144 updates ×
effective global batch 8,192 = 476,315,648 presentations. At the selected corpus
size, this is 8.1229 corpus-equivalent passes; the secondary is 5.4571 passes.
See [Methods §4.3.2](/dais/u/phih/Documents/papers/alphanovo_paper/sections/04_methods.tex:113).
This comparison matches data and exposure, not compute, parameter count or
convergence.

## Training compute

The [batch-128 pilot](/dais/fs/scratch/phih/instanovo_metaptcm_trial/runs/20261012T115300Z/gpu/batch128/summary.json)
provides a short interior timing proxy: 6,400 spectra / 4.32416628 seconds =
**1,480.054 spectra/s**. Forward-entry timestamps omit the final optimizer
completion and include one warmup batch; this is weaker evidence than a sustained
synchronized benchmark. The pilot used sampled `holdout10` inputs, not the full
selected `ptmsplit` corpus. The 20% allowance is a planning buffer, not a measured
validation or recovery cost.

| Run | Raw training projection | With 20% allowance, rounded up | Provisional allocations | Reserved GPU-hours |
|---|---:|---:|---:|---:|
| Equal exposure | 89.40 h | **108 h** | 5 × 24 h | **120** |
| Published recipe | 60.06 h | **73 h** | 4 × 24 h | **96** |
| Both | 149.45 h | **181 h** | 9 × 24 h | **216** |

Each allocation requests one B200, 12 physical cores / 24 allocated logical
CPUs and 64 GiB host RAM. The 23h45m pre-timeout pause gives at most **118.75 h**
of child-process time for the primary and **95 h** for the secondary, or
**213.75 h** combined. Nine fully used allocations occupy **5,184 logical
CPU-hours** alongside the GPUs. Resume uses the same immutable source and run
plan. Bounded SLURM arrays schedule five and four sequential slots, with at most
one active GPU task per model. The launcher does not self-requeue; it refuses
automatic continuation after a recorded failed attempt. Normal pauses reuse the
same native state and W&B ID. If a model finishes early, a remaining slot can
incur setup/verification time but performs no further optimizer updates.

Runs may use one B200 each concurrently after the shared input audit, or run
sequentially. Parallel execution reduces elapsed time, not aggregate GPU-hours.
Full-data throughput, validation and repeated setup can change either forecast.

DAIS accounting was checked on 2026-10-13: shared `gpu1` has
`TRESBillingWeights=CPU=0,GRES/gpu=1.0`; completed single-B200 trials show
`billing=1`. Requesting `--gres=gpu:b200:1` accounts for one GPU. The CPU-hours
above describe occupied resources and do not add CPU billing in this partition.

The initial comparison allocations failed before training on a native Boolean
metadata schema omission, consuming **0.18 B200-hours** in their two startup
attempts. Later slots exited immediately under the failed-attempt guard. The
local loader correction retains converted data and selected model settings;
replacement runs use fresh source/output/tracking identities. This startup cost
is additional to the training projection above.

## Validation, selection and recovery

Both models use the ablation's **9,109 Monodelphis domestica** validation records
from `holdout10/validation_deleaked_by_species/Monodelphis_domestica`. The other
four species remain separate evaluation inputs. Both comparisons use the
**final budget checkpoint**, matching AlphaNovo's selection rule.
`checkpoint_metric: null` disables best-loss selection; full-state recovery
still saves the final model. The final `latest.json` is selected only after
`training_summary.json` reports `status: complete` and its budget counters pass
inspection. A latest checkpoint from a paused run is not the final result.

The unchanged 100,000-attempt validation cadence gives, with no AMP skips:

| Run | Periodic full validations | Initial full validation | Final endpoint on native cadence? |
|---|---:|---:|---|
| Equal exposure | 37 | 1 | No: last at 3,700,000 |
| Published recipe | 25 | 1 | Yes: at 2,500,000 |

Both also run ten sanity batches. Resumes skip initial validation. Each minute
per full validation adds **0.633 h** to the primary or **0.433 h** to the
secondary, approximately **1.067 h** combined. Native autoregressive validation
has not been timed on these records. Endpoint test evaluation is additional;
validation-loss selection is not used for the final comparison.

Hourly native Accelerate state saves, pre-timeout save/pause, atomic publication,
input/configuration/source binding and replay remain in place. Five primary
allocations entail up to five startups and four consumed-epoch replays; four
secondary allocations entail up to four startups and three replays. A replay can
load and process nearly one entire epoch without GPU updates. Long setup or
validation can exhaust the checkpoint grace period; resume then uses the previous
complete state. Hashing/fsync cost of full-state saves remains unmeasured.

Tracking uses only the verified personal W&B identity `pjhartout`. Source,
spectra and checkpoints remain local; no upstream commits or uploads are made.

## Shared conversion and input audit

Both runs share one complete conversion of
**`v0.8.3_ptmsplit/train_peptdeep_bootstrap_5`**, **58,638,697 records / 220.257 GiB**
according to [source metadata](/dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3_ptmsplit/dataset_info.json:66).
The [ablation configuration](/dais/u/phih/Documents/Git/alphanovo/worktrees/feat/ablations/experiments/ablations/training/base.yaml:18)
uses this source, not the pilot's `holdout10` training split. Supply its validation
root separately because `ptmsplit` has no species validation directory.
Fresh conversion outputs and provenance are required; pilot receipts cannot be
resumed against the changed source. Convert all five held-out cohorts, but pass
only `Monodelphis_domestica__*.parquet` into training and its audit.

| CPU-only preparation | Planning time | Physical / logical CPUs | RAM |
|---|---:|---:|---:|
| Complete Arrow-to-Parquet conversion with hashes | 30–60 min | 8 / 16 | 64 GiB |
| Complete native input audit | 25–45 min | 8 / 16 | 32 GiB |
| Shared total | **55–105 min** | **14.7–28 allocated logical CPU-hours** | |

The completed full run on 2026-10-13 measured **16.2 minutes for conversion**
and **20.0 minutes for the native audit**. Including process startup, their SLURM
allocations totaled **36m46s / 9.8 allocated logical CPU-hours**. Conversion
produced **188.679 GiB** of Parquet, including all five held-out cohorts. These
measurements used a warm shared filesystem after earlier conversion attempts;
retain the conservative preparation estimate for another cluster or a cold run.
See the [conversion receipt](/dais/fs/scratch/phih/instanovo_metaptcm_trial/runs/20261013T083340Z_batch128_comparison/data_native_empty/conversion_manifest.json)
and [complete input audit](/dais/fs/scratch/phih/instanovo_metaptcm_trial/runs/20261013T083340Z_batch128_comparison/audit_native_empty/preflight.json).

The audit passed **58,638,697 training rows and 9,109 validation rows**. Maximum
label lengths were 64 and 30 tokens, respectively. Native processing supplies a
dummy spectrum for 5,466 training records (5,464 empty after filtering and two
empty source spectra); these records are retained and identified in the receipt.
No validation record requires a dummy spectrum.

Use DAIS's CPU `small` partition with eight workers. These conservative estimates
come from [conversion recovery measurements](/dais/fs/scratch/phih/instanovo_metaptcm_trial/runs/20261012T142301Z_recovery/conversion_budget_with_recovery.json),
not a cold full-corpus run. Reserve **230 GiB data + 8 GiB states per model =
246 GiB additional scratch**, apart from existing inputs/pilots. The estimate
covers last two, best/staging states; the selected profiles omit a best state.
Verify actual full-vocabulary checkpoint sizes.

Full conversion creates the vocabulary. The complete audit must verify source
and converted row counts, measured precursor inputs, token coverage, positional
capacity, charge eligibility and native dummy-spectrum handling. Training must
not silently discard records to make the comparison fit. Native setup builds a
set of unique sequences; its full-corpus startup RAM remains unmeasured.

At batch 128 the pilot reserved **10.441 GiB GPU memory / 5.9%** of the
178.351-GiB B200. The earlier job's **6.921 GiB host MaxRSS** covers sequential
128/512 trials, not isolated full-corpus batch128 setup. Requesting 64 GiB host
RAM is provisional until the complete audit and startup measurement.

## Hardware trial retained as an alternative

The [repeated single-B200 hardware trial](/dais/fs/scratch/phih/instanovo_metaptcm_trial/runs/20261013T074119Z_batch_scaling/batch_scaling_report.json)
measured batch512 at 1,904.895 spectra/s and batch1024 at 1,970.593 spectra/s;
batch1024 was 3.45% faster. Corresponding equal-exposure training plans were
84 and 81 hours. Those profiles change optimization and are not selected for
these two batch-128 comparisons. No multi-GPU scaling has been measured.
