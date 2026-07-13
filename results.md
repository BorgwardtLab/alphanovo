# TTO experimental results

Date: 2026-07-13

This document records the implementation and experimental evidence for
AlphaNovo test-time optimization (TTO) before LoRA development. Run outputs,
raw data, checkpoints, and spectral libraries remain external artifacts and
are not committed to git.

## Repository receipts

The batch-wide TTO implementation was committed on `feat/per-run-tto` as:

- `3cafde91 feat: add batch-wide test-time optimization workflow`

Relevant preceding commits on `feat/per-run-tto` are:

- `0559ba63 feat: add per-run test-time optimization workflow`
- `6296981d refactor: prepare run baseline once and reuse across sweep configs`
- `455d9312 refactor: consolidate FASTA matching into alphanovo.fasta package`
- `99525d0d feat: log adaptation loss per step and record FASTA map-rate`
- `663dc7e4 fix: skip CAM expansion for inconsistent predictions instead of aborting match`

Pre-commit verification for `3cafde91`:

- `uv run pytest tests/unit/test_tto.py tests/unit/test_tto_batch.py tests/unit/test_tto_dia_union.py`
  - 30 passed, 5 warnings
- Ruff pre-commit checks passed.
- Ruff formatting passed.
- `uv run ty check` passed.

## Implementation delivered

The committed workflow provides:

- Per-run TTO with a frozen AlphaNovo checkpoint and a zero-initialized external
  `RunAdapter`.
- Prediction spectral-library input, including observed spectra, stored
  predictions, and enriched `sequence_with_bags` anchor patterns.
- Shared FASTA matching with exact, I/L-normalized, anchor-bag, and one-event
  mass-equivalent matching, concrete candidates, coordinates, and PTM position
  projection.
- Deterministic FASTA-backed support selection and a per-reference spectrum cap.
- Batch manifests covering multiple samples and injections.
- Leave-one-injection-out fitting with equal injection weighting.
- Cached support examples so adapter sweeps do not repeat prediction enrichment
  and FASTA matching.
- One production adapter fitted on all injections and reused for inference on
  every injection.
- Fair-union DIA libraries: baseline and every TTO arm are evaluated in one
  shared DIA-NN search space, then attributed through a membership table.
- DIA aggregation reporting absolute confirmations, confirmations in at least
  two replicates, introduced confirmations, lost baseline confirmations, and
  confirmation rate.

Primary implementation files:

- `alphanovo/model/run_adapter.py`
- `alphanovo/tto/optimization.py`
- `alphanovo/tto/workflow.py`
- `alphanovo/tto/batch.py`
- `scripts/tto_batch.py`
- `scripts/tto_dia_union.py`
- `docs/test_time_optimization.md`

## Data and setup receipts

HumanP1 raw-data roots:

- DDA: `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/DDA/raw/raw/`
- DIA: `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/DIA/raw/`
- Common raw-file prefix: `20251126_OA3_Eno03_16p3min_`

The acquisition batch contains eight DDA conditions and three DIA replicates
per condition:

- ST88-14: C11 untreated, C12 IFN-gamma
- ST88-3: D1 untreated, D2 IFN-gamma
- NF90-8: C7 untreated, C8 IFN-gamma
- S462: C9 untreated, C10 IFN-gamma

Model and FASTA used by the initial F2 study:

- Checkpoint family: `ms9_pp2_comp02_pd_retr`, epoch 12, peptide recall 0.5156
- Checkpoint source: `logs/alphanovo/2026-06-01_23-46-38/checkpoints/`
- FASTA: `Lebedev/decode/human_proteome_swissprot.fasta`, 20,431 proteins

## Initial single-run F2 sweep

Artifact root:

`/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/sweep_F2/`

Receipts:

- Full report: `REPORT.md`
- Complete 36-configuration table: `sweep_results.csv`
- Per-configuration outputs: `config_*/out/`
- Correct checkpoint-matched control: `../ms9_noadapter_F2/out/`

The sweep used 36 configurations:

- Learning rate: 0.001, 0.01, or 0.05
- Steps: 10, 50, or 200
- L2: 0 or 0.001
- Loss: `ce_composition` or `full`
- Support: 2,069 FASTA-resolved spectra

The stored spectral-library predictions were not produced by the evaluated ms9
checkpoint. The valid baseline is therefore the explicit ms9 zero-adapter
control, not the stored prediction column:

| Arm | Score >=0.9 | FASTA-mapped | Map rate |
|---|---:|---:|---:|
| Stored, different-model baseline | 2,461 | 2,092 | 85.01% |
| ms9 zero-adapter control | 3,022 | 2,365 | 78.26% |

Strong vector adaptation increased absolute mapped predictions without raising
the mapped fraction. The strongest configurations produced approximately
2,479-2,493 mapped predictions, a gain of 114-128 over the valid control, or up
to about 5.4%. This was proteome consistency rather than direct identification
evidence and motivated the DIA-confirmed batch experiment.

## Eight-condition production comparison

Artifact root:

`/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/production_3arm/`

The three arms were:

- `baseline`: immutable current-checkpoint zero-adapter predictions
- `config_00`: LR 0.01, one support epoch, L2 0.001, `ce_composition`
- `config_02`: LR 0.01, five support epochs, L2 0.001, `ce_composition`

One adapter was fitted across all eight conditions for each adapted arm. Support
batches were balanced so every injection had equal weight. Each fitted adapter
was then shared across the eight corresponding inference outputs.

Fair-union DIA-NN results across all eight conditions:

| Arm | Predicted | Confirmed | Confirmed in >=2 replicates | Confirmation rate | Net gain |
|---|---:|---:|---:|---:|---:|
| Baseline | 39,549 | 28,994 | 27,672 | 73.31% | - |
| `config_00` | 40,792 | 30,061 | 28,668 | 73.69% | +1,067 |
| `config_02` | 41,031 | 30,179 | 28,771 | 73.55% | +1,185 |

The five-epoch adapter was the stronger production arm. It introduced 2,435
confirmed peptides while losing 1,250 baseline-confirmed peptides, yielding the
net gain of 1,185.

Primary receipts:

- `production_3arm/README.md`
- `production_3arm/baseline/provenance.json`
- `production_3arm/config_00/metrics.json`
- `production_3arm/config_02/metrics.json`
- `production_3arm/dia_union/membership.csv`
- `production_3arm/dia_union/pooled_config_results.csv`
- `production_3arm/dia_union/all_condition_results.csv`

## Support and trajectory tuning v2

Artifact root:

`/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/tuning_v2/`

The screen used held-out conditions C12, C9, C8, and D2. It contained 31 unique
TTO configurations plus the baseline, or 124 held-out TTO tasks:

- Support score thresholds: 0.70, 0.75, 0.80, 0.85, 0.90, and 0.95
- Maximum spectra per reference peptide: 3 or 5
- Learning rates: 0.005 and 0.01
- L2 coefficients: 0.001 and 0.003
- Balanced support epochs: 2, 3, 5, 8, and 10
- Fixed loss: `ce_composition`
- Fixed batch size: 64
- Fixed seed: 0
- Fixed gradient clipping: 1.0
- Original raw prediction scores retained as confidence weights

Best support-cap arm per threshold, ranked by absolute DIA confirmations:

| Support cutoff | Cap | Confirmed | Gain | Confirmed in >=2 replicates | >=2 gain | Confirmation rate |
|---:|---:|---:|---:|---:|---:|---:|
| Baseline | - | 17,948 | - | 17,203 | - | 74.33% |
| 0.70 | 5 | 18,572 | +624 | 17,772 | +569 | 73.91% |
| 0.75 | 5 | 18,629 | +681 | 17,816 | +613 | 74.08% |
| 0.80 | 3 | 18,665 | +717 | 17,853 | +650 | 74.38% |
| 0.85 | 5 | 18,721 | +773 | 17,904 | +701 | 74.68% |
| 0.90 | 5 | 18,717 | +769 | 17,895 | +692 | 74.66% |
| 0.95 | 3 | 18,724 | +776 | 17,891 | +688 | 74.07% |

Lowering the support threshold to 0.70 remained better than no TTO, but was
worse than the 0.85-0.90 plateau. At cap 5 and five epochs, 0.70 produced 145
fewer confirmations, 123 fewer replicate-supported confirmations, and a 0.76
percentage-point lower confirmation rate than 0.90.

The overall winning configuration was
`trajectory_lr010_l2001_e8`:

- Support score >=0.90
- Cap 5
- Learning rate 0.01
- L2 0.001
- Eight balanced support epochs
- 25,105 predicted condition-peptides
- 18,736 DIA-confirmed, +788 or +4.39% over baseline
- 17,905 confirmed in at least two replicates, +702 or +4.08%
- 74.63% confirmation rate versus 74.33% at baseline
- 3,418 predictions introduced
- 1,577 introduced predictions confirmed
- 789 baseline-confirmed predictions lost

Condition-level net confirmation gains for the winner were:

| Condition | Confirmed gain | >=2-replicate gain |
|---|---:|---:|
| C12 | +109 | +73 |
| C9 | +26 | +27 |
| C8 | +321 | +295 |
| D2 | +332 | +307 |

Five, eight, and ten epochs produced 18,717, 18,736, and 18,733 confirmations,
respectively. The vector adapter had therefore effectively saturated by eight
epochs. L2 0.003 consistently reduced absolute confirmations.

Primary receipts:

- `tuning_v2/README.md`
- `tuning_v2/grid.csv`
- `tuning_v2/support_cache_t070_c5/`
- `tuning_v2/folds/`
- `tuning_v2/dia_union/membership.csv`
- `tuning_v2/dia_union/pooled_config_results.csv`
- `tuning_v2/dia_union/all_condition_results.csv`
- `tuning_v2/slurm/`

## Support quality and bag resolution

The broad score-0.70, cap-5 cache contained:

- 503,575 query rows
- Anchor patterns on all 503,575 queries
- 2,389 uniquely resolved anchor-bag matches
- 45,859 selected support spectra
- 40,404 resolved reference peptides

Anchor bags were resolved through the shared FASTA matcher. Ambiguous reference
or transformation explanations were excluded from TTO support; repeated
occurrences of one explanation across proteins remained valid.

There was no numerical PIF or sequence-coverage filter in the completed sweep.
For cap 5, lowering the score threshold from 0.90 to 0.70 added 6,515 support
spectra. Of these added spectra, 4,209, or 64.6%, had PIF below 0.05. This is a
plausible explanation for why the 0.70 arm underperformed the cleaner support
plateau.

The token cross-entropy loss applies raw confidence per example. The composition
auxiliary loss is currently reduced across the batch before being scaled by the
batch mean confidence. Individual confidence weights are therefore not fully
preserved inside the composition component, which has configured weight 0.2.
This should be corrected independently of adapter-capacity experiments.

## SLURM receipts for tuning v2

All jobs completed with exit code 0:

| Job | Purpose | Result |
|---|---|---|
| 5289975 | Broad support cache | Completed in 1:26:40 |
| 5289978 | 124-task TTO screen, array cap reduced to 16 without cancellation | All completed |
| 5290001 | Fair union | Completed in 0:00:58 |
| 5290002 | Spectral library generation | Completed in 0:36:46 |
| 5290005_0 | DIA-NN C12 | Completed in 0:35:42 |
| 5290005_1 | DIA-NN C9 | Completed in 0:46:22 |
| 5290005_2 | DIA-NN C8 | Completed in 1:05:35 |
| 5290005_3 | DIA-NN D2 | Completed in 0:55:59 |
| 5290010_0-3 | Per-condition analyses | Completed in 22-23 seconds each |
| 5290015 | Final aggregate | Completed in 0:00:13 |

## Current adapter behavior

The current `RunAdapter` contains only 1,024 trainable values for the deployed
512-wide model: one additive encoder spectrum-token vector and one additive
decoder precursor-token vector. These constant, run-wide shifts cannot directly
change peak-specific projections or layer-wise attention.

The winning adapter nevertheless changed about 74.2% of top predictions. Its
mean held-out encoder and decoder vector norms were approximately 30.8 and 22.5.
The combination of broad prediction churn, 1,577 introduced confirmations, and
789 lost baseline confirmations shows that the adapter is strong but blunt.


## Full-model fine-tuning pilot

The direct checkpoint fine-tuning implementation is developed on
`feat/tto-full-finetune`; the former unused `feat/tto-lora` branch and
worktree were renamed before implementation. No file under
`alphanovo/model/` is changed by this pilot.

The fixed screen uses the existing `support_cache_t070_c5`, filtered to score
at least 0.90 and cap 5 with no PIF filter. It contains 18 arms from three paired
Muon/AdamW rates, three exact optimizer-update budgets, and two losses. Held-out
conditions C12, C9, C8, and D2 produce 72 tasks. The fair union also contains
the zero-adapter baseline and `trajectory_lr010_l2001_e8`.

Repository experiment definitions are under
`experiments/tto/full_finetune_v1/`. External artifacts and SLURM receipts use:

`/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/`

Promotion requires both more than 18,736 total confirmations and at least
17,905 confirmations in two or more replicates. Until the GPU smoke and fair
union complete, no production configuration is selected and no production
model state is written.
