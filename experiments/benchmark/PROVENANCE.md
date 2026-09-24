# Benchmark run provenance

Historical execution notes and current evidence requirements for models in `config/models.yaml`.
Paths and intended configurations below are provenance metadata, not proof of which bytes executed.

Suite root (`$BENCH`): `/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/`
Predictions `$BENCH/predictions/<Model>/<cell>/<species>.<ext>`, metrics `$BENCH/metrics/`, logs `$BENCH/logs/`.
Cells: `five_deleaked`, `five_leaked`, and `nine_species`.

## Publication trust and supported claims

Descriptive run metadata, scientific checks, training independence, calibration/selection
exposure, and biological validation are separate claims. Metadata do not authenticate file
contents or runtime dependencies; passing scientific checks never certifies the other claims.
Missing lineage evidence is **unverified**, not evidence of absence of exposure.

The current registered AlphaNovo checkpoint is
`/fs/pool/pool-mann-projects/Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt`.
The historical executed audit recorded SHA-256
`72c0a11c7212a254e87ac7431b9232346b1ec730dfa34014a1b68b71fba616e0`
in `outputs/full_benchmark_audit.LbdwUk/checkpoint_metadata.json`. Its checkpoint metadata contains
`ModelCheckpoint` monitoring `val/pep_recall` and a best-checkpoint path ending
`model-epoch07-step057264-peprecall0.5681.ckpt`. These are evidence of validation-based selection,
not a complete account of what was seen. The checkpoint directory contains no companion training
lineage manifest. Corpus-build and historical training-sequence lists elsewhere do not prove which
examples, initial weights, or augmentations produced these particular checkpoint bytes.

Required external prerequisites for a held-out claim are checkpoint-linked training and validation
spectrum/peptide manifests; initialization/pretraining lineage; augmentation source identities; the
complete checkpoint-promotion/selection history; and an overlap audit against the evaluated cohort.
The original `/dais/u/mleb/...` training paths recorded in the checkpoint are not reconstructed by
editing today's registry. Until those records are recovered and audited, held-out independence,
including the construction-time PXD006939 holdout claim for this checkpoint, remains unverified.
Historical five-species checkpoint comparisons also exposed that cohort to model promotion.

Thresholds selected against the same reference labels used to report recall are **retrospectively
calibrated empirical operating points**, not prospective FDR guarantees on unseen samples.
Bootstrap uncertainty conditional on this calibration does not remove selection exposure.
Binding-predictor agreement is computational plausibility, not measured binding or biological
validation. Re-searching the same spectra against a FASTA augmented from their own predictions is
same-spectrum search consistency, not independent sequence confirmation.

### Scientific validation and publication

Inference runners execute native commands directly. They do not create inference execution
receipts or run-manifest graphs, and scoring does not require them. Keep ordinary command logs,
model/checkpoint configuration, input/output paths and figure producer maps. Historical
execution receipts are not inputs to current scoring or publication.

`experiments.benchmark.artifacts` provides filesystem helpers and descriptive path/size and
source-root/revision metadata. Neither is a content identity. There is no recursive file/runtime
hashing, digest database, stat/mtime authentication substitute, or execution-record wrapper.
File changes at an existing path are not automatically detected; regenerate affected products
and caches explicitly.

Metrics reuse checks model/cell association and prediction interpretation, not equality of
entire model-registry entries. Inclusion tier, environment names and other execution-only
metadata do not invalidate saved scores. Scoring adapters, prediction columns and saved
AlphaNovo alphabet selection remain compatibility constraints. Absolute-path requirements,
native cache checks and downstream checkpoint-availability checks remain in force.

`validate_publication_cell(model, cell, pred_dir, metrics_csv=None)` checks scientific input
coverage, declared model capabilities, native-method limitations and scoring contracts.
Independent HLA input inventories and saved alphabets remain required: prediction presence
does not establish that every reference spectrum was supplied to a model.

```bash
uv run python -m experiments.benchmark.validate_cells --model AlphaNovo --cell five_deleaked \
  --prediction-dir /path/to/fresh/predictions --metrics-csv /path/to/rescored.csv
```

`--require-held-out` fails explicitly while lineage is unverified. Passing publication checks
does not establish which historical checkpoint or source bytes produced an existing file.

Invoke figure producers directly. Publication retains a producer map and regeneration commands
with required input paths, but writes no per-file generation receipts. Commands must succeed and
required outputs must exist before downstream phases accept them. Scientific reference/cohort,
denominator, exclusion, native-alphabet and artifact-content checks remain in force.

Historical derived/subset predictions remain labelled as derived rather than fresh native
inference. No current workflow retroactively certifies historical execution.

### Fresh repair campaigns

`experiments.benchmark.repair_campaign` freezes the current tracked and untracked source
into a private Git snapshot, stages immutable input copies, exports all HLA HDF spectra
(not only search-matched spectra), and records exact native commands before submission.
The original class-I and class-II run lists define the opportunity cohorts; never infer
these lists from successful prediction files. The staged registries are selected with
`BENCHMARK_CONFIG_ROOT`, including for scoring and publication.

Run the following from the repository root, with a new campaign directory:

```bash
B=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
I=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
SESSION=$(date -u +%Y%m%dT%H%M%SZ)
C="$B/repair_campaigns/$SESSION"
LEDGER="$B/repair_campaigns/${SESSION}_ledger.json"
: "${RNOVA_RUNTIME:?Select a separately prepared RNoVA environment}"
: "${REFINENOVO_IMPUTER_MANIFEST:?Select a sealed native imputer manifest}"
uv run --no-sync python -m experiments.benchmark.repair_campaign freeze-source \
  --campaign "$C" --rnova-runtime "$RNOVA_RUNTIME"
cd "$C/source"
uv run --no-sync python -m experiments.benchmark.repair_campaign stage \
  --campaign "$C" --ledger "$LEDGER" \
  --hla1-runs "$I/pxd6939_hla1_bench/shared_rawbases.txt" \
  --hla2-runs "$I/external_bench/pxd6939/shared_rawbases.txt" \
  --hla1-gt "$I/pxd6939_hla1_bench/pxd6939_hla1_gt.parquet" \
  --hla2-gt "$I/pxd6939_bench/pxd6939_gt.parquet" \
  --hla1-hdf "$I/pxd6939_hla1_bench/hdf" \
  --hla2-hdf "$I/pxd6939_bench/hdf"
uv run --no-sync python -m experiments.benchmark.repair_campaign plan \
  --campaign "$C" --name smoke --smoke \
  --refinenovo-imputer "$REFINENOVO_IMPUTER_MANIFEST"
uv run --no-sync python -m experiments.benchmark.repair_campaign submit \
  --plan "$C/waves/smoke/plan.json"
uv run --no-sync python -m experiments.benchmark.repair_campaign status --ledger "$LEDGER"
```

Keep the same ledger for every campaign in a session. The stock `submit` command is
conservative: one held array, recorded before release, one GPU per task, and at most
four concurrent tasks. It rejects another live campaign array.

An explicitly authorized partition migration may use separate recorded arrays without
changing the immutable plans or native producer. Hold only pending, never-started
elements; verify scheduler accounting and absence of execution footprints, then cancel
those elements with `scancel --state=PENDING`. Preserve the original ledger mapping and
record the replacement array's exact mapping before release. Never cancel running jobs
or treat a started/failed task as an unstarted migration.

Current routing uses full H100 allocations on `p.hpcl91` and authorized `p.hpcl94g`
capacity, plus L40S allocations on `p.hpcl93`. Every allocation and probe excludes
the entire `hpcl9403` node. The explicit authorization effective 2026-09-17 at
22:00 Europe/Berlin removed the earlier reserved-card floor on `p.hpcl93`; it does
not remove the requirement for capped arrays, measured resource sizing, or ledger
registration before release. Use compatible available hardware without an artificial
four-task limit. Runtime-specific Helix jobs remain on L40S. HLA InstaNovo workloads
whose measured VRAM exceeds 16 GiB cannot use the RTX5000 cards on `p.hpcl8` or the
10/20-GiB MIG slices on `hpcl9101`; do not change native decoding settings to fit them.
Pending jobs may gain compatible partition eligibility without resubmission; record
those scheduler changes. Release only controller-owned holds, preserving manual
holds and real model-verification prerequisites.
Record hardware/runtime probes, actual scheduler commands and migration evidence beside
the shared ledger. Monitor GPU utilization, process VRAM, CPU consumption and native
throughput across every active array. Input staging is CPU-only and must finish;
interruption leaves an incomplete campaign, not reusable inference evidence.
Do not modify frozen campaign artifacts or retrospectively label incomplete outputs as completed runs.

Staging, native control, and postprocessing may use separate immutable source snapshots.
After a controller repair, freeze the current worktree under `$C/controllers/native` and
run `plan`/`submit` from its `source` directory. The planner binds both that controller
and the original staging snapshot; do not rewrite the latter or restage unchanged data.
Similarly, freeze the final postprocessing producer under `$C/controllers/products`.

Prepare RefineNovo's imputer with the activated CTC interpreter using
`python -B -m experiments.benchmark.refinenovo_native prepare --source-dir SOURCE
--build-dir NEW_BUILD --artifact-dir NEW_ARTIFACT`. `SOURCE` is the author's
`imputer-pytorch/torch_imputer` directory. The build and artifact directories must
not exist; the latter receives a copied, read-only library and `manifest.json`.
Pass that manifest through `plan --refinenovo-imputer`; inference loads the prepared
read-only library directly, never through a shared JIT cache. The native adapter
targets CTC's Python 3.10 independently of project-only imports. The manifest identifies
the library and its supported architectures; historical source and compiler/environment
metadata are not generated or required. Read-only artifact/layout protections remain;
the manifest does not authenticate the library.

Generate native knapsack caches with an explicitly selected producer and retain their
parameters, array paths and generation records. Use a frozen producer source for a durable
campaign record. Do not rewrite an earlier generation to claim it used a changed producer.
Changing cache inputs, native parameters or generation code requires an explicit fresh cache;
lightweight records cannot detect same-path content changes or decide that a cache is current.
Retain original generations and failed attempts, and declare any successor selection before
execution. Historical verifier-equivalence transactions and digest inventories below describe
the old campaign machinery, not prerequisites of the current plain-record workflow.

The tracked AlphaNovo runner exports predictions with `inference.compute_metrics=false`.
Native generation is independent of reference scoring: raw HLA inputs have no peptide
reference, and the checkpoint's historical metric implementation cannot evaluate them.
Benchmark scoring uses the saved prediction CSV, saved alphabet and explicit
HDF/reference contract in the current scorer, never a native metrics sidecar.

Native and product subprocesses receive a short, live Linux procfs descriptor alias
for their private temporary directory. This avoids Unix-socket path limits in
multiprocessing without putting temporary files outside the campaign, disabling
workers, or changing native decoding. Runtime records retain both the physical
directory and the process-lifetime alias; the alias itself is not a durable input.
Product workers compare `TMPDIR`, `TMP` and `TEMP` by their resolved canonical
directory, so the live socket-safe alias is accepted only when it points to the
planned private directory. Other planned environment values still require exact
matches, and a foreign temporary directory still fails the gate. This is alias
equivalence, not permission to redirect worker state or weaken provenance checks.

After the smoke tasks succeed, plan `benchmark-full` with `--scope benchmark` and
`hla-full` with `--scope hla`, supplying the explicit native artifacts above. Before
submitting full inference, declare an explicit immutable selection:

```bash
S="$C/native_selections/initial.json"
uv run --offline --no-sync python -m experiments.benchmark.repair_products declare-native \
  --campaign "$C" --selection-output "$S"
```

For a controller repair, create fresh full plans for the affected model/group
combinations. Declare a new selection with `--selection-output "$S_NEXT"`,
`--predecessor "$S"`, and repeatable `--replacement-plan` options before any
replacement starts. Preserve the predecessor and its products unchanged. Partial
model/group replacement, changed cohorts/checkpoints/decoding settings, or an existing
replacement execution footprint is rejected. Native cache replacement must preserve the
selected scientific parameters; a plain path/size record is not proof of byte equality.
Pass the chosen file through `repair_campaign submit --native-selection "$S_NEXT"`;
submission and dispatch record it in the ledger and start records.
Retained tasks remain associated with their original declaration in the predecessor
chain. Missing replacement output never selects an older successful output instead;
superseded outcomes remain explicit evidence.

Submit through the same session gate. Failed tasks are not automatically retried.
Preserve their logs and raw outputs; do not turn failures into zero-valued performance
estimates. `experiments.benchmark.repair_products` consumes the declared native selection
and derives exact per-cell scoring paths. Its `plan` command requires the original PTM
cell root and explicit reference-only filtered HLA parquets, each restricted to the
declared run cohort and containing exact unchanged rows from its original reference.
Retain the subset producer, command, and input identities alongside those parquets.
These filters do not certify checkpoint training independence.

The schema-8 product plan records an explicit native selection and a fresh `--product-root` within
the campaign. Each generation has independent configs, scoring outputs, caches, phase
markers and publication records; an old generation is never rewritten to consume a
successor. `HLA_CAMPAIGN_CONFIG` selects that generation's `config/hla_config.json`.
The plan records its producer source, selection, native plans, selected registries,
reference inputs and licensed binding runtimes. Prediction associations cover every selected
task before inference finishes. Inventory requires successful completed task status and output
availability, checks associations, and creates individual prediction aliases rather than writable
aliases of native output directories. Missing selected predictions block publication; selected
replacements never fall back to
superseded predictions. An explicit `--native-limitations` manifest may admit only declared
RNoVA PTM-discovery failures with the selected task/input association, terminal status, native
logs and insufficient empirical n-gram evidence. Infrastructure failures, partial outputs and
unlisted failures still block publication, and admitted limitations remain unavailable rather
than becoming zero-valued metrics. These checks do not authenticate file contents.
Current limitation records use policy `scientific_native_method_limitations` and disposition
`native_method_limitation`. Historical `authenticated_*` labels are not a current schema.
A fresh lightweight limitation declaration may reference existing native plans, tasks,
status/log/input paths and observed scientific counts; metadata/schema refresh alone does not
require new inference. Preserve historical declarations without retroactively certifying old outputs.

Augmented-database search producers and record readers have been archived and removed
from the active source tree. Product planning, execution, publication, and reproduction
do not require an augmented FASTA directory or search results. Preserve completed FASTAs
and their historical audit evidence without treating them as current product prerequisites.
PXD006939 de novo evaluation, reference-backbone recall, binding and motifs remain in scope,
with their native, mass, cohort, metric and denominator gates unchanged. Standalone
FASTA-derived confidence-yield producers were removed with the augmented-search workflow;
completed companion CSVs remain historical artifacts, not current regeneration targets.
The shared `alphanovo/cli/extend_fasta.py` CLI is outside this benchmark's scope;
FASTA-export behavior follows `main`, without a benchmark-specific peptide-validity filter.

Run the product commands below from the separately frozen product source:

```bash
P="$C/product_generations/new-publication-generation"
: "${NATIVE_LIMITATIONS_MANIFEST:?Select the current plain scientific limitation declaration}"
L="$NATIVE_LIMITATIONS_MANIFEST"
uv run --offline --no-sync python -m experiments.benchmark.repair_products plan \
  --campaign "$C" --native-selection "$S" --native-limitations "$L" \
  --product-root "$P" --ptm-cell-root "$B/curated/ptm_holdout_v083_full" \
  --hla1-reference "$HLA1_FILTERED_REFERENCE" \
  --hla2-reference "$HLA2_FILTERED_REFERENCE" \
  --replicates 5000 --seed 42 --workers 8
uv run --offline --no-sync python -m experiments.benchmark.repair_products run \
  --product-root "$P" --phase inventory
uv run --offline --no-sync python -m experiments.benchmark.repair_products run \
  --product-root "$P" --phase all
```

Set `S` to the chosen declaration (the successor after a repair) and `L` to its associated
limitation manifest; a predecessor's declaration does not authorize a successor.
Set the two reference variables to the explicitly materialized cohort-subset files.
`P` must be a fresh, separately addressed product directory; retain all earlier plans
and phase evidence.
Phases retain producer commands, dependency identities, package versions, and logs.
They rescore fresh native predictions, rebuild backbone-cluster uncertainty, rerun HLA
evaluation and binding/motif producers, generate panels at both the primary
PTM display floor (`min200`, at least 200 PSMs) and the complete built-strata floor
(`min3`, at least 3 PSMs), and enforce the publication
gate. Missing native tasks and infrastructure failures block publication. Registered
capability exclusions and declared scientific native-method limitations remain
explicit. Figure 2 is rendered with the same `fig2.pdf` and `fig2.png` names under
the explicitly approved campaign-specific `validation_holdout/<campaign-name>/`
directory. The canonical `figure_data/benchmark/fig2.*` files and historical
search-yield companion CSVs remain byte-identical.

Catalog panels, motif panels, and their CSV/JSON companions are additionally published
under `figure_data/benchmark/repair_campaigns/<campaign-name>/<product-root-relative-to-campaign>/`,
preserving their `panels/` and `motifs/` directory structure. The producer map links published
paths to staged artifacts, commands and required inputs; no per-file generation record is created.

The shared `producer_map.json` records every artifact's producer, exact commands,
environment, required input identities, and fixed Figure 2 regeneration command.
This is a linked reproduction bundle: large inputs and licensed runtimes remain at
their recorded paths; an image-only download is not self-contained. From the same
frozen postprocessing source and environment, regenerate the catalog and motifs into
a fresh directory with:

```bash
PUBLISHED_FIGURES="/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/repair_campaigns/$(basename "$C")/${P#"$C"/}"
uv run --offline --no-sync python -m experiments.benchmark.repair_products reproduce \
  --bundle "$PUBLISHED_FIGURES/producer_map.json" \
  --out-dir "$P/reproduction"
```

Reproduction loads the published bundle before executing its recorded renderers, restores
the selected native scoring context and checks the output contract. Keep the product checkout,
selected configs, native inputs and source snapshots at their recorded paths. Reproduction does
not authenticate their contents, rerun inference or searches, change scientific claims, or create
an alternate Figure 2.

### Historical terminal evidence and separate pooled sensitivity (2026-09-19)

This section preserves the campaign's pre-removal history, including the then-active hash
verifier, receipt terminology, pending gates and declared successor paths. Its authentication
and verifier-equivalence requirements are historical, not instructions for the current
receipt-free workflow, and no frozen campaign artifact was rewritten by this cutover.
The scientific selection, unavailable-result and cohort boundaries remain applicable.

For that campaign,
`C=$BENCH/repair_campaigns/repair_20260916T221101Z_full`, the selected primary
postprocessing destination is `P=$C/product_generations/editable-count-publication`,
with producer `C/controllers/editable_count_products/source`. It retains
`C/native_selections/hla-identity-cache-recovery.json`; no additional native inference
is required. The predecessor `identity-cache-publication` is retired after its scorer
attempted to open dangling aliases for authenticated unavailable RNoVA predictions.
Scoring, export and coverage now discover regular files, including valid symlinks.
The unavailable strata remain in the reference inventory and cannot count as complete
coverage. Earlier generations remain preserved, not published repaired results.

The predecessor's HLA phase also failed after a test invoked a nested
`uv run --frozen`, which synchronized the receipt-bound editable installation.
`--frozen` freezes dependency resolution, not installation state. Execution wrappers
now export `UV_NO_SYNC=1`; scoring and PSM export use the current Python interpreter
instead of starting another dependency manager. An isolated real-uv regression
exercises the installation boundary without touching the production environment.
The [exact-byte restoration proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/exact_runtime_metadata_restoration_proof.json)
binds the preserved changed metadata, recovery declaration and restored original
`RECORD`, `WHEEL` and `uv_cache.json` identities. No native receipt was rewritten.
Completed original controls remain required; failed shards are rerun in fresh
destinations after restoration. The successor still requires fresh full validation.

The subsequent `available-native-publication` generation completed planning but was
retired before publication when an emitted-file smoke check found outlined sample-count
labels. The shared `count_backdrop` producer now uses a small white text background
instead of path effects, preserving contrast and editable glyphs in PDF/SVG.
The [rendering proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/editable_count_rendering_proof.json)
retains before/after vector and raster outputs and the failing original-renderer
regression. This verifies the count-label boundary, not the final figure family:
published files still require measured artwork and visual acceptance.
The rendering node resolves the existing non-vendored user Fontconfig installation
of Arimo. That installation scope is explicitly approved; see the
[font-policy verification](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/compute-font-availability/policy-verification.json).
No font files or system configuration were changed, and fallback remains forbidden.

The [selected native terminal proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/selected_native_terminal.json)
is the pre-verifier-cutover snapshot: 2,096 completed tasks and four authenticated
scientific RNoVA PTM limitations among 2,100 selected executions. It does not certify
current receipt validity. The subsequent cache audit found live worktree producer
dependencies in 140 InstaNovo/InstaNovo+ HLA runs. Their authorized replacements
were declared before execution, with unchanged scientific inputs, checkpoints,
decoding settings and byte-identical native cache arrays from a frozen producer.
The [recovery declaration proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/identity_cache_recovery_declaration.json)
binds this exact scope and the 1,960 unchanged execution references. The replacement
HLA runs have all completed with fresh receipts, as recorded by the
[completion proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/hla_recovery_completed.json).
The [final-validator coverage proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/final_validator_selected_cohort.json)
records successful validation of all 2,096 available successor receipts under the
`transaction_optimized_identity_collection` verifier. The retired generation's
[completed inventory](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/product_generations/identity-cache-publication/inventory.json)
contains exactly 2,100 selected executions: 2,096 available and the same four declared
RNoVA limitations. That inventory does not certify its failed scoring phase or the new
product generation. The successor plan is complete, with frozen source revision
`2c1197c89395495a674774a944206945ba0b320f`. All 26 final-source control transactions
have validated their 2,096 declared receipts; the
[completion proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/editable_count_final_controls_complete.json)
and the [fresh inventory completion proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/editable_count_inventory_complete.json)
confirm 2,096 available receipts and the same four authenticated native limitations.
The [complete-cohort comparison](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/full_verifier_equivalence_v4.json)
reports `exact_resolved_payload_equivalence` for every available receipt. The
[current complete-cohort declaration](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/full_equivalence_declaration_v4.json)
retains every original-verifier control and binds 110 original transactions against
26 final-source transactions, covering each available receipt exactly once per side.
Completed original records were preserved; metadata-only failures were re-executed
against their unchanged original cohorts. Earlier optimized controls are historical
diagnostics, not substitutes for this final gate.
Recorded timings use different transaction partitioning and concurrent/warm filesystem
conditions; they are observations, not controlled speedup estimates.
Product jobs and scheduler transitions belong in `P/submissions.json`. The
[final gate/publication declaration](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/editable_count_final_gate_and_publication_submissions.json)
requires full equivalence and the normal primary publication gate, then exercises
the real normal CLI and its `--require-held-out` rejection before either primary or
pooled publication. Those product and publication gates have not yet passed.

The editable-count generation subsequently failed in its final coverage aggregation:
`build_coverage_records` resolved a configured prediction directory before checking
whether the model applied to that cell. Its
[failure record](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/editable_count_coverage_failure.json)
preserves the frozen plan and logs; its pending publication descendants were cancelled.
The repair moves that lookup after the existing applicability check and still rejects
missing configuration for an applicable pair. The
[real selected-cohort smoke](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/actual_selected_coverage_smoke.json)
observed 47 complete pairs, eight not-applicable pairs, and only the declared
71-of-75 RNoVA PTM pair as partial. This is coverage evidence, not publication acceptance.
Scoring fingerprints include the aggregation module, so recovery requires a fresh
frozen product generation rather than rewriting the failed generation's receipts.
The verifier itself is unchanged; the accepted full-cohort comparison is preserved,
not rerun or replaced.

That successor completed fresh inventory, scoring, HLA evaluation and the registered
5,000-replicate bootstrap, then stopped before publication when NetMHCIIpan omitted two
`DRB1*04:04` ground-truth peptides containing selenocysteine (`U`). The strict row
completeness check rejected the class-II binding table rather than shrinking it; see the
[binding failure record](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/applicability_binding_failure.json).
NetMHCIIpan receives only its canonical residue alphabet in the repair. Unsupported
peptides remain explicit rows with missing rank/core, `unsupported_residue` status and
the exact residue reason; motif accounting labels them unscored rather than nonbinders.
The [real predictor smoke](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/unsupported_residue_real_smoke_proof.json)
retains all 580,370 unique allele/set/peptide rows: 580,368 scored rows and exactly the
two affected ground-truth peptides as explicit unscored rows. Because binding and motif
producers changed, publication still requires a fresh frozen successor generation.

The next frozen attempt confirmed that its remaining HLA and bootstrap coordinators
used approximately one core each. At the user's request it was cancelled before
publication and retained as diagnostic evidence; see the
[cancellation record](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/serial_product_chain_cancellation.json).
The replacement uses bounded process workers for disjoint HLA model/reference
evaluations and spectrum-bootstrap groups, and bounded per-allele binding commands.
One parent still owns each deterministic aggregate, phase marker and generation
receipt. The [parallel repair proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/parallel_product_repair_verification.json)
binds 1,427 benchmark tests, 64 HLA tests, static checks and real two-worker HLA,
bootstrap and command executions. Native receipt validation is unchanged and remains
mandatory in every phase. A new frozen generation is still required; partial products
from the cancelled run are not adopted.

Monodelphis is now reserved for validation and is excluded from every benchmark/test
metric, aggregate, bootstrap, panel and publication receipt. The active product cutover
retains its native predictions privately with an explicit `validation_only` role, but
creates no scoring input or prediction aliases for them. Both leaked and deleaked
cross-species test views contain Chromera, N. crassa, Oryzias and Phaeodactylum only.
The deleaked denominator is 73,884 spectra; its pooled non-tryptic group is Chromera
plus Oryzias (38,706 spectra). The leaked MGF opportunity count is 261,573, while its
existing HDF-aligned scoring denominator is 258,743; those distinct denominator
semantics remain explicit. Panels and publication for the superseded five-species
product were cancelled before execution in the
[publication-boundary record](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/monodelphis_publication_boundary.json).
Historical five-species source construction, native executions and exact counts below
remain provenance records, not current test results.

The first four-species product completed its computational phases, but an emitted-file
inspection rejected publication before any copy or Figure 2 render. Across 557 panel
pairs it found 22,422 painted 0.17 pt strokes inherited from alphapepttools' independent
style snapshot, 61 explicitly oversized strokes, 23 under-filled canvases, two clipped
PTM captions and three implicit 8.4 pt figure titles. Those are artwork failures, not
scientific-result changes; the failed panel generation remains preserved as diagnostic
evidence and is not publishable.

The shared figure wrapper now binds alphapepttools to the manuscript stroke settings,
the generic exporters fail on out-of-band strokes, emphasized lines use the 1 pt
ceiling, and figure titles resolve numerically inside the 5--7 pt band. Standalone
regime panels compact their authored canvas without backend-specific tight cropping;
single-cell precision panels choose the smallest measured width preset that contains
their legend; and the PTM capability explanation wraps only when its rendered width
exceeds the page. The successor rendering must keep the completed computational product
at its original paths, validate it in its original frozen source context, and create
fresh panel, motif, Figure 2 and publication receipts from a new frozen rendering
source. Copying phase markers or rebasing path-bound metric, bootstrap or HLA receipts
would not authenticate the computation.




Receipt coverage alone does not certify the regenerated products. No superseded
prediction was reused. Independent discovery remains the primary PTM protocol
across all 75 materialized strata; the 58-stratum `min200` main display is not an
inference eligibility filter, and the `min3` supplement
retains the entire inventory.

The four unavailable primary RNoVA strata are `dileu4plex_t`, `dileu4plex_y`,
`dileu4plex_k` and `dimethyl_any_n_term`. Their longest retained mass-tag
sequences have lengths 4, 2, 5 and 5 respectively, below the native empirical
null's minimum n-gram length of six. The content-bound
[`native_method_limitations-v4.json`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/rnova-method-limitations/native_method_limitations-v4.json)
binds each exact input, selected task, terminal status and native logs. These
failures remain unavailable/`NaN`, not zero-valued performance. Infrastructure
failures, partial outputs and unlisted failures remain publication blockers.
This successor-bound manifest retains the same four limitation entries. Historical
missing-count inventories elsewhere in this document do not describe this cohort.

The fresh all-75 pooled run is a separate sensitivity at
`S=$C/pooled_rnova_sensitivity`. Its `pool_verification.json`,
`pin_verification.json`, `decode_verification.json`, `scatter_verification.json`
and `score_verification.json` record completed construction, native discovery,
raw stage-five decoding, scatter and scoring. One shared pin supplies 114,019
effective inputs, scattered to all 140,343 membership rows in 75 strata.
Deduplication preserves physical identity plus effective precursor mass and
charge; removing sequence annotations does not undo reference-defined cohort
construction or precursor hypotheses. See [the PTM protocol](ptm_fixed_vs_discovery.md#current-repair-campaign-evidence-2026-09-18)
for the linked stage evidence and exact primary limitation inventory.

The retired comparison plan is `S/comparisons/identity-cache-publication/plan.json`.
The declared successor comparison is `S/comparisons/editable-count-publication/plan.json`,
with its own `pooled_vs_primary.csv` and `.json` outputs. Comparison and the separately
labelled pooled publication/reproduction bundle remain pending. The publisher requires
the explicit successor `--comparison-plan`, not retired plans or output paths.
Pooled score completion does not imply comparison or publication completion.
Never select the better protocol per stratum, substitute pooled predictions for a
failed primary run, or fill missing primary metrics/differences with zeros.
The separate bundle must retain exact regeneration commands and required-input
identities. Generation receipts may bind authentic primary native receipts and
explicitly separate pooled native-cache/manifest evidence as inputs; they must
not manufacture fresh inference receipts for pre-existing pooled predictions.
This sensitivity does not mutate Figure 2 or add HLA search outputs to final figures.
Neither protocol publishes RNoVA final peptide-FDR or empirical-FDR metrics.
These records establish computational evidence only, not held-out independence,
prospective calibration or biological validation.

## Prediction chemistry and scoring

Competitor inference runs without reference-sequence annotation. A decoder's limited PTM
vocabulary restricts what it can predict, not which reference peptides are passed through its
tokenizer. The curated HDF still defines the spectrum denominator for every model.

`external_model_evals/peptide.py` parses saved predictions independently of AlphaNovo's training
vocabulary. It resolves numeric, parenthesized, named and UniMod tags using local modification
masses. Numeric annotations retain their stated finite mass rather than snapping to a nearby
named modification. Terminal pyro-Glu is represented as a replacement of the first
residue, so leading ammonia-loss notation and residue-attached notation score identically.
Multiple modifications on a residue contribute their combined mass rather than overwriting
one another.

`PreparedGroundTruth` holds the original annotation fields and spectrum identities, not
pre-tokenized targets. `prepare_file_pair` constructs a shared evaluation alphabet from both
reference annotations and prediction annotations, then encodes both sides. Stacked reference
modifications are summed at their declared site; unresolved or inconsistent reference chemistry
raises rather than disappearing as `<unk>`. The alphabet preserves the base token IDs and adds
reference-only and prediction-only masses. Metrics, per-spectrum correctness and bootstrap
statistics must use that same alphabet. Wide prediction exports
include both mass lists; appended token IDs are local to a prediction file, not neural-model
token IDs. Truly unresolvable predictions carry an emitted, non-special token with NaN mass.
They count as incorrect predictions with their original confidence; missing predictions remain
empty. The existing NOVOR tolerances and HDF target rows are unchanged.

AlphaNovo's saved prediction IDs are interpreted with the exact saved alphabet contract and
remapped into this evaluation alphabet. Its saved `truth` tokens are not the scoring reference:
the original HDF annotations are, with best-beam predictions aligned to every HDF spectrum.
An emitted native `<unk>` remains an unresolved error, not a removable formatting token. No
training vocabulary, inference output, reference row or NOVOR tolerance is changed by rescoring.

Scoring provenance records parser, adapter, metric and local named-mass-table producers.
A parsing or input change requires explicit rescoring and rebuilding of bootstrap caches
before aggregating or rendering publication results; records do not detect content changes.

`audit_tokenization.py` compares explicitly selected before/after source trees against the same
saved predictions and checks target-row identities, writing under repository `outputs/`.
Its `run-species` command handles one registered species; `aggregate` requires all species
and reports equal-weight species means. `audit_tokenization.sbatch` runs the species comparison
as a bounded CPU array. The audit does not replace the shared suite's published metrics or
figures. The historical initial audit exposed an asymmetric reference bug: Carbamyl was retained
in predictions but dropped from pre-tokenized references. Its initial "after" metrics are
diagnostic only, not corrected benchmark results.

`audit_scoring.py` is the symmetric follow-up. It scores AlphaNovo and all applicable competitors,
regenerates legacy arrays under the selected original scorer (including AlphaNovo), cross-checks
the original competitor point estimates, and independently reconstructs every reference mass row
from original annotations and local AlphaBase mass tables, bypassing the scoring tokenizer.
It rejects lost reference mass, different model denominators, changed native AlphaNovo prediction
mass, or disagreement between annotation-derived correctness and cached correctness. Current
source records contain root/revision, not file-content authentication. Scientific target-row/mass
identities are computed from decoded arrays, not by hashing input files. Changed rows retain HDF
and source indices; HDF row numbers must not be used directly as raw CSV row numbers.

The follow-up emits separate equal-species `macro_summary.csv` and spectrum-pooled
`pooled_summary.csv`; pooled recall at 5% empirical FDR uses one global confidence threshold.
Macro peptide-recall deltas also include paired within-species spectrum-bootstrap intervals;
these condition on the tested species and are not intervals over unseen species. The
`outputs/scoring_audit/model_tokenizers.md` artifact inventories inference vocabularies and output
formats separately from evaluation-parser capabilities. All audit outputs remain local until
an explicit publication refresh.

Alternative-sequence attribution from the entrapment workflow is not part of this chemical
normalization or the benchmark correctness criterion.

`nine_species` is the re-released nine-species benchmark (Wen & Noble, *Scientific Data* 11:1207,
2024, doi:10.1038/s41597-024-04068-4), which corrects the 2017 original by splitting at the species
level with peptide-level overlaps removed. It is the only nine-species benchmark this suite reports,
so no version suffix is carried; its artifacts were named `nine_v2_balanced` before 2026-08-07.

Retired on 2026-08-07, artifacts kept under `$BENCH` for audit and read by nothing:

- `nine_v1_leaked`, `nine_v1_deleaked` — the 2017 nine-species release. It places the same peptides
  in train and test, and under the model-aware exclusion union *zero* of its 2,239,078 accepted
  spectra survive in any species, so it cannot support a leakage-free claim.
- `nine_v2_deleaked` — its mask subtracts only AlphaNovo's own training peptides (capped-20 MetaPTM
  plus MassiveKB), leaving it de-leaked for this work and still leaked for every competitor trained
  on another corpus.
- `nine_v2_maximal_deleaked` — held off pending review: the model-aware union retains 5,908 of
  769,849 spectra, as few as 93 in a species, so its per-species intervals are very wide.

Generic path: `submit.py dispatch <Model>:<cell>` → `models/competitor_runner.py` →
`pixi run --manifest-path envs/pixi.toml -e <env> bash -lc '<run_cmd>'` (`--as-is` only where
`pixi_as_is: true`). See "Environment consolidation" below; before 2026-07-28 this was
`pixi run --manifest-path envs/<env>/pixi.toml bash -lc '<run_cmd>'` with no `-e`.

Every model-specific invocation is versioned in
`experiments/benchmark/model_runners/<model>/run.sh`; `models.yaml` delegates to
those scripts instead of embedding shell pipelines. Competitor scripts take
explicit input and output arguments plus a checkpoint where the upstream tool
selects one; RNoVA instead uses its environment-owned checkpoint pair recorded in its
runtime manifest. PiPrimeNovo and RefineNovo additionally
run in task-local temporary working directories because their upstream code
writes fixed output names in the current directory.

## Historical status inventory (pre-repair, July–September 2026)

This table and the dated execution inventories below preserve historical observations,
including any recorded hashes; those hashes are not active workflow prerequisites.
Their missing predictions, record gaps and execution counts are not current campaign status.
The [historical terminal evidence](#historical-terminal-evidence-and-separate-pooled-sensitivity-2026-09-19)
records later campaign observations; use the active workflow above for current requirements.

| Model | Tier | Env (py) | Ckpt | Ran | Caveat |
|---|---|---|---|---|---|
| AlphaNovo | 1 | none, uv core (3.13) | ✓ | 5/5 cells | aggregates regenerated Jul 10, 11 d after predictions |
| Casanovo | 1 | casanovo (3.11) | ✓ | 5/5 | reruns fail on `FileExistsError`; `comp_*` logs are failed retries |
| InstaNovo | 1 | instanovo (3.11) | ✓ | 5/5 | completed via 48 h per-species array, not the 6 h fanout |
| InstaNovo+ | 1 | instanovo (3.11) | ✓ | 5/5 | Bacillus needed 256G/48 h reruns |
| PiPrimeNovo | 2 | ctc (3.10) — **bypassed** | ✓ | 5/5 | ran from a prebuilt venv + sibling clone; **beam=5, not 40** |
| AdaNovo | 2 | adanovo (3.10) | ✓ | 5/5 | memory escalated 64→128→192→256G |
| PiHelixNovo | 2 | helixnovo (3.8.16) | ✓ | 5/5 | **converter drops first spectrum of every file**; not scored |
| PiHelixNovo2 | 2 | adanovo `--as-is` (3.10) | ✓ | 3/5 | **`Bacillus-subtilis_0` has no CSV in both nine_v1 cells** |
| RefineNovo | 2 | ctc (3.10) | ✓ | 5/5 | needed source patches or every prediction is empty |
| ContraNovo | 3 | contranovo (3.9) | ✓ | 5/5 | upstream cannot write predictions unpatched |
| ModaNovo | 3 | modanovo (3.10) | ✓ | 5/5 | `STATUS.md` says DROPPED (stale) |
| RNoVA | 3 | rnova (3.11) | ✓ (not via `{ckpt}`) | 37 species | **`batch_size: 1` only in a partial 7-file rerun** |

## Historical integrity notes

Read these before trusting the historical table; they are not a census of current selected outputs.

1. **The scripts that actually ran are mostly not in git.** Most cells were launched by `$BENCH/*.sh`
   wrappers (`submit_rerun_wave1.sh`, `submit_topup*.sh`, `submit_refinenovo.sh`,
   `submit_rerun_contranovo24h.sh`, `inp_bacillus_resume.sh`, `inp_leaked_bac_48h.sh`,
   `rnova_b1_oversub.sh`, …), which hardcode `REPO_ROOT=…/worktrees/feat/benchmark-suite`. The
   in-repo `*.sbatch` drivers often carry *different* partitions/memory than what ran.
   `rnova_b1_oversub.sh` runs a pipeline copy in a **session scratchpad** — not durable.
2. **`STATUS.md` is gitignored and stale** (`.gitignore:440`) — untracked, no history. ModaNovo says
   DROPPED but completed; RefineNovo quotes a `run_cmd` that no longer exists.
3. **`per_species_competitor.sbatch` is InstaNovo-only** — `$BENCH/manifests/competitor_species.txt`
   is 28 InstaNovo + 28 InstaNovo+ lines, nothing else, despite the generic name.
4. **Two settings drifted from intent**: PiPrimeNovo ran `n_beams=5` (`setup.sh` seds the in-repo
   clone to 40, but the sibling clone that ran still says 5); RNoVA's vendored
   `train.yaml` reads `batch_size: 128` while only the partial `predictions_b1/` rerun used 1.
5. **PiHelixNovo results are unusable as-is** — the converter drops one real spectrum per file
   (below), and no `metrics/PiHelixNovo_*.csv` exists.

## Environment consolidation (2026-07-28)

The thirteen standalone pixi projects under `envs/<env>/pixi.toml` were merged into **one**
workspace, `envs/pixi.toml`, with one `[feature.<env>]` / `[environments]` pair per tool. The
single `envs/pixi.lock` it produces is **tracked in git** and is now the reproducibility artifact
for every competitor stack — previously no env had ever tracked a lockfile, so the exact
resolution behind the numbers in this file was not recorded anywhere.

- **No pin changed.** Every `[dependencies]`, `[pypi-dependencies]` and task command was
  transcribed verbatim; a mechanical diff of the old and new TOML confirmed zero differences.
  Each environment has its own solve group, so the incompatible stacks (py 3.8.16 helixnovo /
  3.9 contranovo / 3.10 adanovo·ctc·modanovo·mhcnuggets / 3.11 rest) still solve independently.
  Resolved interpreters are unchanged: helixnovo 3.8.16, contranovo 3.9.23, adanovo 3.10.20,
  modanovo 3.10.20, and the rest 3.11.15 — identical to the pre-merge per-env locks.
- **Invocation changed.** The native command is
  `pixi run --frozen --no-install [--as-is] --manifest-path envs/pixi.toml --environment <ModelSpec.env> bash -lc …`.
  `competitor_runner.build_run_command` now encloses it in the project-Python inference-receipt
  wrapper; only the native model executes in the isolated environment.
  `models.yaml`'s `env:` field is the environment name, no longer a directory name.
  The `default` environment is deliberately empty, so omitting `-e` fails loudly.
- **`$PIXI_PROJECT_ROOT` preserved.** Pixi would point it at `envs/`, but the `run_cmd`s and the
  RNoVA drivers use it to mean the tool's own directory. Each feature re-exports it via
  `[feature.<env>.activation.env]` as `"$PIXI_PROJECT_ROOT/<env>"`, so
  `"$PIXI_PROJECT_ROOT/pi-PrimeNovo"`, `"$PIXI_PROJECT_ROOT/denovo/RefineNovo"`,
  `"$PIXI_PROJECT_ROOT/run_isolated.sh"` and `"$PIXI_PROJECT_ROOT/../../{helixnovo,refinenovo}_to_csv.py"`
  all resolve exactly as before. Task `cwd` is likewise pinned per feature so
  `python adanovo_v1/adanovo.py` and `cd src && …` still work.
- **One command line had to change.** PiHelixNovo2's `--runtime-python` pointed at
  `$PIXI_PROJECT_ROOT/.pixi/envs/default/bin/python` — a *prefix* path, not a source path, and the
  prefix moved to `envs/.pixi/envs/adanovo`. It is now `$CONDA_PREFIX/bin/python`, which names the
  identical interpreter under the old layout too.
- **Environment prefixes moved** from `envs/<env>/.pixi/envs/default` to
  `envs/.pixi/envs/<env>`. The old per-directory `.pixi/` trees (~45 GB) are orphaned but were not
  deleted; re-materialise an env with
  `pixi install --manifest-path envs/pixi.toml -e <env>`.

## Nine species v1 (original 2017 benchmark), deregistered 2026-09-02

`nine_v1_leaked` is the original nine-species benchmark (Tran et al., PNAS
114:8247, 2017; MassIVE MSV000081382), which the registered `nine_species`
cell corrects. Its inputs, predictions and metrics remain as historical audit
artifacts only. They are not accepted by the current scoring schema and do not
enter the master table, report, figures or active model configuration.

- **Identity verified by modification profile, not filename.** It carries exactly three
  modification types (Cys carbamidomethyl, Met oxidation, Asn/Gln deamidation) and **0.00%**
  N-terminally modified ground truth. The revised benchmark adds four N-terminal types and is
  3–11% N-terminally modified per species. Three PTMs and no N-terminal mods is the 2017
  construction, as NovoBench also describes it.
- **Spectra** 2,813,190 across nine species (Bacillus 1,344,611; yeast 571,655; Methanosarcina
  263,591; Apis 197,102; Solanum 180,022; Vigna 107,429; Candidatus 80,615; H. sapiens 43,181;
  Mus 23,984). 2,239,078 parser-accepted HDF rows.
- **No de-leaking is possible.** Every one of those accepted rows occurs in the maximal
  training-sequence union, so the model-aware de-leak leaves zero spectra per species; proof in
  `$BENCH/manifests/audits/nine_v1_maximal_infeasible.{csv,metadata.json}`. Numbers on this cell
  measure **benchmark reproduction against the literature, not held-out capability**, and must be
  labelled that way wherever they appear.
- **Titles are not unique, so only positional alignment is safe here.** The per-species MGFs
  concatenate many raw runs and `scan=N` collides across them: yeast has 571,655 spectra sharing
  60,233 distinct titles, Bacillus 1,344,611 sharing 53,445, Mus 23,984 sharing 17,007. Row-count
  parity against the ground truth was therefore checked explicitly for every arm that aligns
  positionally — ContraNovo, PiHelixNovo, PiHelixNovo2, RefineNovo, RNoVA, InstaNovo, InstaNovo+
  and AdaNovo are all exactly `0` off, and Casanovo's shortfall is handled by its
  `spectra_ref index=` scatter.
- **ModaNovo is excluded from this cell and only this cell.** It is the one arm with no positional
  key (bare-filename `spectra_ref`, output-counter `idx`), so the scorer aligns it by `opt_title`
  — which here names ~10 spectra. Its mzTabs are also 1–2 rows short on exactly the two
  worst-colliding species (Bacillus −2, yeast −1), the same collision surfacing as a dedup, so
  flat row order is not a fallback. Scoring it by row order returns 0.2238 (Bacillus) and 0.3590
  (yeast) against ~0.60 for its aligned neighbours. Including it would need a `_seqidx` MGF, as
  `five_deleaked` already uses.

## Nine species v2 deleaked derivative

The historical `nine_v2_deleaked` derivative was produced without reinference. The retained
spectrum mask was applied to existing `nine_v2_balanced` HDF/MGF data and each model's saved
prediction files using a format-specific, validated source-row identifier. Hashes below are
historical audit records, not requirements for current producers.

- **Exclusions.** The mask is the union of MetaPTM capped-20 training sequences and a deterministic
  sequence union extracted from the canonical pool-resident MassiveKB training HDFs:
  `/fs/pool/pool-mann-borgwardt/alphanovo/massive/training/` (26,892 HDFs; 29,138,745 precursor
  rows). The extracted cache has 1,104,370 unique sequences and SHA-256
  `455e2710eccbdc222e4b079ca5db12c3175f3297195d72ea686a13aba2016840`. The source-file inventory
  SHA-256 is `574f37a460b069107dc19f4aa4d70d8210fc47a159f0424c9a7a679902080ea1`.
- **Why not `massive/wout`.** `massive/wout/training_sequences_massive_wout.txt` is a later,
  different rebuild: 30,504,897 precursor rows (+4.69%), 1,111,413 unique sequences, SHA-256
  `2b41156a1faf48b38c00fd85dbba9c406e9485d8a2a42b132145a0ecd7b1ff57`. It changes the exclusion
  set and was not used.
- **MetaPTM source.** `/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training_sequences_capped20.txt`,
  SHA-256 `78e0d5e2c2806217d1081a99abee6762bdaa45bb3188482ec4e8f2537b5b65f0`.
- **Counts.** 779,879 input spectra, 769,849 parser-accepted spectra, 583,172 retained spectra.
  Retained counts are Apis 89,198; Bacillus 80,148; Candidatus 79,666; human 203;
  Methanosarcina 98,294; mouse 3,640; yeast 102,875; Solanum 75,983; Vigna 53,165. Human and mouse
  therefore have small post-deleak denominators and must not be presented without those counts.
- **Artifacts.** Curated HDF/MGF files and their hashes are recorded in
  `$BENCH/manifests/nine_v2_deleaked/metadata.json`; the row-level mask is
  `$BENCH/manifests/nine_v2_deleaked/manifest.csv`; per-model row audits are under
  `$BENCH/manifests/nine_v2_deleaked/audits/`.
- **Prediction coverage.** ContraNovo's repeated raw scan titles were validated by exact full-file
  rowwise alignment (779,879/779,879 rows). ModaNovo's mzTab `idx` is an **output-row counter**
  (upstream writes it as `enumerate(self.psms, 0)`), not a source-row key: ModaNovo emits no row for
  a spectrum that decodes to nothing, and depthcharge drops spectra outside charge 1..`max_charge`
  before inference, so output row does not track source row. **Four ModaNovo exports are truncated,
  not one** — a full survey of all 46 (2026-07-27) found `nine_v2_balanced/vigna_mungo`
  27,196/102,255, `nine_v2_deleaked/vigna_mungo` 14,007/53,165,
  `nine_v1_deleaked/saccharomyces_cerevisiae` 224,154/545,222 and
  `nine_v1_leaked/saccharomyces_cerevisiae` 235,196/571,655; the other 26 non-empty exports match
  their MGF exactly. The earlier "eight species are complete" claim was wrong: it rested on the
  false `idx` assumption above and on a coverage check that counts files, not rows. Since ModaNovo's
  mzTab carries no `spectra_ref` `index=`, its loader is flat row-order, so these shortfalls now
  raise instead of being right-padded into forced misses. RNoVA had no balanced-source predictions
  for Apis, Candidatus, Solanum, or Vigna. Casanovo's source files omit some scan rows; those
  exports are genuinely index-addressed, so scoring pads those positions as empty predictions and
  they count as misses.

## Five species v0.8.3 canonical holdout

The historical five-species `five_deleaked` construction used the official v0.8.3 Arrow validation
split, not the older v0.8 HDF/MGF pair. Before excluding Monodelphis from test products, it contained 82,993 spectra:
Chromera 11,920; Monodelphis 9,109; N. crassa 15,507; Oryzias 26,786; and
Phaeodactylum 19,671. Exact charge, precursor-mass, peak-array fingerprints
match 82,370 rows to the historical source MGF; the remaining 623 acquisitions
exist only in v0.8.3. Every published HDF and MGF row is materialized from the
authoritative Arrow record, so all models share one ordered denominator.

- **Label integrity.** Residue-specific N-terminal modifications retain their
  base residue mass. In particular, `Gln->pyro-Glu@Q^Any_N-term` and
  `Glu->pyro-Glu@E^Any_N-term` encode Q/E minus 17.0265/18.0106 Da rather than
  standalone negative-mass tokens. All 82,993 sequences are mass-scorable.
- **Prediction alignment.** Exactly eight competitors — Casanovo, InstaNovo,
  InstaNovo+, AdaNovo, PiHelixNovo, PiHelixNovo2, ContraNovo, and ModaNovo —
  subset validated `five_leaked` outputs by exact source-row identity for the
  82,370 matched acquisitions, then ran natively on the 623 Arrow-only rows.
  `derive_five_v083_predictions.py`, `run_missing_five_v083.sbatch`, and
  `merge_five_v083_predictions.py` all exclude PiPrimeNovo and RefineNovo.
  Those two models own their canonical output through full-cell native runs
  using the registry-backed `run_competitor_cell.sbatch` driver
  (`MODEL=PiPrimeNovo CELL=five_deleaked sbatch experiments/benchmark/run_competitor_cell.sbatch`
  or the same command with `MODEL=RefineNovo`), with the authors' recommended CTC beam width of 40
  and RefineNovo precursor-mass control at 0.1 Da. AlphaNovo and RNoVA also run on the full corrected cell.
- **Historical AlphaNovo checkpoint selection.** The corrected-cell comparison selected
  `model-epoch07-step058144-peprecall0.5396.ckpt` for both five-species cells while retaining
  the historical 0.5156 checkpoint for nine-species runs. This was evaluation-driven promotion,
  not an untouched final test. The current registry subsequently moved to the joint bidirectional
  checkpoint described above; a registry edit does not authenticate historical prediction weights.
- **RNoVA publication.** `run_rnova_five_v083_mig.sbatch` writes each array task only to the private
  `$BENCH/predictions/RNoVA/five_v083_deleaked` staging cell; it never writes a partial
  `five_deleaked` directory. After all five tasks succeed, the committed publication driver is
  `uv run python -m experiments.benchmark.promote_rnova_five_v083`. It requires exactly the five
  registered species and matches every CSV row count to its authoritative MGF. It records file
  paths and sizes in `manifest.json` with final canonical paths, then installs the directory and
  manifest together atomically at `$BENCH/predictions/RNoVA/five_deleaked`. Filesystems supporting
  `RENAME_NOREPLACE` use it directly; GPFS rejects that flag, so the driver serializes publishers
  with a persistent parent lock, rechecks that the destination is absent, and uses a same-filesystem rename.
- **Historical artifacts.** Row identities, source/output hashes, missing-row manifests,
  and the complete alphabet contract live under
  `$BENCH/curated/five_v083_deleaked/`; model subset decisions are recorded in
  `prediction_subset_audit.csv`.
  Rebuild drivers: `build_five_v083_deleaked.py`,
  `derive_five_v083_predictions.py`, `run_missing_five_v083.sbatch`,
  `merge_five_v083_predictions.py`, `run_competitor_cell.sbatch`,
  `run_rnova_five_v083_mig.sbatch`, and `promote_rnova_five_v083.py`.

## Nine species v2 model-aware maximal de-leak

The historical `nine_v2_maximal_deleaked` construction used the union of the canonical AlphaNovo capped-20
and MassiveKB caches plus every enumerable competitor training corpus relevant
to the selected model field: Casanovo multi-enzyme, InstaNovo
CompOmics/PRIDE, phospho and ProteomeTools, ModaNovo development PSMs, and the
conservative full nine-species-v1 corpus for AdaNovo/ContraNovo. Every source
path, row count and historical SHA-256 was recorded in
`$BENCH/exclusions/maximal/manifest.json`; the normalized union contains
6,818,981 unique bare peptides.

The former `five_maximal_deleaked` derivative was retired. It removed only 160
of 97,927 rows from the superseded v0.8 cell while introducing a second
five-species publication denominator. The canonical `five_deleaked` cell now
uses the official v0.8.3 Arrow validation split instead.

- **Nine species v2:** 779,879 source spectra; 769,849 parser-accepted; 5,908 retained.
- **Nine species v1 is not evaluable under this contract:** all 2,239,078 accepted
  HDF rows occur in the maximal union, leaving zero spectra in every species.
  It is intentionally absent from `datasets.yaml`; the per-species proof is
  `$BENCH/manifests/audits/nine_v1_maximal_infeasible.{csv,metadata.json}`.
- **Artifacts:** row manifests, source/output hashes and per-model subsetting
  audits live under `$BENCH/manifests/nine_v2_maximal_deleaked/`.
- **Candidate supplementary panels:** `uv run python -m experiments.benchmark.nine_species_panels`
  renders the current `nine_species` control beside `nine_v2_maximal_deleaked` to
  `outputs/benchmark_report/figures/nine_species_leakage/`. The renderer is included in the
  compositing bundle and copied by `--freeze`; generated panels and their result inputs remain
  untracked, with the authoritative metrics, bootstrap results and PSM tables under `$BENCH`.

---

## AlphaNovo

- **Historical env / source:** `uv run --offline --frozen` in `/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/data_bootstrapping` at `4474bedfe24929fbbb795cca7a53e0db7c83b098` (recorded as tracked-tree clean at launch). **Historical checkpoint:** `$BENCH/models/alphanovo_no_pxd006939_ptm_holdout/no_PXD006939_ptm_holdout.ckpt`, SHA-256 `e633a1f159915c471b9bb2f820138af96fee22a20a3f755da26f6c6e77e90bd9`, pulled from `dais:/dais/fs/scratch/phih/alphanovo/runs/mleb/`. Its filename and intended PXD006939 exclusion are not authenticated training-lineage evidence. These are historical run notes, not the current registered checkpoint identified above.
- **Cmd** `model_runners/alphanovo/run.sh <hdf-dir> <output-dir> <cell> <ckpt> <n-beams> <n-return> <method> <batch-size> <multi-objective> <source-root|-> <source-revision|-> <precursor-match-mode>`. A tracked source root runs that checkout's `scripts/inference.py` and frozen uv lock after verifying its exact Git revision and clean tracked state. Registry settings select the source, checkpoint and decoder configuration.
- **Drivers** `model_runners/alphanovo/run.sh`, `models/alphanovo_runner.py`, `run_alphanovo_cell.sbatch`, `per_species_alphanovo.sbatch`, `smoke_alphanovo_five_deleaked.sbatch`
- **Historical settings:** Per-species `p.hpcl91,p.hpcl94g`, `gpu:h100:1`, 160G, 48 h, `--array=0-18%4`; the old driver skipped parseable, cardinality-matched outputs. That reuse is not accepted by the current fresh-output receipt contract. Inference used 50 ppm, isotope `[0,1]`, `min_peptide_len=6`, and padded attention (`model.varlen=false`).
- **Fixes**
  - The historical checkpoint has a 135-token vocabulary and auxiliary fragment-annotation and composition heads. It must run in the training checkout that created it; reconstructing its tokenizer and architecture in the benchmark checkout is not equivalent. `models.yaml` records the source root and revision with `multi_objective=true`; the persisted ordered alphabet defines saved token IDs for scoring.
  - Native inference applies no confidence cutoff and exports predictions without computing reference metrics. The current scorer recomputes the published metrics from saved best-beam predictions and explicit HDF/reference inputs, as it does for competitors.
  - `prediction_method` is validated against `(greedy, constrained)` and fails loudly — mismatched confidence definitions would silently poison the leaderboard.
- **Evidence** 19 species across 3 cells, array `5648803` (19/19 COMPLETED); rescored 82,993 / 355,245 / 769,849 spectra; PSM exports of the same counts; bootstrap caches `5651582`, groups `5652088`, pooled regime `5651846`/`5651847`. Superseded metaPTCM v0.8.3 arm archived at `$BENCH/predictions/AlphaNovo_mleb_05396_archived_20260810/`.

## Casanovo

- **Env** `casanovo`, Casanovo 5.2.1, Python 3.11.15, Torch 2.13.0+cu130. **Ckpt** `$BENCH/models/casanovo/casanovo_orbitrap_v5-2-0.ckpt`; weights are unchanged from the 5.2.0 run.
- **Cmd** `model_runners/casanovo/run.sh {mgf} {out} {ckpt}` → `casanovo sequence -d <out-dir> -o <temporary-root> --model {ckpt} --config experiments/benchmark/envs/casanovo/sequence.yaml {mgf}`.
- **Pins** `casanovo >=5.2.1,<5.3`; `sequence.yaml` records the full inference configuration, `models.yaml` records `n_beams: 10` and `batch_size: 512`, and `pixi.lock` records the resolved environment.
- **Drivers** `model_runners/casanovo/run.sh`, `submit.py`, `models/competitor_runner.py`, `run_competitor_cell.sbatch`, `per_species_competitor.sbatch`.
- **Settings** paper-recommended beam search (`n_beams=10`), one PSM per spectrum, batch 512, full H100. The runner writes a temporary mzTab/log pair and renames only complete output, so a failed rerun preserves the last published prediction.
- **Fixes**
  - Casanovo 5.2.0 swapped the two N-terminal placement branches in `_finish_beams` while the reverse tokenizer was active. Version 5.2.1 restores valid N-terminally modified beams without changing weights. On `acetyl_any_n_term`, peptide recall moved from 0.0000 to 0.4644.
  - Casanovo 5.2 moved the modified peptidoform from the bare `sequence` column to `opt_global_cv_MS:1003169_proforma_peptidoform_sequence`. `peptide_column()` now prefers the ProForma column and falls back only when it is absent.
  - The CLI split output directory and output root. The canonical runner strips `.mztab` from the root so Casanovo writes the registered path exactly.
- **Superseded runs** greedy 5.2.1 outputs are under `$BENCH/quarantine/casanovo_v521_beam1_*`; 5.2.0 outputs are under `$BENCH/quarantine/casanovo_v520_*`; the diagnostic beam-5 run remains under `$BENCH/predictions_beam5/Casanovo/`.
- **Evidence (2026-09-02)** job `5843412` completed `five_deleaked`; array `5843785` completed the 41 missing species after the initial cell jobs had published the other 53. Every one of the 94 logs records Casanovo 5.2.1, beam 10 and batch 512. Prediction-manifest SHA-256 values (filename plus mzTab bytes) are `5989aef97e05d278533de01ce79f87ee8f9ce56365cc9731585718085baff596` (`five_deleaked`), `ca350a4a794d78a380e2cef3174c673f8b100fb91a453455221e6dba9034a05c` (`five_leaked`), `848da5b16b4d3dddc45b58d0740819fdae2f9d0e825f37838f394c844d71efb4` (`nine_species`) and `145f6d388613de724004bf1dfd6dcc1125869d3692babee7ad648637a1f99062` (`ptm_holdout`).
- **Historical provenance limit** those prediction files lacked runner/config sidecars. The 94 native logs and manifest hashes above describe that run, not active content authentication. Changing the runner or inference config requires explicit re-inference; current plain records do not automatically reject same-path stale predictions.

## InstaNovo / InstaNovo+

- **Env** `instanovo` (shared), py 3.11. **Ckpts** `$BENCH/models/instanovo/instanovo-v1.2.0.ckpt` (379 MB), `instanovoplus-v1.1.0.ckpt` (691 MB) — from release tags 1.2.0 and **1.1.3** respectively.
- **Cmd** `model_runners/{instanovo,instanovo-plus}/run.sh {mgf} {out} {ckpt}`; base uses `--no-refinement`, while `+` supplies both checkpoints and `--with-refinement`; both set `use_knapsack=true`.
- **Pins** `instanovo >=1.2,<1.3 [cu126]`; `torch >=2.5,<2.9` from `https://download.pytorch.org/whl/cu126`
- **Drivers** `model_runners/{instanovo,instanovo-plus}/run.sh`, `models/competitor_runner.py`, `fanout_competitors.sbatch`, `run_competitor_cell.sbatch`, `per_species_competitor.sbatch`, `envs/instanovo/fetch.sh`
- **Settings** fanout `--array=0-15%8` (base 4–7, `+` 8–11), 64G/6 h. Per-species `--array=0-55%6`, 80G/48 h — this manifest is **exclusively** InstaNovo (28) + InstaNovo+ (28). `--nice=10000`, `--qos=normal`.
- **Fixes**
  - torch needs an explicit per-package cu126 index: instanovo's `[cu126]` extra resolves torch via uv-only `[tool.uv.sources]` absent from the published wheel, so pixi can't see it.
  - `prediction_column` is `predictions`, **not** `instanovo_predictions`/`diffusion_predictions` as `model_cmd.yaml`/README still claim — `diffusion_predictions` does not exist in real output (commit `0a2eab861`, "C2"). Env docs were never reconciled.
  - `fetch.sh` symlinks both ckpts into `~/.cache/instanovo` so the model-id loader resolves locally and never hits the network. `--with-refinement` also loads the transformer, so v1.2.0 is required even for `+`.
  - `pixi -e <env>` had to be dropped (`11dcee117`) — `unknown environment 'instanovo'`; the dir had only a default env. **Reinstated 2026-07-28**: the consolidated workspace defines a real `instanovo` environment, and `-e` is now required.
  - Bacillus needed dedicated 256G reruns: 24 h for leaked+deleaked (`inp_bacillus_resume.sh`), then 48 h at `--nice=0` for nine_v1_leaked (`inp_leaked_bac_48h.sh`); both `--exclude=hpcl9101`, the MIG-sliced node.
- **Evidence** completion came from per-species array **`5139923`** (48 h, resume-safe), not the 6 h fanout — `comp_InstaNovoplus_five_leaked_5139498` was killed mid-species at walltime. Prediction filenames are capitalized species stems; metrics keys are lowercase.

## PiPrimeNovo

- **Env** `ctc` declared, **bypassed in practice** for the prebuilt venv `/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310` (py 3.10.14; inherits torch 2.1.0+cu121 from base conda via `include-system-site-packages`). **Ckpt** `…/models/piprimenovo/model_massive.ckpt` (387 MB)
- **Cmd** `model_runners/piprimenovo/run.sh {mgf} {out} {ckpt}` → task-local `python -m PrimeNovo.PrimeNovo --mode=denovo --peak_path={mgf} --model={ckpt}`, then publishes `denovo.tsv` to `{out}`.
- **Drivers** `model_runners/piprimenovo/run.sh`, `run_piprimenovo_cell.sbatch` (the one that worked), `models/competitor_runner.py`, `envs/ctc/setup.sh`
- **Settings** `p.hpcl93,p.hpcl91,p.hpcl94g`, gpu:1, 64G, 6 h. Hardcodes `VENV=…/envs/piprimenovo_py310`, `REPO=…/Documents/Git/pi-PrimeNovo` (**sibling clone**, not `envs/ctc/pi-PrimeNovo`), `PYTHONPATH=$REPO`. Not in the fanout PAIRS list.
- **Fixes**
  - The `ctc` pixi env was broken at runtime (`unknown environment 'ctc'` + libgcc-ng solve conflict); commit `f4db7cad` added the bypass runner. The name now exists as a real environment in the consolidated workspace, and the gcc-14 pin fixed the solve — but the bypass runner is still what produced the results below.
  - Not pip-installable (no setup.py) → run from repo root via `python -m`.
  - No `--output`: the tool always writes `./denovo.tsv` in cwd, so each species runs in a `mktemp -d` then `mv -f` — otherwise species overwrite each other.
  - `cupy-cuda12x==13.6.0` — 14.x needs numpy≥2 and breaks upstream's `numpy==1.23.5`.
  - `gcc_linux-64==14.*` — gcc 9.3.0's `libgcc-ng<=9.3.0` is mutually exclusive with conda-forge py3.10 (`libgcc>=14`); 14 is the lowest that still compiles the torch 2.1.0 ext.
  - ctcdecode must build from the WayenVan fork `--no-build-isolation` (setup.py imports torch at top); `liblzma-devel` added because kenlm detects lzma via the *system* g++ but compiles with the *conda* gcc → `lzma.h: No such file`.
- **Discrepancy (resolved 2026-08-25)** `setup.sh` seds the in-repo clone to `n_beams: 40`, but
  the sibling clone that actually ran still has `n_beams: 5` — **every published prediction is
  beam=5.** Confirmed by byte-comparison: `predictions_beam5/PiPrimeNovo` and
  `predictions/PiPrimeNovo` are the same run (6 of 9 nine-species files identical, the other 3
  differing only in float formatting of the `score` column, max |Δ| 3.9e-5; predictions identical,
  both scoring 0.5990 on Apis). There is no beam-40 run on pool. PMC was correctly on
  (`PMC_enable: True`, `mass_control_tol: 0.1`), which is what the paper's headline depends on.
  `model_runners/piprimenovo/run.sh` now stages a private config and enforces
  `PIPRIMENOVO_N_BEAMS` (default 40), failing loudly rather than inheriting the shipped 5, so the
  declared width holds on the dispatcher path too. Beam width is not what costs this arm its
  paper number: at beam 5 it already **exceeds** its published original-benchmark 0.64, scoring
  0.6770.
- **`n_beams` is INERT under PMC decoding — measured, so no rerun is warranted.** Ran the arm at
  the README-recommended 40 on `nine_species` (job `5787034`, outputs in
  `$BENCH/predictions_beam40/PiPrimeNovo/`) and compared it against the published beam-5 set on
  the five species that completed before the job was cancelled:
  peptide recall is **identical to six decimals on every one** (Apis 0.598954, Bacillus 0.704453,
  Candidatus 0.546489, H. sapiens 0.677612, Mus 0.547802; mean 0.6151 either way, Δ = 0.00 pp).
  Only **0-3 predictions differ out of 25,522-102,285 rows** (Mus: zero), with score deltas
  ≤ 9.8e-4 — float nondeterminism at the PMC tie-breaking boundary, not a beam effect.
  The cause is in the source: `denovo/model.py:327` gates the beam-search branch on
  `PMC_enable == False`, and `n_beams` only sizes the `CTCBeamDecoder` built for that branch
  (`model_runner.py:352`, `model.py:166`). With `PMC_enable: True` — the paper's headline
  configuration, and ours — the decode is the mass-controlled dynamic program and the beam width
  is dead config. **So the beam-5-vs-40 discrepancy never affected a single published number**,
  and job `5787034` was cancelled after 6 of 18 tasks rather than burn GPU for a null result.
  The runner hardening above is still worth keeping: it makes the declared value real for anyone
  who sets `PMC_enable: False`, where the width does bite.

## AdaNovo

- **Env** `adanovo`, py 3.10 (torch 2.1.2+cu121). Also reused as-is by PiHelixNovo2. **Ckpt** `$BENCH/models/adanovo/ckpt_1.ckpt` (265 MB, release tag `add_a_ckpt`)
- **Cmd** `model_runners/adanovo/run.sh {mgf} {out} {ckpt}` → `adanovo.py --mode=denovo --model={ckpt} --peak_path={mgf} --config=config.yaml --output={out}`
- **Drivers** `model_runners/adanovo/run.sh`; `$BENCH/submit_{rerun_wave1,rerun_adanovo,rerun_poll3,rerun_poll4,topup,topup_full,topup_persp}.sh` → `submit.py dispatch` → `competitor_runner.py`; `envs/adanovo/setup.sh`
- **Settings** partitions vary per wrapper (`p.hpcl91` alone → all four); `submit_rerun_wave1.sh`/`submit_topup.sh` are h100-pinned, the rest generic gpu:1. Memory escalated **64G → 128G → 192G → 256G**, time 8 h → 24 h. Arrays `0-31%4`, `0-35%4` (27 of 36 rows AdaNovo), `%8` elsewhere. Decoding: `predict_batch_size=1024`, `n_beams=5` (upstream defaults).
- **Fixes**
  - `setuptools <81` — PL 1.9.5/lightning_fabric call `pkg_resources.declare_namespace` at import; setuptools ≥82 removed `pkg_resources`. This flipped STATUS FAILED→BUILT (working-tree edit, uncommitted).
  - Script, not a package: `setup.sh` clones `Westlake-OmicsAI/adanovo_v1`; `run_cmd` must `cd` in, so `{ckpt}/{mgf}/{out}` must be **absolute**.
  - `--output` strips a trailing `.mztab`, so the runner passes `<species>.mztab` and gets `<species>.mztab`.
  - Upstream has **no license** → internal use only.

## PiHelixNovo

- **Env** `helixnovo`, py 3.8.16 (torch 1.13.1+cu117, PL 1.9.3). **Ckpt** `$BENCH/models/helixnovo/Model-weights/Model-weights/pi-HelixNovo/MSV000081142-epoch-5-step-800000.ckpt` (190 MB) — doubled dir is how the Zenodo 10405582 zip nests.
- **Cmd** `model_runners/pihelixnovo/run.sh {mgf} {out} {ckpt}` clears every native output shard, runs `main.py` from the source root, then converts the native TSV to `{out}`.
- **Drivers** `model_runners/pihelixnovo/run.sh`; `$BENCH/submit.sh` (array `0-4%5`, one cell each) and `$BENCH/submit_rerun_wave1.sh` (tasks 27–31) → `submit.py dispatch PiHelixNovo:<cell>`
- **Settings** `p.hpcl93`, **`gpu:l40s:1`** — NOT Hopper, see the hardware note below. 16 cpus, 64G, 24 h. Upstream `config.yaml` unmodified: greedy, `n_beams=2`, `predict_batch_size=1024`, `n_peaks=150`, 50 ppm.
- **Fixes**
  - From-source: `main.py` imports vendored `denovo/`+`depthcharge/`, so `run_cmd` must `cd` into the tree. `envs/helixnovo/pi-HelixNovo` is a **copy, not a clone** (no `.git`, created ~Jul 16, byte-identical to the bench clone); it did not exist at run time — runs used `$BENCH/models/helixnovo`'s clone.
  - `main.py` splitexts `--output` and writes tab-separated `<stem>_denovo.txt`, never `{out}` — hence the trailing pandas step.
  - `pixi.toml`'s header comment claimed the runner uses `pixi run -e helixnovo`; at run time `competitor_runner` passed no `-e`, and logs prove `.pixi/envs/default` was used. Since 2026-07-28 the runner does pass `-e helixnovo`, against the consolidated workspace — same pins, prefix moved to `envs/.pixi/envs/helixnovo`.
- **Hardware (was silently wrong until 2026-07-27)** torch 1.13.1+cu117's gencode list stops at sm_86 and ships no PTX, so on an sm_90 H100 there is neither a cubin nor anything to JIT. Every run logged `CUDA capability sm_90 is not compatible with the current PyTorch installation`, including the historical `wave_*` jobs. It does not fail cleanly: the CUB prefix-scan behind `nonzero()` returns garbage, so `greedy_decode` either hands `pad_sequence` an empty list or requests ~2^30 rows of `memories` (the observed 616448 GiB allocation is exactly `1073741824 x 301 x 512 x 4` bytes). **Completing is therefore not evidence of correctness**, so all six cells were regenerated on L40S (sm_89, runs the sm_86 cubins with no warning). Prior predictions are archived under `predictions/PiHelixNovo/.<cell>.pre_l40s_20260727/`.
- **Bug (fixed 2026-07-27)** `main.py` **appends** to `<stem>_denovo.txt`, so a stale native file from an interrupted run is concatenated with the fresh pass and `helixnovo_to_csv.py` copies both. 10 of 46 exports were affected at 1.05x-1.98x the spectrum count; `five_deleaked/oryzias_latipes` held 64,037 rows over 32,293 distinct titles, and 32,293 + 31,744 = 64,037 exactly. `run_cmd` now removes `{out}` and the native file first, as Casanovo and RefineNovo already did.
- **Bug (fixed)** the headerless `<stem>_denovo.txt` was read without `header=None`, consuming the first spectrum as a column header. `helixnovo_to_csv.py` now passes `header=None` and documents why the file has no header row.

## PiHelixNovo2

- **Env** `helixnovo` with `pixi_as_is: true` (py 3.8.16, torch 1.13.1+cu117). `envs/helixnovo2/` records the separate V2 source/checkpoint provenance; it does not define another pixi environment.
- **Ckpt** `/fs/pool/pool-hartout/benchmark/helixnovo2/runtime/pi-helixnovo2_massivekb.sanitized.ckpt` (493 MB, `r--r--r--` inside a read-only runtime tree). Source pinned to commit `d72474ea`, Zenodo 16735542.
- **Cmd** `model_runners/pihelixnovo2/run.sh {mgf} {out} {ckpt}` → `run_helixnovo2` with the pinned source/config, task-local temporary directory, active pixi interpreter, and both sandbox bypasses.
  - `--runtime-python "$CONDA_PREFIX/bin/python"` names the active `helixnovo` interpreter directly. Older adanovo/default-environment outputs are quarantined; the accepted rerun uses this audited runtime.
- **Drivers** `model_runners/pihelixnovo2/run.sh`, `submit_helixnovo2.py`, `run_helixnovo2.py`, `helixnovo2_audit.py`, `helixnovo2_to_csv.py`, `helixnovo2_osv.py`
- **Settings** suite: `p.hpcl94g`, 1 node/4 tasks/gpu:h100:4, 256G, 36 h, `xargs -P4` + `srun --exclusive --exact --gres=gpu:h100:1`. Score: `p.hpcl94c`, `--array=0-4%3`, 192G. Guard: aborts exit 75 unless ≥4 free full H100s. All jobs `--nice=10000`, `--export=NONE`, `umask 077`. Inference greedy, `predict_batch_size=1024`, seed 454; runner asserts CSV rows == `BEGIN IONS` count.
- **Fixes**
  - `--no-filesystem-sandbox --no-network-sandbox`: bwrap re-exec died `Creating new namespace failed … ENOSPC` (job 5299126) and the isolated launch broke CUDA init `Error 304 cudaGetDeviceCount` (5299131).
  - `env -u LD_LIBRARY_PATH`: host value leaks into the pixi torch runtime (it is on `offline_exec`'s allowlist). *Pin is real and test-asserted; the failure it fixed is not recorded anywhere — reason plausible but unverified.*
  - `SLURM_TMPDIR` is unset on this cluster and `set -u` made it fatal (5299119) → `_common_setup` derives its own `JOB_TMP`.
  - `--export=NONE` means PATH must be re-exported, plus `export SLURM_EXPORT_ENV=ALL` (**only** in `build_suite_sbatch`) so PATH reaches the `srun` steps — 5299150 died `execve(): uv: No such file or directory`.
  - `DDPStrategy(...)` stripped from the **inference-path** Trainer only (`model_runner.py:156`); the `train()` Trainer at :320 still has it. DDP otherwise leaves unmerged per-rank `_denovo.txt`.
  - Ckpt pre-sanitized: audit requires empty torch unsafe-globals, loads `weights_only=True`, and rewrites a tensor-only `state_dict`; current provenance records source/destination paths and sizes rather than hashes.
  - `config.yaml n_workers 2 → 0`, enforced by `run_helixnovo2._validate_config`; decoding must be `greedy`.
- **Incomplete** five_deleaked 5/5, five_leaked 5/5, nine_v2_balanced 9/9 — but **nine_v1_deleaked and nine_v1_leaked are 8 CSV / 9 `_denovo.txt` / 9 `.log`**: `Bacillus-subtilis_0` produced native output but the conversion/row-count step never completed. Suite/sp job scripts are not in the repo; only logs survive (`pihelixnovo2_sp_5310471`, tasks 0–36).

## RefineNovo

- **Env** `ctc` (shared with PiPrimeNovo), py 3.10. **Ckpt** `envs/ctc/checkpoints/refineNovo_massivekb.ckpt` (388 MB, bare name in models.yaml, resolved via `cd`)
- **Cmd** `model_runners/refinenovo/run.sh {mgf} {out} {ckpt}` invokes `refinenovo_native run --` with unchanged author arguments, loads the prepared imputer, runs `RefineNovo.RefineNovo` from a task-local temporary directory, and post-processes its private `denovo_LAUD.txt`.
- **Drivers** `model_runners/refinenovo/run.sh`, `reinference.sbatch`, `$BENCH/submit_refinenovo.sh`, `refinenovo_to_csv.py`, `envs/ctc/setup.sh`, `envs/ctc/_refine_debug/run_small.sbatch`
- **Settings** `p.hpcl91,p.hpcl94g`, gpu:h100:1, 16 cpus, 128G, 8 h. `n_beams: 40` (sed'd by setup.sh; shipped default 5), `PMC_enable: True`, `mass_control_tol: 0.1 Da`. `CUDA_HOME=/fs/pool/pool-hartout/.software/cuda/128/toolkit`. cuda **12.8** not 12.1 — nvcc 12.1 rejects gcc>12 and `torch_imputer` JIT-compiles with the env's gcc 14.
- **Fixes** (without these every prediction is empty or the run won't import)
  - `model.py`: guard `cal_mass, seq= mass_cal(true_peps[i])` (keep the exact spacing — `setup.sh` keys on the string). In `--mode=denovo`, `true_peps[i]` is the spectrum **title**, not a peptide; `mass_cal` raises `KeyError` inside a `threading.Thread` that swallows it → `top_tokens` stays `[]` → **every prediction empty**. Using the GT mass here would also be leakage.
  - `model.py:25`: repoint `from depthcharge.components` → `from ..components` — stock `depthcharge-ms==0.1.0`'s `PeptideDecoder` lacks `max_pep_len`, so `load_from_checkpoint` dies with `TypeError`; the vendored components are the architecture the ckpt was trained with.
  - Regenerate 4 modules upstream imports but never committed (404 on main): `denovo/{ctc_customized_mass_control,ctc_mass_control,customized_ctc}.py`, `data/ms_io.py` — all dead in inference → no-op stubs that raise if called.
  - `pip install captum==0.7.0 lion-pytorch==0.1.2` — imported at `model.py` top, absent from requirements.
  - `mass_con.knapDecode` requires a mass tolerance (Da) as its third argument and RefineNovo
    omitted it, so every spectrum raised `TypeError` inside the swallowing thread and inference
    silently fell back to raw CTC with **no mass control**. Now passed explicitly as `0.1` at
    `denovo/model.py:358` and `:404`, matching PiPrimeNovo's default (same knapDecode kernel).
    **Verified 2026-08-25 that every current prediction was produced *after* this fix, so no decoder
    ran without mass control:** the patched `model.py` is dated 2026-07-30 06:00, while the
    newest prediction per cell is five_deleaked 2026-08-06, five_leaked 2026-08-06,
    nine_species 2026-07-30 10:09, nine_v1_leaked 2026-07-31, ptm_holdout 2026-08-23. Any note
    claiming this decoder ran under-tuned without mass control is stale.
  - The author's eager `torch_imputer` import invokes JIT compilation. A frozen environment's
    changed absolute include/link paths can rebuild the library even with identical GPU
    architectures. The native adapter intercepts only that eager load and returns the
    prepared, read-only library; unrelated compilation requests are rejected.
  - Task-local work directory + post-process: `predict_step` **appends** to `./denovo_LAUD.txt`, the CSV writer is commented out, and `--output` only sets the `.log` path. A shared source cwd races under array fan-out; the runner now uses a unique `mktemp` cwd per task and converts that private append-file.

## ContraNovo

- **Env** `contranovo`, py 3.9.23. **Ckpt** `ContraNovo.ckpt` (relative; `src/ContraNovo.ckpt` → `$BENCH/models/contranovo/ContraNovo.ckpt`, 275 MB)
- **Cmd** `model_runners/contranovo/run.sh {mgf} {out} {ckpt}` → `python -m ContraNovo.ContraNovo --mode=denovo --model={ckpt} --peak_path={mgf} --output={out}`
- **Drivers** `model_runners/contranovo/run.sh`; `$BENCH/submit_rerun_contranovo24h.sh` (array `0-2%8`, 24 h, dispatches the three nine_v1/v2 cells) + two further dedicated `$BENCH` sbatch drivers; `run_competitor_cell.sbatch`, `envs/contranovo/setup.sh`
- **Settings** generic: `p.hpcl8,p.hpcl93,p.hpcl91,p.hpcl94g`, gpu:1, 64G, 6 h. Not in the fanout PAIRS list and absent from `$BENCH/manifests/competitor_species.txt`.
- **Fixes**
  - `setup.sh` injects `contranovo_csv_writer.py` and patches `ContraNovo.py`: the upstream denovo path hardcodes `writer = None` then calls `writer.save()` and **ships no writer module** — denovo cannot emit predictions unmodified. Patch made idempotent (detects the injected import) because the build harness skips the clone when `src/` exists.
  - `setuptools==68.0.0` on the conda side — conda-forge py3.9 ships without `pkg_resources`, which `lightning-utilities==0.9.0` imports at load.
  - `torch==2.1.0` added explicitly — upstream `environment.yml` omits torch entirely; version inferred from its triton/nvidia-cu12/nccl pins.
  - Ckpt download: `uvx gdown --fuzzy` resolved to gdown 6.x which removed `--fuzzy`; gdown 4.7.1 can't handle Drive's virus-scan redirect → `uvx --from gdown==6.1.0 gdown` without `--fuzzy` (build-time tool, not an env pin).
  - `--output` is a **base** name (ContraNovo appends `.csv`), so `<species>.csv` yields `<species>.csv`.

## ModaNovo

- **Env** `modanovo`, py 3.10 (Casanovo v4.0.0-based). **Ckpt** `$BENCH/models/modanovo/modanovo_model.ckpt` (569 MB)
- **Cmd** `model_runners/modanovo/run.sh {mgf} {out} {ckpt}` exports `NUMBA_BOUNDSCHECK=1` and runs `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 modanovo sequence -o {out} --model {ckpt} [--config task-local.yaml] {mgf}`. The optional config changes only `predict_batch_size` when `MODANOVO_PREDICT_BATCH_SIZE` is explicitly set to a positive integer.
- **Pins** `modanovo @ git c26008e5` (**release tag v1.0.0**), `depthcharge-ms @ git bd2861ff`
  (neither has a PyPI release), `pyteomics >=4.6,<5`. The historical audit found the
  installed `modanovo/denovo/model.py` byte-identical to the pinned upstream commit.
  The current launcher adds the bounds-check safety setting described below; that
  execution change must be retained in source/runtime evidence.
  **Repinned 2026-07-27 from `main` HEAD (`7e02cecc`) to `v1.0.0`,** the release the paper cites.
  Exactly one upstream commit separates them — `7e02cecc` "treat discarded beams as finished" (Sam
  Khan, 2025-12-04), a two-line change moving `finished_beams |= discarded_beams` above the
  `_cache_finished_beams` call so discarded beams are cached as predictions. Under it, beams
  rejected for a padding token, for invalid N-terminal modification placement, or for
  `min_peptide_len < 6` were emitted, defeating `min_peptide_len: 6`. Upstream's own comment
  immediately above that line still reads "but not the discarded beams", so code and comment
  contradict each other — unreleased work in progress, not a considered release change. `v1.0.0`
  restores `finished_beams & ~discarded_beams`, matching Casanovo v4.0.0 and the published model.
  **Correction 2026-08-25: this is no longer true and the arm has been fully re-inferred at
  `v1.0.0`.** Audited by byte-comparison of every cell against its archived
  `*.postrelease_7e02cec_20260730` copy: `five_deleaked` 5/5 differ, `five_leaked` 5/5 differ,
  and `nine_species`, `nine_v1_deleaked`, `nine_v1_leaked`, `nine_v2_deleaked` all differ;
  `ptm_holdout` had no archive and postdated the repin. This 2026-08-25 audit established
  the release used by those historical outputs, not fresh inference receipts for the
  current campaign or a blanket exemption from re-inference.
- **Drivers** `fanout_competitors.sbatch`, `run_competitor_cell.sbatch`, `competitor_runner.py`, `build_envs.sbatch`
- **Historical settings** `p.hpcl8,p.hpcl93,p.hpcl91,p.hpcl94g`, gpu:1, 10 cpus, 64G, 6 h, fanout `--array=0-15%8`. No flash-attn needed (Turing RTX 5000 works). Current execution resources are recorded per selected task.
- **Decoding** absent `MODANOVO_PREDICT_BATCH_SIZE`, the runner supplies no `-c/--config`
  and upstream loads the packaged `modanovo/config.yaml`. With the override, it copies
  that default to a task-local config and changes only prediction batch size.
  The packaged settings are: `n_beams: 1` (**greedy**), `top_match: 1`, `precursor_mass_tol: 50`
  ppm, `isotope_error_range: [0, 1]`, `min_peptide_len: 6`, `max_length: 100`, `max_charge: 10`,
  `predict_batch_size: 2048`; spectrum preprocessing `n_peaks: 150`, `min_mz: 50.0`, `max_mz: 2500.0`,
  `min_intensity: 0.01`, `remove_precursor_tol: 2.0` Da. Neither the paper nor the README recommends a
  beam width, and `n_beams: 1` is also Casanovo v4.0.0's default, so greedy **is** the authors'
  setting — raising it would over-tune ModaNovo relative to its own recommendation. AlphaNovo runs
  beam 10 against ModaNovo's greedy 1; the gap must be read with that in view.
- **Score convention** peptide score is `mean(softmax aa probabilities)` minus 1 when the peptide
  falls outside `precursor_mass_tol`, so the range is `[-1, 1]` and **the sign is a boolean
  precursor-mass-fit flag**. Measured on `five_deleaked`, 73.8% of ModaNovo's scored PSMs are
  penalized and their precision is exactly 0.0000. Only the peptide score carries the penalty; the
  per-residue `opt_ms_run[1]_aa_scores` are computed before the subtraction and stay in `[0, 1]`.
  Any renormalization of the peptide score must preserve the zero crossing, or the `confidence >= 0`
  admission gate becomes a no-op.
- **Fixes**
  - **Current bounds-check safety:** the runner unconditionally exports `NUMBA_BOUNDSCHECK=1`.
    Empty post-filter peak arrays therefore raise `IndexError` into the native parser's
    existing skip-invalid-spectrum policy instead of allowing out-of-bounds Numba
    buffer reads. The [guarded-case verification](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/bounds-walltime-recovery/guarded_case_verification.json)
    records the selected completed native output, normalized output, historical inference
    receipt chain, invalid-input diagnosis and full-input scientific comparison.
    The original SIGSEGV is preserved evidence, but an unguarded repeat completed:
    this is not a deterministic reproduction of the crash or proof of its exact stack.
    Nor does successful guarded execution establish bitwise cross-hardware equality.
  - `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` — torch ≥2.6 defaults `weights_only=True` and rejects the numpy-scalar objects in the ckpt.
  - `pyteomics <5` — 5.0's `proforma.parse` returns `[]` not `None` for unmodified termini → phantom `[+0.000]-` tokens → `KeyError: '-[+0.000]'` on **every** prediction.
  - `pixi run -e modanovo` used to fail with `unknown environment`, so the runner scoped the env with `--manifest-path envs/modanovo/pixi.toml` alone. **Inverted 2026-07-28**: `-e modanovo` against `envs/pixi.toml` is now required, because the consolidated workspace's `default` environment is empty.
  - `STATUS.md` still says DROPPED — stale; `HOWTO_RUN.md` records both blockers resolved and all cells complete.
- **Note** logs `comp_ModaNovo_five_{5139033,5139039}` reference a `five` cell with no prediction dir — superseded by the five_leaked/five_deleaked split. Only 5 prediction cells exist.
- **Output notation** ModaNovo emits **ProForma bracket** residues (`C[+57.021]`, `S[+79.966]`,
  `[+42.011]-`), unlike Casanovo v4.0.0's bare numeric (`C+57.021`), and its mzTab PSH carries 23
  columns to Casanovo's 20. Its `spectra_ref` is the bare peak filename, **not** Casanovo's
  `ms_run[N]:index=N` (upstream commented that form out), so the mzTab loader falls back to flat
  row order for ModaNovo. `C[+57.021]` is the only cysteine token in its vocabulary — there is no
  bare `C` — so every cysteine-containing peptide carries a bracket.

## RNoVA

### Scoring and candidate-retention remediation

Mass-based scoring folds generic N- and C-terminal delta tokens into the adjacent
residue before NOVOR alignment. Terminal modifications therefore do not add amino
acids to the denominator. Metrics, PSM mass arrays, and bootstrap arrays share
this view; saved token identities and
reference chemical annotations are unchanged. A mass-equivalent call is not proof
of the correct PTM chemistry or localization. Previous metrics and bootstrap caches
require explicit regeneration with this scoring behavior before publication.

Both RNoVA whole-file and resumable runners retain supported named residue tokens
observed in stage-four `filled_peptides.csv`, including recognized oxidation. The
author-defined base vocabulary and numeric top-three candidates are preserved;
no reference modifications are supplied to inference. `rnova_candidates.py`
checks exact SeqFiller formula-table support and candidate capacity. Each pin keeps
the filled discovery CSV and `candidate_evidence.json` as plain records. Pins must be
regenerated explicitly when discovery inputs or candidate-generation behavior changes.
Existing predictions remain historical results until a separately labelled, same-hardware rerun evaluates
the change. Candidate retention is not an established accuracy improvement yet.

RNoVA's dedicated `rnova` scoring adapter ranks saved target sequences by the sum
of native, unnormalized SeqFiller Q-scores, following its decoder's
[sequence-direction selection convention](https://github.com/zqq66/RNovA_SeqFiller_Inference/blob/8196c1abac19713f66c0bfe2595e2cc1f702069b/data/environment_greedy.py#L182).
The [paper's Supplementary Notes 1.2 and 2](https://media.springernature.com/original/springer-static/esm/art:10.1038%2Fs41587-026-03116-1/MediaObjects/41587_2026_3116_MOESM1_ESM.pdf)
describe these outputs as expected-future-reward Q-values, not probabilities.
The adapter sums serialized decimals before float64 conversion to preserve ties;
negative values remain signed, `-inf` is a bottom-ranking tie, and NaN is reserved
for an absent prediction. No length normalization or held-out-label tuning is used.
Native `title` values are potentially duplicated SCANS labels: CSV order is preserved,
and exact row-count alignment against the MGF is required.

RNoVA retains its native target-decoy filtering in stages 1--3 because that internal
discovery FDR selects paths used to construct the stage-four candidate vocabulary.
The benchmark does not run or substitute a final peptide-level FDR for RNoVA.
Its summed Q-score is not cross-spectrum calibrated: it remains in PSM exports and
precision-recall diagnostics, but cannot produce a shared `fdr_recall` point estimate
or bootstrap replicate. Reports mark that metric as not evaluated by policy rather
than missing or structurally unsupported. Historical RNoVA FDR fields are filtered
from long tables, master tables, bootstrap evidence, and reports. Scoring provenance
records `native_token_q_score_sum`, the per-model metric policy, and the adapter
producer; historical scoreless metrics and PSM tables must be regenerated before
publication.

The row-count-only `rerun_rnova_b1.sbatch` and `rerun_rnova_b1_packed.sbatch`
launchers are retired. Use `rnova_resumable.sbatch` for the same `cell|species`
manifest with recorded pins and chunks, or `rnova_packed.py` for bounded stage-five
workers under one full-input pin. `check-pin` and `check-output` retain schema, row and
scientific-association checks; runtime file-content authentication is not performed.
Repair campaigns use this pinned execution path for both benchmark and HLA inputs.
The historical standalone HLA launchers use a separate pipeline and are not the
repair-campaign execution path.

Campaign plans select `--rnova-workers 4 --rnova-chunk-size 2048`. Stages 1--4 still
see the complete input; only stage five is partitioned across independent workers
on the allocated GPU. Every worker retains native batch size one and one CPU
thread, with the same discovery-derived candidate vocabulary. Pins, chunk inputs,
raw chunk outputs and the combined target CSV retain plain manifests.
Before expanding a changed execution profile, compare a complete native input
against serial execution: spectrum identities, ordering, sequences and every
token-level Q-score must agree, and discovery artifacts must remain unchanged.
Reference labels do not choose candidates or resolve differences. This is execution
packing, not a larger decoder batch or a final peptide-FDR filter.

Scoring and RNoVA records retain implementation/launcher paths and configuration, not
content hashes. Existing shared predictions, caches and figures remain preserved, not
silently relabelled as fresh results. Regenerate affected pins, chunks and derived products
explicitly after input, configuration or producer changes; same-path content changes are
not detected automatically. There is no runtime-validation checksum command or digest cache.

- **Env** `rnova`, py 3.11. **Ckpt** environment-owned (`models.yaml` records `null`): weights come from Zenodo 18352464 (`RNovA_Checkpoint.zip`, ~498 MB, CC-BY-4.0), symlinked into `envs/rnova/RNovA`; the runtime manifest records their paths without authenticating their bytes.
- **Cmd** `model_runners/rnova/run.sh {mgf} {out}` → `run_isolated.sh {mgf} {out}` → `run_isolated_pinned.sh whole`: pin stages 1--4 on the full MGF, then publish the raw stage-five SeqFiller target CSV with the pinned candidate vocabulary. The resumable path uses `run_isolated_pinned.sh` and `rnova_resumable.sbatch` to reuse that same stage-four vocabulary across chunks. Neither path runs the unused stage-six final FDR script.
- **Drivers** `model_runners/rnova/run.sh`, `envs/rnova/run_isolated.sh`, `envs/rnova/run_isolated_pinned.sh`, `rnova_resumable.sbatch`, `competitor_runner.py`, `$BENCH/rnova_b1_oversub.sh`
- **Archived standalone HLA workflow** The former `envs/rnova/hla/` array, per-file worker, and search-alignment scorer are preserved in `/fs/pool/pool-mann-borgwardt/alphanovo/source-archives/hla-extra-workflows-20260923T184902Z.zip` under `source/experiments/benchmark/envs/rnova/hla/`, not active drivers. The expanded archive is beside the ZIP at `hla-extras-20260923T184902Z/`. Current Figure 2 HLA inference uses the repair campaign and shared RNoVA runner; scoring uses the shared `eval_model` path.
- **Historical settings** per-species: gpu:1, 80G, 48 h. Oversubscribed rerun: gpu:4, 64 cpus, 460G, 24 h, `NGPU=4 PPG=3` → 36 slots, `--array=0-2%3`, `--exclude=hpcl9101`. Archived standalone HLA: `p.hpcl91` gpu:h100:1, 180G, 48 h, `PACK=6` procs/GPU (measured ~10.5 GB each; archived README says ~12 GB — `PACK=7` OOMs at 73.8/80 GB), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, 4× OOM-retry. flash-attn built from source (`TORCH_CUDA_ARCH_LIST=9.0`, `MAX_JOBS=4`; allowed to fail).
- **Pins** `torch==2.7.1` + `triton==3.3.1` (flash-attn built against it); `setuptools==80.9.0` on the **conda** side (a pypi pin hard-conflicts with conda's 82.0.1); `protobuf==6.31.1`; **numpy deliberately unpinned** — upstream pins `numpy==2.3.0` but `workflow.py` needs numba, which caps `numpy<2.3` → unsatisfiable.
- **Top-k rejection (measured 2026-09-02).** Job `5835401` compared k=10 with the published k=3 artifacts on the same inputs and GPU family. k=10 increased the unparseable share and reduced peptide and amino-acid recall in oxidation_m, acetyl_k, tmt6plex_k and phospho_s. Phospho remained rank 1 yet peptide recall fell from 0.3682 to 0.2970, showing that the extra artifact tokens harm decoding rather than recover the target modification. Pooled stage-4 discovery across all strata still placed only 2 of 75 target modifications inside the usable vocabulary.
- **Fixes**
  - Native discovery can have no empirical pool at the requested maximum n-gram length.
    `rnova_native --source AUTHOR_MODULE --destination NEW_BUNDLE` prepares a separate
    module that caps only the impossible upper lengths at the longest native discovery
    mass-tag sequence. It preserves every feasible author sampling decomposition and
    records native sequence/pool counts and requested/effective bounds as
    `RNOVA_NGRAM_EVIDENCE`. It never reads benchmark labels or supplies fallback discovery
    evidence. Install the module only in a new author tree, retain its preparation record as
    `source_preparation.json`, and prepare that environment's `runtime_manifest.json`
    before `freeze-source --rnova-runtime`. These are plain preparation/runtime records,
    not cryptographic receipts. Never patch an active vendored tree.
  - `chmod +x RNovA.sh` — upstream tracks it 100644, harness calls `./RNovA.sh` → rc=126.
  - `FDR_stage1.py` writes `*_rnova_denovo_path_001fdr.csv` but Step4's glob and FDR-stage2 read `*_rnova_denovo_path_node_path001fdr.csv` → empty concat aborts the run.
  - Bounded the unbounded `while fdr != 0.01` search + index clamp: `FDR_stage1.py` overflows `merged[mid]` on Phaeodactylum / Candidatus-endoloripes / H.-sapiens; `FDR-stage2.py` separately on Vigna-mungo (crashing *after* SeqFiller, wasting the run).
  - `run_isolated.sh` injects `SCANS=` per spectrum via awk — metaptcm MGFs lack SCANS and PathSearcher's title-dot-split fallback hits `UnboundLocalError: scan`. The archived standalone HLA worker also stripped blank lines (decoy parser reads them as peaks → `float('')`).
  - `Inference_Sequence.py`: drop empty entries from `candidate_amino_acids.split(';')` — empty top-k gives `".;Y;"` → `float('')` crash; added `fw.flush()` + progress logging (buffered writes make multi-hour runs look hung).
  - `run_isolated.sh` stages one species MGF into a `mktemp -d` because RNovA writes `decoy_mgf/` into the read-only source dir.
- **Discrepancy (measured 2026-08-25)** `batch_size: 1` is set by `setup.sh:168`, but the vendored
  `RNovA_SeqFiller_Inference/configs/train/train.yaml` on disk reads **128**. The published
  `predictions/RNoVA` is the **batch=1** set (it differs from `predictions/RNoVA_b128_backup`,
  which is a complete batch-128 alternative: 9/9 species on nine_species). The earlier note that
  batch=1 "degrades mod-aware metrics vs batching" does **not** hold for peptide recall on this
  cell — batching is *worse*, uniformly across all nine species:
  b1 0.5288 vs b128 0.4808 mean peptide recall, **−4.79 pp for batching** (per-species deltas
  −2.7 to −7.5 pp; the b1 figure reproduces the suite's recorded 0.5322). So the published
  setting is the favourable one for RNoVA, not a handicap. `predictions_b1/RNoVA` remains a
  partial side copy (3/0/2/1/1 CSVs) and is not the source of the published numbers.
  Batch size joins GPU architecture as a decode-affecting execution setting for this method.
- **Historical five-species v0.8.3 rerun** array `5567307`: `p.hpcl91`, one
  `h100_pcie_2g.20gb` slice, 8 CPUs and 64 GB per species, five tasks capped at
  four concurrent. The launcher wrote the isolated staging cell `five_v083_deleaked`;
  the historical `promote_rnova_five_v083.py` run checked exact MGF/CSV row counts and
  recorded file hashes for all five species before one directory rename published
  outputs as canonical `five_deleaked`. The current producer records paths/sizes instead.

## Bootstrap uncertainty

### PTM reference-annotation repair

The PTM builder uses full modified-residue mass equivalence only for stratum
assignment. It must not substitute a modification name on an unchanged backbone:
E-derived and Q-derived pyro-Glu have the same modified-residue mass but different
mass deltas. Original row annotations are preserved during materialization.

The derived PTM holdout references also contain internal-M shifts that the upstream
Sage importer named `Met->Hse@M^Any_C-term`. The original search specified an
unrestricted M mass shift; the importer chose the terminal-only name using mass,
residue, and UniMod-ID ordering without enforcing terminal context. For the approved
repair, internal instances retain their recorded site and the explicit annotation
`MassShift:-29.992806@M`, without claiming Hse or Met→Thr chemical identity.

`repair_ptm_references.py` stages explicitly selected, annotation-only changes to the
derived Arrow/HDF references before publication. Original inference MGFs, saved
predictions, alphabet contracts, spectra, precursors, and row order stay unchanged.
The repair manifest records old/new annotations and file paths; historical MGF `SEQ`
labels are not authoritative scoring references. No spectra are excluded.

Scoring selects this evidence explicitly through `DatasetCell.reference_repair`
or `--reference-repair`; proximity to a repaired directory never authorizes a
substitution. A claimed pair must satisfy every declared target-row assertion, the complete
raw opportunity count, and ordered precursor identities. Unpatched rows and unclaimed pairs
retain strict chemistry checks. Producer and source-shard paths are retained in metrics and
cache provenance; these records do not authenticate bytes, file sizes or timestamps.

Campaign postprocessing creates a new `products/config` layer selecting that
repair record. It does not edit the registries or `campaign.json` used by native
inference; native records continue to reference their original inputs and controller.

Native saved truth is a diagnostic, not the scoring target. Its historical unknown
tokens retain their position/count during the saved-contract check. An additional
equivalence check permits fully resolved saved tokens to match numeric reference
annotations only when token counts and each position's mass agree at the persisted
alphabet's precision. Unknown tokens cannot supply evidence for that mass check.
All scored references still come from the strictly validated original/repaired HDF.

### Current resampling and cache contract

- **Sampling unit:** the default is the I/L-normalized peptide backbone, not an
  individual spectrum. Every spectrum for a sampled backbone receives its
  multiplicity, preserving repeated-spectrum dependence and paired model draws.
  Spectrum resampling remains an explicitly named conditional diagnostic.
- **Estimands:** primary point estimates remain spectrum-weighted. Equal-backbone
  sensitivity estimates are reported separately rather than silently changing the
  denominator. Joint macro analyses reuse shared backbone draws across strata.
  Default runs use 5,000 replicates and seed 42; bundle metadata records the actual
  selection, resampling unit, cluster counts, and producer.
- **Statistics:** peptide and amino-acid precision/recall, plus recall at a
  retrospectively selected empirical-FDR threshold where supported. These are not
  prospective calibration or biological-validation claims. RNoVA does not expose
  empirical-FDR metrics; native confidence is retained for PR diagnostics.
- **Intervals:** percentile limits can exclude the observed point estimate.
  Renderers draw those limits independently, without clipping or recentering them.
  Nonestimable statistics remain NaN with explicit status and support counts;
  an absent successful replicate is not evidence for a zero-width interval.
- **Alignment:** schema-9 caches retain the exact ordered HDF target population.
  Ordinary MGF/HDF alignment requires matching chemistry, localization, charge,
  and precursor identity, including when the row counts happen to agree. Only an
  explicitly selected repair record passing the scientific checks permits its declared
  annotation changes. AlphaNovo predictions use persisted `spec_idx`; competitors
  use retained zero-based raw-MGF positions. Target identities use residue masses
  independently of a model's tokenizer.
- **Evidence:** caches record inputs, saved alphabet contracts where applicable,
  scoring producers and selected reference-repair evidence. Output-schema-3 NPZ/CSV/JSON bundles
  retain shared seed/resampling-unit/model/replicate records and scientific target/backbone
  reconciliation, not file-content digests. `target_row_sha256` identifies already-decoded
  ordered target mass rows; it does not authenticate an input file. After changing inputs,
  manifests, producers or source shards, explicitly regenerate caches and downstream products;
  same-path changes do not invalidate reuse automatically. `bootstrap_metrics.py` commands
  `build-cache`, `build-registered-cache` and `build-registered-cache-group` rebuild caches;
  grouped drivers are `bootstrap_cache_group_array.sbatch` and `bootstrap_group_array.sbatch`.
- **PSM tables:** the authenticated parsed-table disk cache is removed. Read the requested
  columns from the source table; no persistent digest database or stat/mtime trust substitute
  is used.
- **Figure 2 iteration cache:** plot-ready data may be reused for layout-only iteration.
  Use `--refresh-data` after changing upstream data, configuration or producers; lightweight
  cache records do not detect same-path changes. Rebuild HLA normalization first with
  `uv run --no-sync python -m experiments.immunopeptidomics.shared.warm_prediction_cache --refresh`
  (or `load_top_beam(refresh=True)` for a selected prediction directory).
  Both cached and refreshed renders run the full scientific evidence audit before loading plot data.
  Set `ALPHANOVO_FIGURE2_OUTPUT_DIR` to the approved output directory; the renderer and repair
  publication worker use that same directory for `fig2.pdf`, `fig2.png`, backups and publication
  records. Relative overrides resolve from the repository root in repair workers. Keep the input
  registry, suite, HLA campaign and binding/core overrides from the selected generation.
- **Figure 2 motif labels:** `N` reports only the paired spectra contributing to the
  displayed motifs. Panel titles omit eligible-population totals and retention
  percentages; the underlying population accounting is unchanged.

### Historical spectrum-conditional publications

The following publications predate the current contract and are not reusable
evidence for the repaired campaign:

- **Rebuild evidence (2026-09-03)** grouped cache array `5844942` completed all 94 dataset/species tasks and wrote 1,070 schema-4 model caches. Group array `5844949` completed all 94 spectrum-bootstrap bundles; pooled job `5844950` rebuilt the non-tryptic five-species regime. Scoring array `5845666` refreshed all four registered cells before the 6,312-row master table and 860-row PTM interval table were published.
- **Figure 2 producer refresh (2026-09-04)** array `5866583` rebuilt the five `five_deleaked`
  species bundles and job `5866584` rebuilt the pooled non-tryptic bundle with bootstrap producer
  `c3602f129fc330eb4a5cd0ba8a2fd5520061b079fe2b770a8a0417dbe469dedc`; render job `5866608`
  passed the provenance and layout checks and published the PDF, PNG, and audit tables under
  `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/`.
- **Historical Figure 2 iteration cache.** Earlier renders used a content-addressed ZIP and
  producer/source/payload digests under
  `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/cache/`.
  That authentication scheme is removed. The current explicit refresh behavior is described
  above; the historical digest manifests are not current cache-validity requirements.
- **References**: the draw and its intervals are the ordinary non-parametric
  bootstrap and percentile method (Efron & Tibshirani, *An Introduction to the
  Bootstrap*, Chapman & Hall, 1993); the multiplicity encoding is the standard
  frequency representation of a resample (Davison & Hinkley, *Bootstrap Methods
  and Their Application*, Cambridge University Press, 1997).

## Precision-recall bands

- **Scope:** pointwise 95% bands on the precision curves exported by
  `report.py` and `species_precision_curves.py`. The default resampling unit is
  the I/L-normalized backbone, with paired draws and explicit species strata.
  A grid point is estimable only with complete replicate support; unsupported
  regions remain NaN rather than being connected or filled. Bands are pointwise,
  not simultaneous, and captions state that distinction. Replicate settings and
  support counts are recorded with each result.
- **References**: replicate curves are interpolated onto the observed grid
  before per-point quantiles are taken, which is vertical averaging with
  bootstrap pointwise intervals (Fawcett, *Pattern Recognition Letters*
  27(8):861-874, 2006, doi:10.1016/j.patrec.2005.10.010). For confidence
  intervals on precision-recall curves specifically see Boyd, Eng & Page,
  *ECML PKDD*, LNCS 8190, 2013, doi:10.1007/978-3-642-40994-3_29. Linear
  interpolation between operating points is not exact in PR space (Davis &
  Goadrich, *ICML* 2006, doi:10.1145/1143844.1143874); the band is built on the
  `n_points` threshold grid rather than on sparse operating points, and tied
  abscissae collapse to a min/max precision envelope, which widens rather than
  narrows it. The residual bias is not quantified.

---

## Publication race pages

Species/stratum races preserve one global row order and paginate when their
height would exceed `plot_settings.max_figure_height_mm`. The report's stack
exporter emits `_stackN` PDF/PNG pairs, each with its own legend, metric
denominator, row range, and explicitly cell-wide availability context. Point
estimates and confidence intervals are partitioned together; no strata are
omitted. When refreshing a previously unpaginated atlas, retire its superseded
unsuffixed pair only after validating the new pages and report links, then
rebuild the compositing bundle.

## Supporting tool envs

The retained PXD006939 motif panels use the licensed NetMHCpan-4.2 and
NetMHCIIpan-4.3 runtimes, vendored on the pool and put on PATH rather than managed
by pixi. They are supporting predictors, not de novo competitors, and have no
benchmark rows.

Historical supporting environments for PeptDeep, MHCflurry, MHCnuggets, BigMHC and
FragPipe, together with MixMHCpred, MixMHC2pred and DIA-NN workflows, are no longer
active HLA producer recipes. Their completed outputs remain historical artifacts.
