# PTM holdout: fixed vocabulary versus independent discovery

**Evidence status (2026-09-18):** the current repair campaign has terminal primary native
outcomes for all 75 PTM strata and separately completed all-75 pooled native inference and
scoring. The current pooled-versus-primary comparison and publication remain pending;
the result table and publication receipts below are explicitly historical 2026-09-09
artifacts, not repaired results. No audit of a validation census establishes complete checkpoint-training or
model-selection independence: 6,727 of 140,343 PTM spectrum memberships overlap the recorded
v0.8.3 validation census, while the joint checkpoint's full selection lineage remains unverified.

This experiment compares AlphaNovo's saved fixed-vocabulary predictions with RNoVA predictions whose candidate
vocabulary is discovered independently within each PTM stratum. It measures the complete discovery-and-sequencing
workflow under the benchmark's existing grouping. The protocol was established on 2026-09-09; execution records
remain in [the historical experiment run](/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite/outputs/ptm_fixed_vs_discovery_20260909.LFnuwz/).
Its historical figures, comparison tables and provenance are in the
[shared PTM directory](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/).
The 2026-09-09 experiment reused saved AlphaNovo and other baseline predictions; the current
repair campaign instead binds its explicitly selected fresh native outputs. Neither the old
publication receipts nor rescoring old predictions supplies fresh native inference evidence.

Independent per-stratum discovery is the primary comparison because it lets RNoVA discover candidates relevant
to each prepared input under one uniform policy, without abundant modifications in other strata consuming a
shared top-three candidate budget. The trade-off is less discovery evidence per run, including failures on
sparse inputs. Pooled discovery instead tests transfer of one shared vocabulary across strata and remains a
separate sensitivity analysis. This choice defines our comparison; it is not a claim about the authors'
recommended benchmark configuration.

## Comparison scope

The input is the registered `ptm_holdout` cell at
`/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/curated/ptm_holdout_v083_full`.
Its metadata defines 75 materialized strata with at least 3 PSMs, capped at 5,000 PSMs per stratum. All 75 belong
in the supplementary inventory (`min3`); the main PTM display (`min200`) uses the 58 strata with at least
200 PSMs. Both displays derive from the same all-75 primary inventory. The display threshold does
not determine which inference runs are attempted or which failures are disclosed.

AlphaNovo's fixed decoder vocabulary represents all 75 strata. Its evaluation measures sequencing on the
prepared peptide-backbone cohort with that vocabulary already available; checkpoint-training and selection
independence remain unverified. It does not establish discovery of previously unknown
modification chemistry. An `unsupported` vocabulary label can apply to other fixed-vocabulary baselines; it
does not describe AlphaNovo on this cell. RNoVA's `open` label describes its discovery mechanism, not a guarantee
that any particular target modification reaches its final candidate list.

Reference annotations were used to construct the modification groups. A spectrum carrying multiple
modifications can occur in multiple strata, so per-stratum PSM counts overlap. This grouping enriches each
discovery sample for a reference-defined modification and must be disclosed when interpreting the results.
Shared benchmark preprocessing and existing precursor hypotheses are retained. Reference sequences and PTM
identities are used for construction and scoring; they must not supply RNoVA's candidate residues or guide
candidate revisions. Discovery independence means independence between these prepared stratum inputs.

## Uniform RNoVA protocol

For every stratum, use the existing pinned native runner and the same candidate policy:

1. Run PathSearcher and discovery stages once on the full stratum MGF. Each stratum has its own pin, discovery
   evidence, and vocabulary. Stage-five chunks, if used, share that stratum's completed pin.
2. Retain the native internal 1% target/decoy path-quality filter. This selects evidence for discovery; it does
   not filter final peptide predictions.
3. Keep `USE_UNIMOD=false` and `TOPK_PTM=3`. Preserve the author's base residues and numeric top-three discovery
   candidates. Retain supported named residues actually observed in the same filtered stage-four filled
   sequences, using the existing [candidate-retention implementation](/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite/experiments/benchmark/rnova_candidates.py).
4. Keep native SeqFiller batch size one and the pinned decoding configuration. Record the hardware and runtime
   identities. Choose execution resources by throughput and correctness of execution, without selecting them
   by benchmark accuracy.
5. Score every raw stage-five spectrum row. Do not run native stage six or apply a final peptide FDR threshold.
   Do not publish RNoVA empirical-FDR metrics or FDR bootstrap statistics. Native summed token Q-scores remain
   available for precision–recall diagnostics.

Named-residue retention is a documented local repair at the discovery-to-decoder boundary: numeric top-k
extraction otherwise omits named residues already recognized upstream. It neither injects the stratum's target
PTM nor expands to all entries in a reference modification catalog. Preserve candidate lists, discovery rows,
named-residue evidence, and input/runtime/output hashes. Apply this policy to all strata without per-stratum
top-k tuning, manual target additions, or selection between alternative predictions.

The existing runner explicitly handles zero accepted discovery paths: it records empty discovery evidence and
continues with the base-residue vocabulary. That is a valid completed run if stage five subsequently completes
and its output passes validation. An actual discovery or inference error, including a failed nonempty-path
clustering run, remains **unavailable**, with its stage and reason recorded. Missing or partial output must not
be replaced with fabricated blank predictions or numeric zeros. A validated completed run with no matching
peptides has a genuine zero recall; missing the target PTM from its discovered vocabulary does not make that
completed result unavailable.

## Current repair campaign evidence (2026-09-19)

The campaign root is
`C=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full`.
The earlier `C/product_generations/final-trusted-publication` generation and its
`trusted_products_temp_alias` controller were retired before trusted publication.
The successor producer and destination are `C/controllers/editable_count_products/source`
and `P=$C/product_generations/editable-count-publication`. They retain
`C/native_selections/hla-identity-cache-recovery.json` without additional native inference.
The intervening `identity-cache-publication` generation is also retired: its scorer
attempted to open dangling aliases for the four authenticated unavailable native runs.
Scoring, export and coverage now exclude those aliases while retaining every reference
stratum. Primary RNoVA coverage remains partial, 71/75, rather than falsely complete.
Its HLA phase also exposed unintended editable-package synchronization by a nested
`uv run --frozen` in a test. Execution now disables synchronization, and scoring and
export reuse the current interpreter. The
[exact-byte restoration proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/exact_runtime_metadata_restoration_proof.json)
records recovery of the three changed metadata files to their original receipt-bound
identities without rewriting receipts. Failed original-control shards require fresh
executions; completed controls remain required.
The intervening `available-native-publication` generation was then retired before
publication after a real vector-export check found outlined sample-count labels.
The shared count-label renderer now preserves ordinary editable text with a white
background. Its [before/after rendering proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/editable_count_rendering_proof.json)
does not replace actual artwork checks on the final emitted panels.
All 140 replacement HLA runs have completed with fresh receipts; see the
[native recovery completion proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/hla_recovery_completed.json).
The [final-validator coverage proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/final_validator_selected_cohort.json)
covers all 2,096 available successor receipts under the preceding frozen verifier.
The retired `identity-cache-publication/inventory.json` contains exactly 2,100 selected
executions, with 2,096 available and the same four declared RNoVA limitations; it does
not certify the failed scoring phase or the new generation. The successor plan is
complete, with source revision `2c1197c89395495a674774a944206945ba0b320f`. All 26
final-source control transactions have validated their 2,096 declared receipts; see the
[completion proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/editable_count_final_controls_complete.json).
The [fresh inventory completion proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/editable_count_inventory_complete.json)
confirms the same 2,096 available executions and four authenticated limitations.
The [complete-cohort comparison](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/full_verifier_equivalence_v4.json)
reports `exact_resolved_payload_equivalence`, covering each available receipt exactly
once per side. Its timing observations are not controlled speedup estimates. The
[current complete-cohort declaration](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/full_equivalence_declaration_v4.json)
binds all 110 original transactions and all 26 final-source transactions to the new
plan. Completed original controls were retained, and metadata-only failures were
re-executed without changing their original cohorts or dropping receipts. Jobs and scheduler
transitions belong in `P/submissions.json`. Both publications require complete
equivalence, the normal primary product gate, and an actual CLI check that normal
computational validation passes while `--require-held-out` rejects missing lineage.
Postprocessing and publication remain pending, not certified results.

The editable-count generation then failed at coverage aggregation, before publication,
because a prediction-directory lookup preceded the model/cell applicability check.
The [preserved failure record](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/editable_count_coverage_failure.json)
records the cancelled publication descendants. The repaired lookup passed a
[read-only smoke on the actual selected cohort](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/actual_selected_coverage_smoke.json):
all applicable pairs were complete except the authenticated 71-of-75 RNoVA PTM pair;
the four limitations were neither imputed nor removed from its denominator.
A fresh frozen product generation is required because the aggregation module is part
of the scoring fingerprint. This does not change the verifier or replace its accepted
complete-cohort comparison.

The applicability-correct successor completed fresh scoring (47 complete pairs, eight
not applicable, and only the declared 71-of-75 RNoVA PTM pair partial), both HLA
evaluations, and every registered 5,000-replicate bootstrap. It then failed before
publication when NetMHCIIpan omitted two `DRB1*04:04` ground-truth peptides containing
unsupported selenocysteine (`U`). The
[binding failure record](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/applicability_binding_failure.json)
preserves the failed command and completed upstream products. The repair retains
unsupported peptides as explicit unscored rows with missing rank/core and a residue
reason; it never converts, imputes, drops, or calls them nonbinders. A
[real NetMHCIIpan smoke](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/unsupported_residue_real_smoke_proof.json)
preserved all 580,370 unique rows, including exactly those two explicit unscored
ground-truth peptides. Binding and motif producer changes require one further frozen
successor before publication.

The following frozen attempt exposed a separate performance defect: HLA evaluation
and bootstrap each used approximately one core. The user authorized cancelling that
unpublished attempt and replacing the serial coordinators. The
[cancellation record](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/serial_product_chain_cancellation.json)
preserves its state. The replacement uses bounded processes for disjoint HLA
model/reference evaluations and spectrum-bootstrap groups, plus bounded per-allele
binding commands; one parent still owns each aggregate and provenance receipt. The
[parallel repair proof](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/parallel_product_repair_verification.json)
includes real process-level executions and the integrated regression evidence.
No partial product from the cancelled generation is promoted into its successor.

Monodelphis is reserved for validation and no longer belongs to any benchmark/test
metric, aggregate, bootstrap, panel or publication receipt. Its completed native
predictions remain private validation inputs and are not restaged as test aliases. The
superseded panel/publication chain was cancelled before execution; the
[boundary record](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/monodelphis_publication_boundary.json)
binds that transition. This changes the cross-species test cohort only; the 75-stratum
PTM inventory, its four RNoVA method limitations and the separate pooled PTM
sensitivity remain unchanged.

[`C/verification/selected_native_terminal.json`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/selected_native_terminal.json)
is the pre-cutover terminal snapshot: 2,096 completed tasks and four unavailable
scientific RNoVA PTM limitations among 2,100 selected executions. It does not certify
current validity after the verifier change. The dependency audit found that the legacy
knapsack generation binds the worktree verifier for 140 InstaNovo/InstaNovo+ HLA runs.
The user authorized recomputing exactly those runs with a frozen cache producer.
The replacement plan and pre-execution successor declaration preserve all scientific
inputs, checkpoint bytes, decoding settings and native cache arrays; the other 1,960
execution references remain unchanged. See
[`hla_recompute_authorization.json`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/hla_recompute_authorization.json).
[`identity_cache_recovery_declaration.json`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/transaction-optimization/identity_cache_recovery_declaration.json)
authenticates that exact replacement scope, frozen cache producer and unchanged array bytes.
Old executions, receipts, cache generations and retired preparations remain intact.
The HLA recovery does not change the primary PTM availability: 71 RNoVA strata
completed and the following four remain unavailable:

| Primary RNoVA stratum | Input spectra | Retained discovery paths | Longest mass-tag sequence |
| --- | ---: | ---: | ---: |
| `dileu4plex_t` | 103 | 8 | 4 |
| `dileu4plex_y` | 148 | 1 | 2 |
| `dileu4plex_k` | 2,905 | 30 | 5 |
| `dimethyl_any_n_term` | 3,446 | 18 | 5 |

Each fails stage-four discovery because its nonempty evidence cannot reach the native empirical
null's minimum n-gram length of six. The exact selected tasks, inputs, terminal statuses and logs
are content-bound in
[`native_method_limitations-v4.json`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/verification/rnova-method-limitations/native_method_limitations-v4.json).
They are scientific native-method limitations, not infrastructure errors, completed zeros, or
permission to invent fallback evidence. Primary metrics and pooled-minus-primary differences
for these strata remain unavailable/`NaN`; pooled predictions never replace them.
Schema-7 admission is limited to these authenticated failures; infrastructure errors, partial
outputs and unlisted failures still block publication.

The repaired native n-gram preparation caps only impossible upper lengths at the longest
observed mass-tag sequence, retaining every feasible author sampling decomposition. It does
not relax the minimum length of six, supply fallback evidence, or use reference labels.
Consequently the historical 34-failure inventory below is not the current availability count.

### Separate all-75 pooled sensitivity

The fresh sensitivity root is `S=C/pooled_rnova_sensitivity`, not the primary product root.
Its [`pool_verification.json`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/pooled_rnova_sensitivity/pool_verification.json),
[`pin_verification.json`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/pooled_rnova_sensitivity/pin_verification.json),
[`decode_verification.json`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/pooled_rnova_sensitivity/decode_verification.json),
[`scatter_verification.json`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/pooled_rnova_sensitivity/scatter_verification.json)
and [`score_verification.json`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/repair_campaigns/repair_20260916T221101Z_full/pooled_rnova_sensitivity/score_verification.json)
record completed pool construction, native discovery, raw stage-five decoding, scatter and scoring.
The pool contains 114,019 effective inputs from 114,018 physical spectrum identities and maps
back to 140,343 membership rows across all 75 strata. Deduplication uses physical identity
plus effective precursor mass and charge, preserving the one distinct precursor hypothesis.
Removing `SEQ` makes this sequence-annotation-blind discovery, not reference-label-free cohort
construction: the prepared groups and source precursor hypotheses remain reference-derived.

One shared vocabulary is transferred to all strata under the same internal 1% path-quality
filter, numeric top-three plus observed supported named-residue policy, and SeqFiller batch size
one. Complete raw stage-five rows are scored without native stage six, final peptide FDR,
RNoVA empirical-FDR metrics or FDR bootstrap statistics. Fresh pooled metrics are at
`S/scoring/benchmark/metrics/RNoVA_ptm_holdout.csv`, with their scoring provenance and PSM
evidence bound by `score_verification.json`.

The retired comparison is `S/comparisons/identity-cache-publication/plan.json`.
The declared successor is `S/comparisons/editable-count-publication/plan.json`, bound
to the completed new primary product plan and the completed pooled score evidence.
Its output is the sibling `pooled_vs_primary.csv`, never a retired plan's destination.
The publisher requires the explicit successor `--comparison-plan`. Comparison and the
separately labelled publication/reproduction bundle remain pending; native and score
completion alone does not certify either. The separate
bundle must retain exact regeneration commands and required-input paths, separating primary
native results from pooled native-cache/manifest evidence. It does not require or create
inference or figure-generation receipts. It must not mutate Figure 2 or include HLA search outputs.
These metadata and scientific checks do not establish held-out independence, prospective FDR
or biological validation.

## Historical execution and discovery outcomes (2026-09-09)

The historical [execution amendment](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/execution_amendment.json)
recorded the throughput-based switch for the 72 new strata to four full H100 allocations with private MPS
servers. Each allocation runs at most two independent discovery processes, followed by at most six decoding
processes. Each decoding process reads its stratum's complete staged MGF; this execution uses neither pooling
nor chunking. Spectrum-count balancing assigns every new stratum to exactly one allocation. The three validated
reused strata (`acetyl_k`, `oxidation_m`, and `phospho_s`) retain their recorded H100 20 GB MIG provenance.
Cancelled partial MIG outputs are preserved separately and are not completed results. Earlier full-H100/MIG
comparisons showed minor sequence and score differences, so this execution change does not imply byte-identical
predictions. The hardware choice follows prior utilization measurements without changing the candidate policy
or selecting outputs by accuracy. Per-stratum logs record failures while independent strata continue; any
failure makes the packed job exit nonzero.

The final discovery-stage outcome on 2026-09-09 was valid candidate pins for **41 of 75 strata**, including the
three reused strata. These strata contain **104,933 of 140,343 spectrum membership rows** in the
[full input inventory](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/inputs.tsv); the counts include repeated
membership of a spectrum in different strata. Native discovery failed for the remaining **34 strata containing
35,410 rows**. Within the main display's 58 strata, **35 reached decoding**, covering **104,870 rows**, and
**23 remained unavailable**. These counts describe discovery-stage outcomes; completed stage-five validation
and publication are recorded below.

The historical [frozen unavailable-stratum inventory](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/unavailable_strata.json)
recorded 30 failures from missing n-gram pools and four from maximum reductions over empty null-model length
bins (SHA-256: `46a7886bfd00371c1b5c5f23a0a3d264d4be4ea15e938ed8210c3a19f3c51c06`). Some failed inputs contain
mass-difference paths at least eight steps long and meet the native clustering length threshold. However, the
native null sampler requires a nonempty pool for every n-gram length from 6 through 15, and its construction
fails before clustering can complete. The four empty-bin failures have no path reaching the minimum n-gram
length of six. That historical execution preserved its frozen method and disclosed these failures as
unavailable rather than changing thresholds, supplying fallback evidence, or substituting pooled predictions.

## Relation to the RNoVA literature

The inspected [2025 preprint, section 2.3](https://assets-eu.researchsquare.com/files/rs-6950964/v1_covered_71fcfe6c-c662-499a-90c0-12573ecb24cb.pdf#page=9)
describes its ProteomeTools PTM comparison using supplied PTM amino acids. Section 2.1 describes a separate open
workflow in which candidate masses are selected and interpreted from discovery evidence before SeqFiller is
rerun. Our automated discovery-and-sequencing comparison therefore answers a different question from sequencing
with known candidates. The preprint supports this distinction; this note does not claim that the final
published methods were fully inspected.

The upstream [standalone workflow](https://github.com/zqq66/RNovA/blob/master/workflow.py) defaults to three
numeric PTM candidates, while the [README worked example](https://github.com/zqq66/RNovA#quick-start-end-to-end)
passes ten. This experiment retains the established explicit top-three policy uniformly; it does not present
that setting as the only configuration shown upstream. The local
[runner documentation](/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite/experiments/benchmark/envs/rnova/README.md) describes the retained internal filter, candidate repair, and raw
peptide scoring policy.

## Metric interpretation and sensitivity analysis

Use the shared mass-aware scorer against the authoritative HDF references. Peptide recall uses all reference
spectra in the stratum; peptide precision uses the scorer's emitted-prediction denominator. Empty and incorrect
predictions remain in the recall denominator. A peptide match requires equal nonzero sequence lengths and all
residues to match under NOVOR cumulative-mass alignment: less than 0.5 Da cumulative deviation and less than
0.1 Da per aligned residue, as implemented in [the shared metric](/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite/alphanovo/utils/metrics.py).

These scores measure mass-consistent sequence recovery. A match alone does not establish a unique PTM name,
chemical structure, or isomer identity. In particular, a fixed baseline can sometimes obtain a mass-equivalent
match without representing the named target modification. Keep decoder-capability labels separate from metric
values and disclose unavailable strata and their spectrum counts beside aggregate comparisons.

### Independent units and estimands

The primary point estimate is **spectrum weighted**. Its uncertainty resamples I/L-normalized
peptide-backbone clusters, paired across models; the same backbone receives the same resampling
weight wherever it occurs in overlapping strata. This does not change the mass-NOVOR endpoint.
Report **N spectra and B distinct backbones** together. `B < 32` is a visible low-effective-sample
warning, not an inference/discovery eligibility threshold. Undefined, degenerate, insufficient-unit,
or incompletely supported intervals are unavailable (`NaN` with a status), never point-width CIs.

**Backbone-balanced** sensitivity gives each distinct backbone equal weight rather than each
spectrum. It is a separate estimand, exported in `ptm_estimand_sensitivity.csv`; its point does not
inherit the spectrum-weighted interval. The executed audit illustrates why: `phospho_y` has 241
backbones, spectrum recall 0.8066 and backbone-balanced recall 0.21447; `dileu4plex_s` has only six
backbones despite 432 spectra. These are audit-era examples, not repaired result claims.

Equal-stratum macro comparisons require the same explicitly listed stratum cohort for all models.
Use `bootstrap_macro_group` with one joint backbone stream, not permutations of independent
stratum replicates. Incomplete cohorts retain their full availability inventory and no comparable
macro point or bounds. A prespecified common subset is a distinct, clearly named estimand; never
silently intersect available strata. A completed zero is numeric zero; unavailable RNoVA stays NaN.

The panel loader verifies bootstrap source lineage and agreement with current scored points
(allowing only the master table's four-decimal rounding). Percentile bounds may legitimately
exclude the point; they are drawn at their actual endpoints, never clipped toward the point.
Training-support/performance association is descriptive rank correlation only: modification
strata share spectra and backbones, so independent-observation Spearman P values and their Holm
adjustment are not valid inferential evidence.

### Checkpoint capability evidence

Capability means decoder representability, not training independence or demonstrated chemical
identification. The generated `ptm_checkpoint_capabilities.csv` binds the model's current configured
checkpoint path, modification, endpoint and capability, with training independence **unverified**.
The runtime vocabulary must be re-audited when replacing any checkpoint; the model family name is
not evidence for a different checkpoint. Existing fixed-support mappings are the pinned runtime
decoder inventories in `ptm_holdout_panels.py`, not inferred from benchmark scores.

| Registered checkpoint | Capability evidence / endpoint |
| --- | --- |
| AlphaNovo `joint_bidirectional_epoch08.ckpt` | Persisted alphabet from the pinned joint-decoder source and registered alphabet contract; supported-modification sequencing, not unseen-chemistry discovery. Audit checkpoint SHA-256 `72c0a11c7212a254e87ac7431b9232346b1ec730dfa34014a1b68b71fba616e0`. |
| InstaNovo `instanovo-v1.2.0.ckpt`, InstaNovo+ `instanovoplus-v1.1.0.ckpt` | Pinned decoder common tokens plus phospho S/T/Y; known-candidate sequencing. |
| Casanovo `casanovo_orbitrap_v5-2-0.ckpt`, PiPrimeNovo `model_massive.ckpt`, AdaNovo `ckpt_1.ckpt`, ContraNovo `ContraNovo.ckpt`, RefineNovo `refineNovo_massivekb.ckpt`, PiHelixNovo `pi-helixnovo_massivekb.sanitized.ckpt`, PiHelixNovo2 `pi-helixnovo2_massivekb.sanitized.ckpt` | Pinned baseline decoder common-token support, not general discovery; consult residue/position-specific runtime mapping. |
| ModaNovo `modanovo_model.ckpt` | Common tokens, phospho S/T/Y and explicitly mapped expanded tokens; still fixed-vocabulary sequencing. |
| InstaNovo-P `instanovo-phospho-v1.0.0.ckpt` | Author [InstaNovo-P notebook](https://github.com/instadeepai/InstaNovo/blob/main/notebooks/InstaNovo-P.ipynb) specifies phospho S/T/Y and knapsack beam 5; training independence not certified. |
| PrimeNovo-PTM `PTM_Phosphorylation.ckpt` | Pinned [author README](https://github.com/PHOENIXcenter/pi-PrimeNovo/blob/3bdb1db911eee571dcc2fbd9f831372331bf4ef1/pi-PrimeNovo-PTM/README.md) describes LUAD-2020 phospho fine-tuning; config token B is a **mass-only** 79.9663-Da token, not chemically localized Phospho@S/T/Y support. Conflicting paper descriptions do not certify independence. |
| RNoVA staged component checkpoints | Discovery-plus-sequencing under the frozen per-stratum candidate policy, not a fixed all-PTM alphabet. Candidate inclusion is an observed discovery outcome, not guaranteed support. |

For RNoVA, publication provenance must include the policy frozen **before scoring/inspection of
reference performance**, candidate pin, candidate list, stage-four filtered evidence and named-token
retention evidence, input spectrum universe, source/runtime/checkpoint identities, and hashes.
The historical amendment is evidence of the documented policy, not by itself proof that each run
obeyed it. Missing chronology or candidate evidence is explicitly unverified. Reference labels may
define the cohort and scoring target but must never add candidates, revise a pin or select a winning
candidate policy. Known-token holdout and open discovery must remain separate endpoint labels.

Preserve the historical 2026-09-08 [pooled-discovery campaign](/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite/outputs/rnova_open_ptm_20260908.lQpWnQ/)
separately from the fresh sensitivity documented above. Pooled discovery transfers one vocabulary and
predictions back to strata; the primary comparison discovers a vocabulary independently in each stratum. Report these
protocols consistently across their full inventories. Do not choose the better protocol per stratum, replace a
failed primary run with its pooled prediction, or select individual spectra across runs. When a spectrum occurs
in several primary strata, score each copy under its own stratum's vocabulary without choosing a winning copy.

Validate source identities, complete spectrum-row alignment, scoring provenance, and failure status before
refreshing PTM metrics, bootstrap intervals, and panels. The current primary product consumes its declared
native selection; neither historical inference reuse nor fresh scoring alone repairs absent inference
receipts. Keep pooled sensitivity and independent-discovery evidence separately identifiable.

## Historical publication status and artifacts (2026-09-09)

The following publication evidence and numeric table describe the historical release, not the current
repair campaign. The current evidence and pending comparison are identified above.
The model-colour and support-type keys were subsequently separated within the historical PTM figures that
encode support with symbols.
The support key uses three columns, below the model key on narrow panels and beside it on wide
figures. This presentation update preserves the scored values and intervals. Its
[artwork audit](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/legend_artwork_audit.json)
records the refreshed comparison panels; the training-support figures and Figure 2 are unchanged.

On 2026-09-09, stage-five validation and metric replacement completed for **41 strata and 104,933 spectrum
membership rows**. Their 41 prediction CSVs produce 164 raw metric rows: amino-acid and peptide precision and
recall for each completed stratum. The 34 discovery failures remain unavailable and contribute no numeric
metric value. The metric audit confirmed that all 6,172 unaffected master-table rows are unchanged.

The [actual artwork audit](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/publication_artwork_audit.json)
passed all 20 refreshed PDF/PNG pairs. They save at their authored dimensions, remain within the artwork size,
font and stroke bands, and meet the required ink fill at 300 dpi. The AlphaNovo support data and statistics CSVs
are byte-identical to the previous outputs. Full-suite bootstrap finalization, report regeneration and the
compositing bundle are complete. The [publication verification receipt](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/publication_verified.json)
records successful verification at **2026-09-09 11:53:45 UTC**, including 3,847 protected files. Unaffected metrics,
bootstrap draws and Figure 2 are preserved.

The historical [full pooled-versus-per-stratum comparison](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/pooled_vs_per_stratum.csv)
retains all 75 strata, with the per-stratum metric and difference fields blank for its 34 unavailable results.
Its AlphaNovo fixed-vocabulary values are unchanged. The following **2026-09-09 historical** RNoVA examples include
both increases and decreases in peptide recall; independent discovery does not improve every result. One
uniform per-stratum candidate policy was applied throughout, with no selection of whichever protocol scored
higher. Zeros in this table denote validated completed runs with no mass-matched peptides.

| Stratum | Pooled peptide recall (%) | Per-stratum peptide recall (%) |
| --- | ---: | ---: |
| `nitro_y` | 79.67 | 0.00 |
| `phospho_y` | 72.58 | 0.00 |
| `oxidation_m` | 60.76 | 58.98 |
| `hydroxyisobutyryl_k` | 0.00 | 58.71 |
| `gg_k` | 0.00 | 51.03 |
| `phospho_s` | 0.00 | 41.58 |
| `cysteinyl_c` | 0.00 | 38.25 |

- [Validated prediction inventory and provenance](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/validated_manifest.json)
  and [unavailable-stratum reasons](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/unavailable_strata.json).
- [Main PTM panels, at least 200 PSMs](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/ptm_holdout_v083/)
  and [supplementary panels, at least 3 PSMs](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/ptm_holdout_v083_all/).
- [Multiple fixed-vocabulary composite](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/compositing/ptm_holdout_v083_composite_recall_precision_head_to_head.pdf)
  and [AlphaNovo-versus-RNoVA composite](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/compositing/ptm_holdout_v083_composite_recall_precision_alphanovo_rnova.pdf).
- [AlphaNovo training-support figures and tables](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/ptm_support_performance/)
  and [preserved pooled-sensitivity artifacts](/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite/outputs/ptm_fixed_vs_discovery_20260909.LFnuwz/preserved_pooled_ptm.tar).
- [Benchmark report](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/report/index.html)
  and [compositing bundle](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/report/compositing/README.md).
