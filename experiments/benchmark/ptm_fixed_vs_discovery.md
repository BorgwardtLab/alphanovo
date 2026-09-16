# PTM holdout: fixed vocabulary versus independent discovery

This experiment compares AlphaNovo's saved fixed-vocabulary predictions with RNoVA predictions whose candidate
vocabulary is discovered independently within each PTM stratum. It measures the complete discovery-and-sequencing
workflow under the benchmark's existing grouping. The protocol was established on 2026-09-09; execution records
remain in [the experiment run](/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite/outputs/ptm_fixed_vs_discovery_20260909.LFnuwz/). Final figures, comparison
tables and publication provenance are in the [shared PTM directory](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/).

The comparison updates the PTM results. Existing AlphaNovo and other baseline predictions are reused with their
recorded inference settings. The species and HLA results used by Figure 2 are outside this change.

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
in the supplementary inventory; the main PTM display uses the 58 strata with at least 200 PSMs. The display
threshold does not determine which inference runs are attempted or which failures are disclosed.

AlphaNovo's fixed decoder vocabulary represents all 75 strata. Its evaluation measures sequencing on held-out
peptide backbones with that vocabulary already available. It does not establish discovery of previously unknown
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

The [execution amendment](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/execution_amendment.json)
records the throughput-based switch for the 72 new strata to four full H100 allocations with private MPS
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

The [frozen unavailable-stratum inventory](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/unavailable_strata.json)
records 30 failures from missing n-gram pools and four from maximum reductions over empty null-model length
bins (SHA-256: `46a7886bfd00371c1b5c5f23a0a3d264d4be4ea15e938ed8210c3a19f3c51c06`). Some failed inputs contain
mass-difference paths at least eight steps long and meet the native clustering length threshold. However, the
native null sampler requires a nonempty pool for every n-gram length from 6 through 15, and its construction
fails before clustering can complete. The four empty-bin failures have no path reaching the minimum n-gram
length of six. We preserve the frozen method and disclose these failures as unavailable: we do not change its
thresholds, add a fallback for nonempty discovery failures, or substitute pooled predictions.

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

Preserve the completed [pooled-discovery campaign](/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite/outputs/rnova_open_ptm_20260908.lQpWnQ/) as a separately
labeled sensitivity analysis. It discovers one vocabulary across a deduplicated pool and transfers predictions
back to strata; the primary comparison discovers a vocabulary independently in each stratum. Report these
protocols consistently across their full inventories. Do not choose the better protocol per stratum, replace a
failed primary run with its pooled prediction, or select individual spectra across runs. When a spectrum occurs
in several primary strata, score each copy under its own stratum's vocabulary without choosing a winning copy.

Validate source identities, complete spectrum-row alignment, scoring provenance, and failure status before
refreshing PTM metrics, bootstrap intervals, and panels. Reuse existing AlphaNovo and other baseline inference
outputs; refresh their derived scoring artifacts only when required by the shared provenance contract. Keep
the pooled sensitivity artifacts and the independent-discovery results identifiable in the experiment record.

## Publication status and artifacts

The model-colour and support-type keys were subsequently separated within the PTM figures that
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

The [full pooled-versus-per-stratum comparison](/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/ptm_holdout/pooled_vs_per_stratum.csv)
retains all 75 strata, with the per-stratum metric and difference fields blank for the 34 unavailable results.
Its AlphaNovo fixed-vocabulary values are unchanged. The following RNoVA examples include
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
