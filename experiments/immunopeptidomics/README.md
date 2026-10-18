# PXD006939 HLA benchmark

This directory retains the PXD006939 **HLA-I and HLA-II** comparison used by the benchmark suite
and current Figure 2: reference ingestion, input staging, native inference/adaptation, PTM-aware
scoring, reference-backbone recovery, length panels and paired motif panels.

The separate IFN-gamma and A375 studies, additional dataset pipelines, augmented FASTA searches,
checkpoint comparisons, legacy standalone RNoVA HLA scoring, extra predictor comparisons and external
motif-atlas analyses have been archived outside the active source. The PTM benchmark and the complete
Figure 2 dependency chain remain active. Existing shared datasets and published results are unchanged.

## Retained workflow

1. `shared/PXD006939/build_gt.py` reads the existing Chong-2018 reproduction and its published
   construction-time holdout. It preserves reference modifications and sites; it does not select a
   new training split or run a new database search.
2. `shared/campaign.py`, `shared/input_evidence.py`, `shared/convert_slice.py` and `shared/hdf_to_mgf.py`
   freeze the declared runs and supply every reference-labelled spectrum to each model. Existing
   input files cannot silently define a smaller evaluation cohort.
3. Native model runners in the
   [shared baseline runtime](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/20261016T115324Z/README.md)
   and `shared/external_to_predictions.py` preserve spectrum identity, saved token
   semantics and unresolved emissions. Baseline campaign orchestration lives in
   that runtime; local `../benchmark/repair_products.py` builds scored products.
4. `shared/eval_model.py` and `shared/novor.py` produce PTM-aware same-spectrum metrics.
   `shared/search_recovery.py` reports unique reference-backbone recovery from matching PSMs;
   it does not perform an augmented search.
5. `hla_1/` and `hla_2/` produce the current length and motif panels. Figure 2 assembly is
   `../benchmark/compositing/render_fig2.py`. `render_panels.sbatch` renders the standalone
   retained panel families.

The class-I motif population uses NetMHCpan-4.2 reference binder membership. Class-II motifs use
NetMHCIIpan-4.3 binding cores. Those separately installed licensed predictors remain required;
MHCflurry, MHCnuggets, BigMHC and the removed predictor-comparison environments are not required.

## Cohorts and interpretation

The benchmark uses the previously declared run lists, not every available raw file and not the
intersection of successful predictions. Scoring selects the existing held-out reference rows within
those runs. The HLA-I length panels additionally use reference lengths 8–11 aa.

Missing predictions remain recall misses. Invalid or unresolved emissions remain precision errors.
Correctness uses PTM-aware mass equivalence at the configured tolerances, not exact chemical identity
or experimentally established PTM localization. Backbone agreement is a separate diagnostic.

The source holdout was constructed for MetaPTCM `v0.8.3_holdout10`. That source-level exclusion alone
does not certify a particular checkpoint's training, initialization or selection independence;
checkpoint-linked records and selection exposure must be assessed separately. Binding-predictor
agreement is computational plausibility, not experimental binding validation. See
the [benchmark guide](../benchmark/README.md#what-the-results-support) for the evidence boundaries.

## Configuration and regeneration

`HLA_CAMPAIGN_CONFIG` selects explicit PXD006939 references, frozen cohorts, native/prediction
paths and saved AlphaNovo alphabet contracts. Both `hla1_pxd6939` and `hla2_pxd6939` are supported.
No inferred run intersection or default AlphaNovo vocabulary may replace those inputs.

See [shared workflow instructions](shared/README.md), [HLA-I producers](hla_1/README.md),
[HLA-II producers](hla_2/README.md), and [reference construction](shared/PXD006939/README.md).
Generated artifacts belong in configurable ignored staging directories or the explicitly approved
shared publication directory, never in the source tree.
