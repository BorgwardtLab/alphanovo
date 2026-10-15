# Metaproteomics explorations

All metaproteomics processing is database-free: typed files, bounded Arrow sorts
and joins, and NumPy file indexes use existing dependencies. Processing scratch
and benchmark files belong in private `/tmp` or another user-private directory.
Completed scientific artifacts retain their canonical shared destinations.
When publication crosses filesystems, completed bytes pass through a private
directory with mode `0700` on the destination filesystem before an atomic rename.
Processing and spill files remain in private scratch.

Search-result ingestion applies the entrapment rule to every search condition:
retain reported `psm.tsv` `Probability >= 0.99` before peptide deduplication or
best-PSM aggregation. A peptide report contributes only with qualifying PSM
support. The shared predicate lives in `alphanovo.utils.entrapment`; nominal FDR
and the configured AlphaNovo candidate score remain separate. Old database
artifacts and pre-filter cohorts require a fresh build from bound inputs.
`outputs.anchor_anplus_cohort --search-arm uhgp90` freezes the filtered
augmented population; `--search-arm uhgp90_standard` freezes its independently
rescored standard comparison. Each view retains the same immutable original
search graph and measured qualifying counts for every search condition.

Match high-confidence AlphaNovo de novo peptides from Peter's stool
metaproteomics samples against MGnify UHGP-90 v2.0.2, human UniProt
UP000005640, and cRAP. Target and shuffled-catalogue counts are descriptive
coincidence controls. None of the layer ratios is a formal FDR estimate.

For the Figure 5 search Methods, start with
[Figure 5 search methods and provenance](../../docs/figure5_search_methods.md).
It binds the cohort design, distinct candidate-construction policies, intact
AlphaNovo handling, frozen native settings, acceptance and interpretation to
the actual search generation. The reusable
[DDA workflow](../../docs/dda_search_workflow.md) and
[DIA workflow](../../docs/dia_search_workflow.md) describe their implementation.

The pre-correction intact-input rerun is
`outputs/fig5_intact_searches_20260930T093128Z/`; its accepted augmented reports
are superseded by the corrected native-assignment generations described in the
Methods guide. `summary/CUTOVER.json` identifies the current verified figure
bundle. Historical candidate screening retains its original qualification.

The inclusive `Probability >= 0.99` bundle published on 2026-10-15 uses
`outputs/fig5_probability099_20261015T052800Z/` for its refreshed reporting,
taxonomy and validation. The main figure and both supplements passed scientific,
export and visual checks. The matching provenance directory contains
`REPRODUCE.md`, frozen producer sources, actual commands and independent audits;
the previous canonical bundle is preserved under
`outputs/fig5_previous_canonical_20261015T052800Z/summary/`.

For an acceptance-only refresh of the corrected eleven-search results, use
`figure5_search_results refresh-prepare --source-summary <bound-summary> --run-root <new-run>`,
then `refresh --run-root <new-run> --search <name>` for each search, scoped
`aggregate` commands and `join-results`. This explicit lineage reuses corrected
confidence estimates and row-local native source audits while rebuilding
qualifying PSMs, literal peptide support and peptide source attribution.
It does not rerun searches, rescoring or historical discovery screens.

`figure5_taxonomy_refresh` verifies exact retained observation rows and combines
their immutable owner-local mapping. It recomputes peptide LCAs, source flags,
memberships and completeness; ambiguous invalid-TaxID unions require raw
evidence rather than an inferred absence. `figure5_validation_refresh` projects
completed evidence onto the retained owners and recomputes comparison support
against the filtered reference-only population. Its pooled reuse requires the
original table-identity proof. Incomplete assessment states remain explicit.
All stages process in private scratch and publish completed artifacts only.
Artwork CLIs accept `--scratch-root`; main and validation exports also require
an explicitly supplied existing `--svg-renderer` or `FIGURE5_SVG_RENDERER`.
No extra Python package overlay is used for PDF assembly.

The post-search coordinator is
[`figure5_pipeline.py`](figure5_pipeline.py). It freezes the producer closure
before submission. New plans use Submitit-managed SLURM jobs through `sbatch`.
Compatible sibling assessment batches share one array submission, with a bounded
concurrency cap; profile gates and other stages use ordinary jobs. The coordinator
verifies the effective allocation and releases stages through successful-job
dependencies.
The serialized command uses the frozen source and Python environment, streams
logs and disables automatic requeue. Freezing and submission both import the
actual stage modules and exercise their CLI help in the bound Python environment.
Every imported local producer must appear in `SOURCE.json`; the mapping runner
also requires its native C++ source. Missing dependencies stop submission before
any jobs are queued. Reporting for this generation is recorded
in shared
`provenance/fig5_intact_searches_20260930T093128Z/reports_20260930T151441Z/`.
Its complete four-run pilot gates the other reports; scoped reductions let
reinjection validation start independently of the pooled searches.

From the repository root, inspect that reporting generation with:

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.figure5_pipeline status \
  --plan /fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/provenance/fig5_intact_searches_20260930T093128Z/reports_20260930T151441Z/PLAN.json
```

The downstream validation, taxonomy and artwork coordinator is recorded in
`provenance/fig5_intact_searches_20260930T093128Z/postsearch_20260930T160303Z/`.
It reuses the completed full native-reference adoption and starts fresh
reinjection validation independently; pooled validation and taxonomy wait for
the completed pooled reports. Inspect its initial queue with:

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.figure5_pipeline status \
  --plan /fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/provenance/fig5_intact_searches_20260930T093128Z/postsearch_20260930T160303Z/PLAN.json
```

Every queued generation has immutable `PLAN.json` and `SOURCE.json` records
and a `SUBMITTED.json` journal. Dynamically released child plans have their own
submission journals. New journals bind native Submitit submission scripts and
serialized payloads before allocation verification, including every task returned
by an array submission. Each stage's submission receipt identifies its task,
submission script and serialized payload. Submitit logs combine stdout and stderr.
Full reference partitions and complete owner blocks gate
resource sizing; profiles do not certify absence. The two validation populations
register their final report jobs under a shared producer-bound lock, and the
second registration releases one validation-artwork job after both reports.
New panels and editable assemblies are staged under the search generation's
`artwork/`; the canonical shared `summary/` retains its previous lineage until
the fresh bundle passes scientific and artwork review.

New validation plans use [`figure5_assessments.py`](figure5_assessments.py) to
supervise bounded, isolated single-worker child processes within each allocation.
Worker concurrency and full owner blocks per job are configurable, defaulting to
eight workers and sixteen blocks per array task. Grouping the blocks reduces the
number of scheduled allocations; the array groups compatible allocations into one
submission. A complete middle owner block qualifies execution;
a complete fresh parallel batch then gates the remaining batched fanout. Aggregate
sampled proportional set size (PSS), CPU time, wall time and CPU topology inform
allocation sizing, including a smaller final allocation for the remaining blocks.
This preserves every unit's
scientific outputs and completion certificate. Invalid and incomplete states remain
explicit. Scoped retries reuse only units whose plan, command, native coverage and
artifact identities validate; batch completion certifies execution, not scientific
absence. Existing frozen runs and submitted jobs retain their original execution.
The batching workflow has no measured speedup yet.

For an interrupted taxonomy profile, `figure5_taxonomy profile --profile-output
FRESH_DIRECTORY` reuses the preparation selected by `--output` and writes all
profile artifacts beneath the fresh directory within the same run root. The
destination must not already exist. Historical cache reuse authenticates relocated
preparation bytes, size and modification time while preserving the WORK/SCAN
binding and scientific checks. Keep failed profiles and historical manifests
unchanged. Release the complete scan from the new measured profile with explicitly
bound preparation and aggregate prerequisites; `release-taxonomy` expects the
standard profile path.

New pipeline definitions specify scheduling separately from scientific inputs:
`"placement": {"partition": "p.hpcl94c", "nodes": []}`. Explicitly authorized
CPU backfill selects at most three named co-tenant nodes across `p.hpcl93` and
`p.hpcl8`, with measured CPU and memory headroom. The two co-tenant partitions
share that node budget. Use the smaller `hpcl8` nodes for suitably sized tasks
and validate native-kernel compatibility on their older CPUs before fan-out.
A mixed `p.hpcl94c,p.hpcl93` placement explicitly lets
SLURM choose whichever partition starts first; it is not a preference order.
The mixed node list also includes the permitted CPU-partition nodes.
The submitter verifies the effective partition,
account, CPU, memory, time and node bounds, and rejects GPU requests.
Submitted source snapshots and jobs remain immutable.

For this run, the first pooled-validation child was queued before its
inputs finished because its stage definition depends only on frozen reference
paths. The planning proof binds the exact definition that the existing
preparation job will emit. Every child also waits for the original release job
to verify that definition; a mismatch prevents execution. Scheduler placement
and its tested submitter have separate provenance, while scientific workers
continue to use the original frozen source manifest.
Its 58 submissions and allocation checks are recorded in
`provenance/fig5_intact_searches_20260930T093128Z/backfill_20260930T213500Z/VERIFIED_SUBMISSIONS.json`.
The isolated `hpcl8` compatibility probes live beneath the adjacent `probes/`
directory; their certificates cover native execution of the frozen finite
oracles, while full production blocks still require measured resource profiles.

Any exact, accepted anchor-bag, or generalized mass-equivalent hit maps the row. `matched_any` is
their union. The stages run exact, then bags, then mass only to avoid counting the same
row twice; `matched_by` records the first matching route for diagnostics.

1. **Exact (Rust).** Peter's `fasta_extractor` does memory-mapped,
   Rayon-parallel Aho-Corasick peptide-to-protein matching per source after I/L
   normalization. Its microbial sampled-shuffle diagnostic describes coincidence at
   the exact layer's own score and length eligibility; it is not mixed into the final
   filtered cohort and is not a formal FDR.
2. **Anchor-bag rescue (Python, sharded).** `anchor_bag_map.py search` applies the package's
   `alphanovo.utils.anchor_bag_matcher.anchor_bag_search` to each bounded microbial target
   or composition-preserving shuffled shard. A pattern comes from `sequence_with_bags`;
   its bags are regions the spectrum did not resolve. The sweep runs with **no extra
   anchor floor** beyond what the automaton needs to search. `fold-bags --min-anchor`
   applies the reporting cut afterwards, leaving the full descriptive target/control
   curve across min-anchor thresholds in `rescue_fdr.json`. The target count says how many
   exact-residual rows a model-stated ambiguity can explain. The shuffled count describes
   how often the same patterns match a size-matched catalogue by coincidence.
3. **Generalized mass-equivalent rescue.** `mass-sweep` expands every filtered peptide
   under the same mass-equivalence relation used by `extend_fasta`, separately for
   microbial, human, and contaminant target FASTAs and their size-matched shuffled arms.
   `fold-mass` admits only rows left after exact and bags. Per-source target and control
   counts remain separate and descriptive. This layer tests what a reference can explain
   under mass equivalence; it does not establish an identification.

Both rescue folds fail when either target or shuffled arm is absent or stale. Each mass
arm publishes `COMPLETE.json` last, after the TSV lands atomically. The manifest binds
prediction CSV identities, filters, source FASTA identities, arm, producer digest, output
digest, and row count. A prepared or interrupted sweep therefore cannot read as a measured
zero.

## Artifacts (not committed)

Generated artifacts live under the single shared root
`/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/`.
Search results, mapping inputs, intermediates and run-specific caches retain their
run-directory names beneath `outputs/`; logs, common caches and migration records
use `logs/`, `cache/` and `provenance/`. Temporary processing and benchmark files
use private node-local `/tmp` or another user-private scratch directory.
The sole canonical Figure 5 bundle is `summary/`, not a worktree-local rendering.
External reference inputs remain at their original locations.

Use these exported paths for the examples below:

```bash
export METAPROTEOMICS_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping
export METAPROTEOMICS_OUTPUTS="$METAPROTEOMICS_ROOT/outputs"
export OUTPUT_ROOT="$METAPROTEOMICS_OUTPUTS/metaproteomics_explorations"
mkdir -p "$METAPROTEOMICS_ROOT/logs"
```

Python defaults use this shared tree independently of the working directory.
SLURM workflows take an explicit run `OUTPUT_ROOT`; keep it beneath the shared
`outputs/` directory. Run commands from the source checkout, which is not an
artifact destination.

Supported SLURM wrappers source `slurm/artifact_environment.sh` to retain runtime
caches in the shared tree and create private node-local temporary files. It opens the temporary directory
in the job shell and exposes `/proc/<shell-pid>/fd/9` so forkserver socket paths
stay short. Keep that shell alive and run child steps on the same node; do not
replace the shell with `exec`. Explicit temporary/cache environment overrides
are retained. Native engine builds, build stamps and locks use shared `outputs/`;
the C++ source remains in the checkout.

The following paths are relative to a run's `--output-root`:

```
reference/   FASTA partitions and MANIFEST.json
matches/rust/       exact hit tables and their input-bound MANIFEST.json
matches/MERGE_MANIFEST.json       prediction, reference, exact-hit, filter, code, row, and parquet identities
matches/peptide_matches_exact.parquet       preserved merge output validated before every summary
matches/peptide_matches.parquet             current exact or provenance-bound folded table
matches/anchor_bag/FOLD_MANIFEST.json       pattern, completed-shard, anchor-cut, and output identities
matches/mass/<source>/<arm>/COMPLETE.json  one atomic generalized-mass arm completion
matches/mass/FOLD_MANIFEST.json            all six arms, prior layer, report, and folded-table identities
summary/analysis_runs.csv         every run in the filtered match table, written before DDA
summary/per_sample_summary.csv, per_sample_breakdown.png
PROVENANCE.json       validated merge/fold lineage, layer order, cohort, and summary-output digests
```

A root may reuse a release-specific `reference/` by symlink. Every manifest records
the resolved file identities, so changing the symlink target invalidates downstream
artifacts. Do not reuse `matches/`, `summary/`, `verification/perrun/`, or
`verification/search/` across prediction sets.

Storage relocation is an explicit provenance operation, not a directory rename.
`artifact_relocation` exposes `make-plan`, `inventory`, `verify-copy`, `rebind`
(preview, then `--apply`) and `finalize`; only `finalize --delete-originals`
removes verified originals. Run hashing and transfer stages in SLURM with all
artifact writers stopped. Preserve original manifests and producer snapshots
under shared `provenance/`, and inspect blocking issues before applying changes.
`classify-history` can explicitly archive interrupted checkpoint contracts;
archiving preserves their bytes but does not claim they can resume at a new path.
Recorded execution commands stay unchanged. Relocated execution-file bindings
use `storage_relocation` lineage to connect those commands to the shared files.

The upstream `summarize` command writes `summary/analysis_runs.csv` directly from
the complete filtered match table. DDA searches cannot start from an unbound run
list: the root `PROVENANCE.json` records its digest and row coverage.

The canonical Figure 5 combines **distinct, explicitly labelled populations**:

- **Search yield (panel b, right):** two pooled endpoints retain appended contributions.
  Accepted reference-assigned PSMs decline from 2,543,395 to 2,327,707 (−8.48%);
  appended-assigned PSMs are 0/1,627,295, giving AN−/AN+ totals of
  2,543,395/3,955,002. Separately accepted `peptide.tsv` reports yield
  178,243/183,681 reference-only sequence-ambiguity groups (+3.05%).
  AN− has no appended-only or shared-source groups; AN+ has 171,063 appended-only
  and 263 shared-source groups (171,326 any-appended; 355,007 total).
  Panel headings are **PSMs** and **Peptides**; axis multipliers ×10⁶/×10³
  are in the standalone legend. Peptides retains the sequence-only ambiguity-group
  definition. Each endpoint has a single-line heading: **PSMs – AlphaNovo gains:
  55.50%** and **Peptides – AlphaNovo gains: 99.17%**, showing total gains versus AN−, not
  reference-specific changes. Exact reference and appended counts remain on the bars;
  the separate `AN+ shared-source: 263` panel note is removed, but the 263 groups
  retain their true segment width and count in the standalone legend and caption.
- **Reference building and search (panel a, left):** a compact 3×3 design matrix shows splits A–C
  as rows and four-injection groups A–C as columns. All 12 injections are technical
  injections of the same digest. Group A comprises 1/4/7/10, B 2/5/8/11 and
  C 3/6/9/12. Diagonal **Search (4 injections)** cells identify the four-injection
  search set; the two off-diagonal groups together form the **Reference building
  (8 injections)** set for each split. When the full labels do not fit, cells use
  **S**/**R** with a clearly labelled key spelling out both roles and sizes.
  Matching **Split A/B/C** labels link the matrix and one zero-based percentage
  bar per split. Extensions built from eight injections and from all 12 injections
  are both searched against the **same four-injection search set** for that split.
  The all-12 reference-building set includes those four search injections.
  The bars show **AN-only group yield relative to the all-12-injection extension (%)**:
  **84.6%/85.8%/84.5%**, from **33,591/39,690**, **33,894/39,496** and
  **33,376/39,491** for A/B/C. One all-12 extension FASTA is searched in three
  independently rescored four-injection groups with the frozen search settings.
  A dashed **100%** reference marks equal yield; baseline and absolute-count bars
  are omitted.
  Accepted I/L-normalized sequences retain the literal PSM/modified-ion/peptide
  acceptance intersection. One common grouping covers observed sequences across
  all splits and all three search conditions, using the same symmetric unmodified
  single-/di-residue mass-equivalent rules as b, with observed intermediates only
  and no directional deamidation. Within each split/search population, any member
  with a reference/shared or unresolved assignment excludes the whole group from
  AN-only. Attribution retains primary and alternative accession assignments,
  with known reference precedence. Split counts are unions, not sums of
  per-injection counts. All-12 reference building includes the search
  injections and recomputes retention over all observations; it is not a guaranteed
  upper bound. Ratios compare identification yields, not identical-ID recovery or
  accuracy. Global 1% report filters do not establish additions- or group-specific FDR.
  The original incomplete exhaustive-reference assessment remains qualified;
  this comparison does not resolve it. Underlying counts and baseline-relative
  statistics remain in the bound data.
- **UHGP clustering evidence (validation supplement e):** a separate all-accession appended population
  (196,777 peptides) yields 11,625 eligible peptides with exact UHGP-100 support and
  verified exact-match absence from the full baseline. Verified cluster omissions number 5,486 (47.2%);
  3,624 (31.2%) additionally have distinguishing local fragments and a completed
  screen with no compatible baseline explanation. The flow explicitly nests
  11,625 → 5,486 → 3,624; both shares use all 11,625 eligible peptides, not only
  interpretable comparisons. Thirty reference-compatible cases are separate, not
  subtracted from 3,624. Unresolved/nonqualifying peptides are not called absent.
  These are descriptive tiers, not formal causes, all-additions claims or subset FDR.
- **Named-rank resolution, source groups and taxonomy (main c/d/e):** only completed
  UniRef100 hits enter the 251,195-peptide denominator. Main c reports
  domain 164,500 (65.5%), phylum 137,774 (54.8%), class 127,592 (50.8%), order
  110,980 (44.2%), family 101,178 (40.3%), genus 71,604 (28.5%) and species 36,164
  (14.4%). The wheel uses the 137,774 phylum-placed subset.
  Rank rows measure named-assignment coverage (`assigned_peptides`/`assigned_percent`
  in `fig5_taxonomic_resolution.csv`), not disjoint deepest-LCA `n_peptides` bins;
  rows must not be summed. Every percentage uses all 251,195 hit peptides.
  All three retain the original accepted-PSM-derived I/L-normalized cohort of 434,557
  sequences, including 194,348 with any appended primary assignment, rather than
  panel b's accepted-peptide-report ambiguity groups.
  Broad root/cellular LCAs remain a source category; incomplete/no-hit cases are
  preserved in the input table, not classified as biological absence. Viral peptides
  without a named phylum remain in the source denominator but not the wheel.

The full cohort design and existing descriptive within-cohort Jaccard plot are
assembled as `summary/fig5_supplementary_workflow/fig5_workflow_jaccard.{pdf,svg,png}`
(a/b). The design preserves technical (12 runs), workflow (15), intra-individual
(11) and inter-individual (10) groups. Each run contributes to multiple pairs;
Jaccard is intersection over union, not held-out validation or independent
biological replication. Unlettered components and provenance are recorded in
`panels/` and `MANIFEST.json` within that bundle. Historical Jaccard-only exports
remain in `summary/context/`. Named-rank resolution is main c as
`summary/panels/fig5_resolution.*`; source-percentage bars are main d.
The self-contained validation supplement contains cross-fit design (a), exact plus
additional-compatible full-length recovery (b), the linked literal alignment (c)
and measured spectrum (d), and the nested clustering flow (e) from the separate pooled
experiment. It does not repeat main a's gains. One of 1,048,443 accepted reinjection observations
has unresolved reference-comparison ownership in fold B: accepted counts and positive
support remain, but that comparison cannot certify exhaustive non-recovery.

The wheel retains rank-specific support in parent and pooled nodes; it is not a
species-only chart and does not assign the entire hit cohort to displayed branches.
The separate historical GTDB preview remains spectrum-weighted and labels that unit.

The historical per-run workflow compares provenance-bound UHGP-90 + human + cRAP
searches over the same run cohort. `AN-` reads `uhgp90_standard`; `AN+` reads `uhgp90`,
which appends that run's AlphaNovo sequences. The current main assignment panel instead
uses preserved pooled accepted-PSM counts and accepted peptide reports. In the per-run workflow, `extend_fasta`
screens sequences against the catalogue first, and the `uhgp90` space
adds a depth-two generalized mass-equivalent screen (`screen-depth2` shards over the pooled appended set,
`merge-depth2-screen`; `build-fasta` and `per-run` drop every entry the merged table reaches),
so every appended entry is absent from the catalogue up to two composed substitutions by
construction. New generations inherit directional deamidation reversions from the package:
predicted D/E can match reference N/Q, but not the reverse. Historical searches retain
their original no-deamidation provenance. Every `uhgp90` search, pooled
and per-run, runs without ProteinProphet and filters at PSM, ion and peptide level.
Panel b displays both accepted PSMs and sequence-only ambiguity groups from the
separately accepted peptide reports; no searches, FDR calculations or acceptance
filters were rerun for this display. In the artwork, **reference** means the
UHGP-90 + human + cRAP search FASTA, not the UniRef100 taxonomy search.
PSM source categories derive from primary `Protein`: `a|alphanovo` denotes an
appended entry; other non-decoy primary assignments denote reference.
For groups, these flags are OR-combined across observed members within each search.
Reference-only, appended-only and shared-source are disjoint categories;
shared-source means both assignment types within a search, **not search overlap**.
Alternative `Mapped Proteins` accessions do not determine these categories.

Ambiguity groups are connected components over the union of observed I/L-normalized
accepted `peptide.tsv` IDs from **both** searches. Edges use the existing symmetric
unmodified one-local-substitution rules (<0.02 Da per edge), excluding directional
D→N/E→Q reversions. No unobserved intermediates are introduced. All 377,602 nodes
and 16,714 edges were independently audited. Connected chains can require multiple
steps, span more than 0.02 Da and merge fragment-distinguishable peptides.
These are sequence-only sensitivity counts, not corrected unique-peptide truth;
there is no spectrum verification or newly estimated group-level FDR.
Counts and the independent audit are recorded in
`outputs/fig5_mass_equivalence_count_20260928T080932Z/RESULTS.json` and `AUDIT.json`.

Panels c–f keep their original PSM-derived normalized-sequence partition: any
appended primary assignment in any run puts a sequence in the appended bucket,
even if another run assigned it to reference. All AN+ spectrum owners still
contribute to its taxonomy. These source/taxonomy populations are not migrated to
panel b's peptide-report grouping. The comparison is descriptive, with no
inferential statistic or causal explanation for the endpoint divergence.

CLI summaries use one source partition: `microbial`, `human`, `contaminant`, `shared`,
`unmatched`, and `unsearchable`. A row matching two or more reference partitions is
`shared`. Those prediction-attribution summaries and `attribution.py` are separate
analyses, not the source of Figure 5's biological groups. The figure no longer exports
the old `fig5_attribution_tiers.csv` or `fig5_attribution_controls.csv`.

The taxonomic hierarchy uses the common NCBI ancestry of compatible reference hits
under the recorded mapping model. Genus sectors nest within phylum sectors; species
identity is the NCBI taxid, not a matched display name. Sector order, width and radial
distance are layout only, not abundance. Paired outer bars count reference-only and
appended-assigned AN+ peptides on one log1p scale, with exact counts in their labels.
A separate source-colour strip classifies the common LCA's valid NCBI ancestry as
bacteria/archaea, plants, fungi, human, viral, other eukaryotes or unresolved. It does not
use a representative hit or name heuristic. Plants are a taxonomic group, not proven
dietary origin; ambiguous or incomplete common ancestry may remain unresolved.
When an independent AN- comparison has been performed, `*` marks species detected in
AN+ but not detected in that comparison, not an FDR-controlled discovery. Reference
assignment in AN+ is not evidence of AN- species support. The marker is established
before food/display subsetting. AN+-only package remapping leaves comparison flags
nullable and unknown, and omits these stars and their legend entry.
The `*` marker does not establish biological absence of an organism.

```
summary/FIGURE_LAYOUT_PROVENANCE.json  explicit mapping model, population, input graph, producers and outputs
summary/FIGURES_PROVENANCE.json      optional depth-two workflow v5 input/output provenance
summary/fig5.pdf                    main: held-out changes, pooled assignments, resolution, source groups, taxonomy and left-column food panel (a–f)
summary/fig5.svg                    editable vector artwork
summary/fig5.png                    300 dpi raster
summary/fig5_preview.png            preview derived from the publication raster
summary/fig5_legend.*               standalone taxonomy, contribution, primary-assignment and held-out keys
summary/fig5_taxonomy_legend.*       retained standalone key for the unchanged species supplements
summary/panels/                    individual unlettered main panels
summary/panels/fig5_resolution.*    main c; original UniRef-hit named-rank resolution
summary/context/                   preserved historical Jaccard-only exports
summary/fig5_supplementary_workflow/  full four-group design a + descriptive Jaccard b, separate legend, unlettered panels and MANIFEST.json
summary/fig5_supplementary_validation/  portable source, frozen inputs/style, uv dependency lock, captions and a–e artwork
summary/fig5_supplementary_validation/artwork/panels/clustering_evidence.*  unlettered nested evidence flow, assembled as supplementary e
summary/fig5_species_contributions.csv  resolved species with disjoint catalogue/appended counts and nullable independent AN- markers
summary/fig5_species_contributions_by_run.csv  the same contributions within each AN+ run
summary/fig5_identifications_by_run.parquet  preserved AN+ sample/norm memberships and archived Jaccard input
summary/fig5_peptide_sources.csv    complete-hit attribution categories, unique counts and hit-cohort denominator
summary/fig5_taxonomic_resolution.csv  retained complete-hit named-rank counts
summary/species_by_sample_legend.*  standalone depth-fill and dot-size legend for both species-by-sample supplements
summary/species_by_sample_nbt.*     supplement: distinct peptides per species per run, as a heatmap
summary/species_by_sample_dots_nbt.*  the same matrix as dots: dot radius is log count, colour is phylum
summary/species_by_sample.csv       the matrix behind both, drawn species plus the pooled tail
summary/prediction_conversion_nbt.*  supplement: share of appended search-space entries with run-level peptide support; prediction_conversion.csv has per-run counts
summary/analysis_runs.csv           complete filtered cohort, produced upstream and bound by PROVENANCE.json
summary/fig5_search_assignments_uhgp90.csv  preserved pooled AN-/AN+ PSM counts and legacy PSM-derived sequence counts; only the PSM endpoint feeds current panel b, not its legacy sequence counts
summary/resolved_floor_legend.*     standalone legend for the resolved-position-floor data panel
summary/RESOLVED_FLOOR_PROVENANCE.json  resolved_floor_provenance/v1 producer, input graph, and exact output-family identities
```

The species supplements count distinct AN+ peptides identified in each run, rather than
a canonical/de novo union or pooled-search-supported predictions. Peptide support must
come from that run's accepted AN+ results. The composite pools distinct peptides
across the cohort into one taxonomic containment hierarchy, so it cannot show whether
a clade is represented in every run or concentrated in one deep run. Rows are the species
holding most of the species-resolved signal. Columns are runs grouped by arm. Cells are
distinct peptides on a log scale, and the stacked marginal bar splits each run's depth
into the drawn species and pooled tail. Read a cell against that run's depth rather than
treating counts across runs as abundance-normalized. The drawn species, pooled count,
and each run's depth are root-specific and land in
`summary/species_by_sample.csv`; `figures.py` logs the per-rank resolution
shares. The heatmap uses one phylum strip; the dots use the same phylum colours.
Broad taxonomic groups and phyla share a single key rather than redundant colour tracks.
Neither species panel embeds its depth or dot-size key. Use
`species_by_sample_legend.{pdf,svg,png}` with either panel. The revised main has
separate categorical keys in `fig5_legend.{pdf,svg,png}`; the quantitative tree
bar ruler remains with the main taxonomy wheel in e, and food-associated bars
form a separate panel f beneath the c/d percentage row in the left column.
The full cohort schematic remains in the workflow supplement; taxonomy containment,
food counts, reference grey, AlphaNovo blue and muted taxonomy palette are preserved.
Panel f shows only blue any-appended counts, and panel b retains both pooled endpoints.
New panels retain authored 5–7 pt Arimo text and publication-band strokes.
The assembled main and validation supplement retain a–f and a–e, respectively,
in separate editable assembly-lettering layers. Individual data-panel files stay
unlettered. PDF/SVG text remains editable, and saving never uses a tight bounding
box to change authored page dimensions.

The initial main/supplement cutover is preserved under
`outputs/fig5_main_supplement_cutover_20260928T070413Z/` beneath the shared root;
the assembly-lettering generation is `outputs/fig5_lettering_20260928T073632Z/`,
the dual-endpoint generation is `outputs/fig5_dual_endpoints_20260928T082055Z/`,
and the label generation is `outputs/fig5_endpoint_labels_20260928T083516Z/`.
The taxonomic-resolution restoration generation is `outputs/fig5_taxonomic_resolution_20260928T084241Z/`:
it restored main e and appended validation supplement e while preserving a–d.
The reinjection-matrix generation is `outputs/fig5_reinjection_matrix_20260929T063338Z/`:
it updates panel b's title and gain wording, removes only its shared-source count
note, and adds panel c's design matrix above unchanged gain/loss results.
Main a/d/e/f, including e's 251,195-peptide denominator, and the entire portable
validation supplement a–e are retained. The supplement remains native 122.73 mm
wide, with no panel or text scaling during assembly.
The compact-row generation is `outputs/fig5_compact_reinjection_20260929T064956Z/`.
It packs panel c's lower gain/loss rows and matrix-to-results gap from measured
text height rather than stretching the results to fill the available slot.
Fonts, net-marker sizes, counts, other panels and the standalone legend are unchanged.
The top-count generation is `outputs/fig5_top_counts_20260929T065754Z/`.
Panel c places loss counts above the bars, level with gain counts, and pulls
the result rows and lower axis label upward. Row spacing reserves one count-label
line plus the measured net-marker height; fonts, markers and counts are unchanged.
The raised-row generation is `outputs/fig5_raise_lower_row_20260929T071313Z/`.
The composite moves d/e, their titles and their letters upward together beneath
b/c, leaving one measured text line of clearance. The source assembly layout
sets `lower_row_gap_text_lines`; final letter coordinates are written to
`main/artwork/assembly/layout.json`. Standalone panels, counts and caption are unchanged.
The explicit-label generation is `outputs/fig5_explicit_fold_labels_20260929T072001Z/`.
Panel c spells out **Held out**/**Discovery** in the matrix and **Fold A/B/C**
beside both matrix and result rows. Measured horizontal insets fit these labels
without shrinking text or enlarging the panel; the legend and captions match.
The held-out-total generation is `outputs/fig5_heldout_totals_20260929T073010Z/`.
Panel c replaces gain/loss bars with paired baseline/expanded totals, net-increase
percentages and baseline-retention annotations. The design matrix remains; the
lower d/e row follows the revised height with the same measured clearance.
The current main producer derives and checks matrix groups against the frozen
`previous_canonical/fig5_supplementary_validation/data/folds.json`, bound by
`provenance/INPUTS.json` within the current generation. Full run identifiers remain
in that frozen input; original outcome counts remain in the frozen `per_fold.csv`.
The matched denominator is bound by `main/source/matched_discovery_inputs.json`.
Canonical panel a source tables are under `summary/data/fig5_matched_discovery_*`.
Each generation's `PRESERVATION.json` binds its `previous_canonical/`; earlier
manuscript deployments additionally bind `previous_paper/`. The live
`summary/FIGURE_LAYOUT_PROVENANCE.json` binds current
outputs, and `summary/CUTOVER.json` records publication lineage. The earlier preview
remains retired under the initial revision, not a second canonical supplement.
Historical generation paths and archived provenance are not rewritten.

The preceding main generation is `outputs/fig5_matched_all12_20260929T115254Z/`.
It changes only panel c's denominator, percentages and associated wording/data,
preserving `outputs/fig5_corner_food_trees_20260929T114041Z/` as its predecessor.
Unrelated standalone panels, companion foods and the entire validation supplement
remain byte-identical; unrelated re-rendered PNG pixels and scientific counts were
also checked. The canonical shared bundle was published without modifying the
separate manuscript repository.
That generation's right column retained the main taxonomy wheel above separate plant (bottom-left)
and animal (bottom-right) food wheels, both within panel f.
The food wheels reuse the main wheel's muted colours and layered bands;
paired grey/blue outer bars encode reference-only/any-AlphaNovo peptide counts
on one shared physical log(1+n) scale across both wheels. Leaf angles encode grouping,
not abundance. Exact food display rows, pooled memberships and source counts
are preserved, as are the complete unpooled companion wheels.
The left rows (a, b/c, d/e) share the measured top and bottom ink edges of the
right column, with the remaining space divided between two equal row gaps.
Left-panel geometry and text sizes are not scaled; original positions are
restored for standalone exports. The compact taxonomy wheel is unchanged.
Its hub is phylum-assigned peptides / all completed UniRef100 hits, as defined
in the legend.
This generation reuses the verified, immutable food catalogue from
`outputs/fig5_food_wheels_20260929T085322Z/`; it does not rerun food selection or LCA.

The preceding main generation is `outputs/fig5_no_schematic_20260929T165435Z/`,
following `outputs/fig5_compact_de_20260929T154004Z/`. It removes the main
technical-replicate schematic and renumbers held-out reinjection a, search yield b,
resolution c, source groups d, taxonomy e and foods f. The circular taxonomy wheel
retains the preceding generation's geometry, 5 pt labels, counts and source encoding.
Wheel labels use scientific phylum names only: Bacillota, Bacteroidota,
Actinomycetota, Streptophyta and Uroviricota, plus pooled taxa. Familiar labels
remain in the separate legend; the bacterial familiar names are earlier
taxonomic names rather than literal English translations. All wheel labels
retain their 5 pt size and clear the hub and sector rim.
The quantitative key reads `Peptide count (log scale)`; its sample bars, ticks
and underlying `log1p` transformation are unchanged. Its caption is right-aligned
before the first sample with measured canvas clearance, without resizing the key.
The hub reads `Phylum identified for / 137,774 peptides` on two lines.
The caption retains the corresponding 54.8% of 251,195 completed UniRef100 hits;
the separate legend states `All mapped peptides: 251,195`. The percentage is no
longer displayed in the hub.
Reference and AlphaNovo pointer labels and lines are omitted; their source colours
remain defined in the separate complete legend. Taxonomic identities, counts and
outer source bars are unchanged; the inner phylum boundary provides measured
clearance around the measured hub disc without shrinking its 5 pt text.
The full four-group design remains in the workflow/Jaccard supplement; main a's
held-out matrix retains the scope of 12 technical injections of one digest, not
biological replicates. Panel f remains beneath c/d at the measured left-column
width without reducing its 5 pt text.
It uses blue AlphaNovo-only horizontal bars, side-by-side plant/animal groups,
independent zero-based linear count axes (plants 0–1,500; animals 0–150),
endpoint ticks and exact counts. Bar lengths are not directly comparable across
the two groups; the caption and standalone legend state this scale distinction.
The comparison row places held-out reinjection a on the left and pooled search yield b
on the right. Renumbering does not change quantitative content.
Panel b uses short endpoint headings, signed one-decimal gain annotations,
rounded M/k segment labels, and explicit units between endpoint ticks.
Panel c uses single-colour, percentage-only rank bars; panel d uses seven directly
labelled source-percentage bars instead of a donut. Broad UniRef LCAs retain their
neutral-grey encoding. Both panels state the completed-hit denominator, and
exact counts remain in captions and provenance-bound source data.
The preceding d/e compaction's recovered height remains allocated to comparisons
and foods. The newly freed schematic height and removed row gap are split equally
among all three remaining left-column rows: comparisons a/b, percentages c/d and
foods f. Each row gains one third; fonts, scientific populations, horizontal scales
and percentage-bar heights remain unchanged, while percentage and food row spacing
increase. The taxonomy wheel and overall main page dimensions remain unchanged.
One shared assembly layout supplies both the food-panel placement measurement
and final lettering, preserving title/letter offsets and the overall page size.
At the no-schematic generation, panel a used one title,
`Held-out reinjection (4 runs/group)`, above group labels A–C. The former duplicate
subtitle and its reserved row were removed. The measured
taxonomy region is preserved independently of this shorter left-panel heading.
Its cell geometry reserves border-stroke clearance, checked in the main drawing
and standalone export, so the rightmost matrix border is not clipped.
The manuscript's pre-existing held-out comparator-prose mismatch remains outside
this display revision (originally panel c, then b, now a).
Any appended primary assignment takes precedence, including shared assignments
within the accepted AN+ search; these are not AN− versus AN+ search counts.
The positive-AN subset contains 81 plants and 50 animals, totalling 4,805 and
362 peptides (5,167 combined). Eight highest-count previously named foods per
group remain visible; **Other plants (73)** contains 1,238 peptides and
**Other animals (42)** contains 65. Every removed named row is pooled, not discarded.
Five plant and nine animal reference-only taxa, all from the pooled tails, are
excluded from f. No new broad food categories, searches or food-association curation
are introduced. The finite FoodOn-linked catalogue does not establish dietary
intake, product identity, species-unique evidence or a food-specific FDR.
Complete R/AN companion wheels and full catalogue tables remain unchanged:
86 plants and 59 animals, with reference-only/AN totals 18/4,805 and 20/362.
`summary/foods/FOOD_PANELS.json` records the compact display and its exact membership;
`summary/panels/fig5_foods.{pdf,svg,png}` exports f's bar panel.
`summary/foods/food_bar_counts.csv` binds each displayed count to its AN-positive
species taxids, including the exact pooled-tail memberships.
Historical generation entries above describe their own layouts, not this revision.

The current panel-a generation is `outputs/fig5_a_an_only_mass_groups_20260929T205735Z/`.
Its `calculate.py` and `group_engine.py` derive consistent groups from the bound
accepted peptide membership; `GROUP_AUDIT.json` reconstructs the components from
all witnessed edges. `render_panel.py`, `preserve_pdf.py` and `export_panel.py`
update only a and its unlettered standalone export. `publish.py` binds the
reviewed main artwork, caption and source tables. No search or acceptance filter
was rerun. Canonical counts and the grouping definition are in
`summary/data/fig5_an_only_mass_group_fractions.csv` and
`summary/data/fig5_an_only_mass_groups.json`. The remaining panels retain the
preceding approved layout and count-colour revisions.

The preceding role-label generation is `outputs/fig5_reference_search_20260929T194135Z/`,
produced by its `main/source/render_main.py` from the existing bound data.
It follows `outputs/fig5_no_schematic_20260929T165435Z/`.
The panel-a role-label revision uses **Reference building and search** as its
heading, **Split A/B/C** for the matrix and bar rows, and **Reference building
(8 injections)**/**Search (4 injections)** as the role key. Diagonal S cells
mark each split's four search injections; the two off-diagonal R groups together
provide its eight reference-building injections. Both the eight-injection and
all-12-injection extensions are searched against that same four-injection set;
the all-12 building set includes the search injections. The bar description is
**Peptide yield relative to the all-12-injection extension (%)**. This wording
revision preserves split membership, 91.7%/92.4%/91.3%, the 100% equal-yield line,
and the existing source counts.
The R/S key spells out both complete roles; injection membership appears above
the matrix columns, and the exact bar description wraps onto two lines at the
existing artwork text size. A lightweight layout draft precedes the final
publication render and its legibility, clipping and preservation checks.

For **layout-only iterations**, preview the published vector artwork before
invoking the full scientific renderer. `layout_preview.py` reads only the bound
SVG, its publication manifest and an edit specification; it does not import the
scientific renderer or load search tables. It supports translations in millimetres,
single-node text edits and group removal without scaling fonts or data geometry.
Use existing SVG IDs, and move a panel's body, title and assembly letter together.
For example, save this JSON beneath the shared root's `tmp/` directory:

```json
{
  "translate_mm": {
    "specificity-panel": [0, 0.5],
    "panel-title:specificity": [0, 0.5],
    "assembly-letter:c": [0, 0.5],
    "provenance-panel": [0, 0.5],
    "panel-title:provenance": [0, 0.5],
    "assembly-letter:d": [0, 0.5]
  },
  "text": {},
  "remove": []
}
```

```bash
ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping
uv run --no-sync python -m experiments.metaproteomics_explorations.layout_preview \
  --changes "$ROOT/tmp/fig5_layout/changes.json" \
  --output "$ROOT/tmp/fig5_layout/preview.svg"
```

Open the SVG directly for visual review. Its JSON sidecar binds the source hash,
generation and edits and explicitly marks it as a draft. Changed source bytes,
unknown IDs, conflicting removals and canonical output paths are rejected.
This path does not generate PDF/PNG or certify clipping, changed text fit or
scientific validity. After the layout is settled, apply it to the producer and
perform the final export and preservation checks once, rather than rebuilding
all unchanged artwork for every draft. Changes to scientific data or plot
construction still require the scientific renderer.

Run `<revision>/main/source/render_main.py` with
`PYTHONPATH="$PWD" uv run --no-sync --with pypdf python …`.
The workflow composite is produced separately by
`<revision>/supplement/source/render_workflow_jaccard.py` with no arguments under
the same uv Python environment, using provenance-bound preserved inputs.
To reconstruct the preceding food generation's catalogue, use
`PYTHONPATH="$PWD" uv run --no-sync python -m
experiments.metaproteomics_explorations.figure_food_catalogue --revision <food-revision>
--verify-lca` with that generation's preserved selection and ontology.
Its default output is the isolated revision candidate; legacy figure commands
reconstruct the older descriptive layout and must not overwrite this generation.
The taxonomic-resolution generation's `supplementary/` directory remains the
portable source bundle deployed to `summary/fig5_supplementary_validation/`;
the current main-only revision preserves that entire bundle unchanged.
For the portable supplement, from any working directory:
`uv run --project <summary>/fig5_supplementary_validation python <summary>/fig5_supplementary_validation/source/render_supplementary.py --output-dir <new-output>`.
System Arimo is required; scientific inputs, style and dependency versions are
bundled. Independent rendering was verified outside the repository with an empty
`PYTHONPATH` and a fresh uv-managed environment. Re-render into a candidate directory,
verify the emitted PDF and geometry, then publish a new provenance-bound cutover.

Panel b's reference categories are independently accepted primary assignments,
not the shared peptide set or a canonical-sequence classification. Reference PSMs
decrease by 8.48% while reference-only peptide-report ambiguity groups increase by
3.05%. The endpoints use different counting units and independently filtered
populations; neither their divergence nor the source partition identifies a causal
mechanism. Shared-source groups must not be interpreted as between-search overlap.

The following food-wheel description records the historical
`outputs/fig5_matched_all12_20260929T115254Z/` generation, not the current main
layout. At that revision, panel f contained separate **plant** and
**animal food-associated wheels** in its lower corners below the main taxonomy
wheel, with the source split for an explicitly reviewed
[FoodOn-backed catalogue](https://github.com/FoodOntology/foodon/tree/9e189e6fa6e5d9ba20dde5885f21d356eddb35ea).
The catalogue matches **86 plant species** (18 reference-only / 4,805 AN peptides)
and **59 animal species** (20 / 362), retaining all original 11 examples.
Exact taxids or scientific-name annotations bind each selected species to its
food-source evidence; neither plant/animal membership nor FoodOn membership alone
is a food classifier. This is a finite catalogue, not an exhaustive edible-species census.

**R** means reference-only assignment within the accepted AN+ search; **AN** means
any appended assignment, including shared-source peptides by precedence.
These disjoint species-resolved peptide counts retain the original PSM-derived
population, not that generation's panel b ambiguity groups or an AN−/AN+ search comparison.
Each main-wheel food has paired variable-length R/AN count bars on a common
physical log(1+n) scale across both wheels, with exact R/AN counts beside each label. Equal leaf slots and
enclosing group sectors encode grouping rather than abundance.
Measured main-wheel tails are explicitly pooled rather than silently dropped.
Complete unpooled wheels under `summary/foods/fig5_food_{plant,animal}_*.{pdf,svg,png}`
retain equal-angle sectors split by within-food R/AN fractions. These companions
and `summary/foods/food_counts.csv` enumerate every catalogue match without an
abundance cutoff. Small counts remain visible; they are not a separate FDR estimate.

`figure_food_catalogue.py` verifies the frozen ontology and exact evidence,
reconciles all species against `species_contribution.species_counts`, and writes
`food_catalogue.csv`, `food_counts.csv`, `food_inventory.csv` and `FOOD_CATALOGUE.json`.
The revision's `main/source/render_main.py` measures and renders the main food
corner wheels; `figure_foods.py` supplies food records and renders the complete
companion wheels. `summary/foods/FOOD_WHEELS.json` binds display membership,
pooled-tail members, source-count bars, complete companion coverage and layout.
The shared `0.6` width preset fills the gap between half-width and one-and-a-half
column artwork, avoiding padded-up standalone food and taxonomy exports.
The full inventory retains unreviewed/unmatched taxa without declaring them non-food;
human, fungi and microbes remain outside these plant/animal wheels. Neither the
source split nor food association establishes dietary intake, product identity,
species-unique peptide evidence or a food-specific FDR.

In the current main, source-percentage bars use the complete-hit denominator. The
taxonomy disc retains phylum hues for containment and separate reference/appended
bars; the source grouping uses the same common-LCA ancestry. Workflow accents,
held-out gains, omission evidence and appended food counts share AlphaNovo blue.
Unresolved material remains neutral grey rather than a competing bright accent.
The main is authored at full two-column width; the supplementary figure and
standalone keys retain their smaller native dimensions rather than being enlarged:

```latex
\includegraphics[width=\textwidth]{fig5.pdf}
```

## AN+ package-rule remapping

`package_mapping.py` remaps the complete accepted **AN+ augmented-search cohort**:
both original catalogue and appended AlphaNovo assignments. It does not select only
AlphaNovo-assigned identifications, add a prediction-score filter, or run AN- mapping.
Frozen evidence-file identities and absolute row offsets preserve every PSM owner;
the preparation verifies spectrum uniqueness and the complete frozen AN+ census.

The provenance, catalogue and taxonomy Python helpers under the checkout's
`outputs/anchor_*` remain source dependencies; they are not generated run data.
Retain those modules and their historical producer snapshots when moving artifacts.
Matching itself uses package functions. The focused `test_metaproteomics_package_*.py`
regressions require the same helper modules.

The explicit model is `package_sequence_composition/v1`. Unlike ordered prediction
rescue below or the native spectrum-constrained mapper, it unions all compatible hits:

- I/L-normalized exact sequences and one-step unmodified mass-equivalent swaps;
- CAM-bearing modified variants generated by the existing package implementation,
  linked to their original modified form rather than every observation of that peptide;
- each observation's own anchor–bag pattern, without expanding bag mass equivalents.

Exact hits do not suppress other modes, and there is no protein-hit cap. Matching uses
`PreparedSequenceIndex` and `PreparedBagIndex`, with the same Aho-Corasick sequence
matching and anchor–bag verification as `peptide_search` and `anchor_bag_search`.
It does not use the custom native spectrum-constrained engine. Native precursor and
mass-interval constraints are not applied. Fully resolved
observations have no bag query; unsearchable bags remain explicitly incomplete rather
than being turned into negative evidence. Positive hits are retained even when another
mode is incomplete, but incomplete or invalid taxonomy cannot certify an all-hit LCA.

Shared sequence queries, modified forms and owner-specific bags are factored in typed Parquet files.
The reducer emits observation outcomes and a union across **all observations** of each
normalized peptide. UHGP-90, human and cRAP presence are kept separately from UniRef100
taxonomy. Catalogue/appended source flags preserve overlap; plotted contribution counts
use the existing disjoint catalogue-only/appended partition.

Large input and provenance work belongs on compute nodes. Submit each of the following
payloads with `sbatch`, from the repository root, with success dependencies between
preparation, scan and reduction:

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping prepare
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping scan \
  --workers "$SLURM_CPUS_PER_TASK"
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping reduce
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_figures
```

The `scan` CLI uses `package_mapping_shared.py`. One isolated coordinator starts a
clean, single-threaded forkserver, which compiles the complete query population once.
Workers inherit read-only integer-valued Aho-Corasick automata and packed query-owner
and composition-verification buffers. They do not load private copies of the complete
index or rebuild an automaton for every reference chunk. A threaded caller is safe:
the caller itself is never forked.

Each worker scans disjoint, whole-record reference partitions, normalizes each chunk
once, and streams all hits to its own bounded Parquet writer. Sequence matching scans
each protein once; composition matching indexes seed occurrences once per chunk and
verifies only patterns whose seeds occur. The coordinator sends partition descriptors,
not protein dictionaries or hit collections, and keeps only a bounded task queue.

Use one single-node, multi-CPU allocation, not one job per partition. Set numerical-library thread
limits to one, let `srun --cpu-bind=none` expose the allocated CPUs, and let the scanner
pin each worker. Start with `--threads-per-core=1`; enable SMT only when a fixed-workload
comparison improves wall time, including startup. Placement fills distinct physical cores before siblings.
For this metaproteomics workflow, prefer `p.hpcl94c` and choose the high-core configuration
by elapsed time, not minimum RAM. Provision ample memory rather than reducing workers
or chunk size just to save it.
Provision memory for one shared index, index-construction scratch and each worker's
reference/verification buffers. Summing worker RSS double-counts shared pages: inspect
PSS/private memory and allocation-level measurements instead.

New CLI scans default to 67,108,864 residues per reference chunk. Query batching is no
longer a scan option because queries are compiled once, not revisited in worker batches.

The verified high-core starting profile on `p.hpcl94c` uses one worker per physical core:
request `--partition=p.hpcl94c --qos=normal --nodes=1 --ntasks=1 --cpus-per-task=192
--threads-per-core=1 --mem=1T` with `sbatch`, then run the following from the project root
inside that allocation. This is a throughput-first resource profile, not a minimum-memory request.

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping scan \
  --workers "$SLURM_CPUS_PER_TASK" --chunk-residues 67108864 \
  --output "$METAPROTEOMICS_OUTPUTS/package_mapping/scan_shared"
```

Use a fresh output directory when changing the engine, settings or producer source.
Historical scans and their source-bound one-shot matcher/scanner files remain unchanged;
the shared path reuses their IO and coverage validation helpers rather than modifying
old completion records. Each new partition binds its shared `INDEX.json`, including the
work identity, query census and index-owner PID. Per-execution files under `executions/`
record construction, worker results and memory snapshots. These snapshots are not
allocation peaks. `query_visits` denotes logical query/chunk coverage for the unchanged
reduction contract, not a count of per-query traversal work.

For a full-query resource probe, repeat `--selected-partition N` for a few partitions.
Its manifest stays incomplete and cannot be reduced. Resume the same output directory
without that restriction for the full scan; compatible completed partitions are reused.
Keep preparation, references, producers, partition grid and chunk size unchanged.
A Parquet file without its matching completion record and shared-index identity is not coverage.
Preparation and reduction require fresh or empty output directories.

`package_mapping_reduce_concurrent` reduces immutable hit shards with the existing
PyArrow and NumPy dependencies. It reads the prepared ownership files, validates
raw hits in batches, externally sorts distinct evidence, and joins owners in
bounded native Arrow blocks. Oversized equal-key groups spill into private
scratch and remain exhaustive. Taxonomy resolution reuses the existing reducer.

Submit from the repository root with `sbatch`, a CPU allocation matching `--threads`,
and private node-local scratch. For example, the payload of an allocation
with sufficient memory is:

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_reduce_concurrent \
  --prepared "$METAPROTEOMICS_OUTPUTS/package_mapping/preparation" \
  --scan-output "$METAPROTEOMICS_OUTPUTS/package_mapping/scan" \
  --output "$METAPROTEOMICS_OUTPUTS/package_mapping/reduction" \
  --scratch-root "${TMPDIR:-/tmp}" --threads "$SLURM_CPUS_PER_TASK" --memory-gb 32
```

`--memory-gb` budgets file sort and join stages; reserve additional memory for
the existing taxonomy resolver. Temporary runs and indexes belong in private
scratch. Outputs preserve explicit Arrow types, including empty populations and
boolean completeness fields. Completion manifests publish after data and
scratch cleanup. Expanded and bounded workflows retain input-bound stage
checkpoints; resume with the same inputs and a retained private checkpoint path.

Node-local checkpoints require the same node and retained directory when resuming.
For retries across nodes, pass a persistent user-private directory as `--scratch-root`.

Use a fresh output directory rather than an existing serial reduction's partial files.
No reference scan or spectral search is repeated. Comparisons against serial results
are local analysis checks, not a separate benchmark framework. Existing jobs and their
figure dependencies are not changed by this command.

Artifacts default to `$METAPROTEOMICS_OUTPUTS/package_mapping/`: `PREPARATION.json` under
`preparation/`, `WORK.json`, partition completions and `SCAN.json` under `scan/`, and
`REDUCTION.json`, `owner_outcomes.parquet`, `peptide_maps.parquet` and
`memberships.parquet` under `reduction/`. `mapping_by_assignment.csv` and the
figure-ready tables are under `figure_update/data/`. Stage logs sit outside fresh
stage directories. Progress defaults to roughly one minute plus stage completions;
the scan aggregates counters in the parent without per-query logging or periodic
rewrites of the growing completion manifest.

Run only the package mapping pipeline and its dependent reduction and figure steps;
no native interim mapping or figure is required. The figure payload verifies the
supplied AN+ identification counts against the prepared cohort and regenerates
scientific tables and artwork directly under `$METAPROTEOMICS_ROOT/summary/`.
Historical layout provenance is retained separately from the replaceable artwork.
The figure adapter verifies the full AN+ population and memberships, records the
package model, and leaves `an_only_species` unknown with
`baseline_comparison: not_performed`. It does not infer new species or absence from
AN- from catalogue assignment. Panel b uses bound search-identification counts;
those counts do not supply an AN- taxonomic comparison. Inspect the regenerated
shared artwork before using it in the manuscript; there is no separate local copy.

### Updating from completed pooled MSFragger searches

`package_mapping_pooled` prepares a changed search cohort without invoking the
historical, cohort-pinned native preparation. Run it on a compute node with explicit
`--launch-root`, `--baseline-root`, `--reference-preparation`, `--output` and
`--workers`. The launch and baseline roots must contain completed pooled augmented
and catalogue-only searches of the same frozen cohort and effective search settings.
It streams both PSM tables, measures spectrum and I/L-normalized peptide memberships,
annotates every retained augmented-search PSM with the existing spectrum helpers,
and constructs the package query/owner graph. It does not substitute Philosopher's
reported peptide count for the normalized distinct-peptide denominator.

The output root contains `INPUTS.json`, the pooled and per-run
`fig5_search_assignments_uhgp90*.csv` tables, per-run evidence, and
`preparation/PREPARATION.json`. Existing scheduler metadata are allowed, but scientific
stage outputs are never overwritten.

`package_mapping_incremental` reuses completed **package-model** reference coverage
for identical query kind, value and searchability. It requires unchanged reference
identities and historical matcher/scanner producers; peptide identity alone is not
coverage. All new owners and modified forms are prepared and reduced afresh.
The shared-index mapper scans only uncovered queries. The historical partition/chunk
grid is retained so cached and new witnesses can be assembled without changing record
identity or multiplicity. `COVERAGE.json` binds disjoint cached/delta query domains;
the final `SCAN.json` explicitly declares composite coverage, not a new full-query scan.

Submit these payloads with `sbatch` and `afterok` dependencies, using a fresh
`NEW_ROOT` beneath `$METAPROTEOMICS_OUTPUTS`. The annotation worker count and scan
worker count must match their respective CPU allocations:

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_pooled \
  --launch-root "$SEARCH_LAUNCH_ROOT" --baseline-root "$BASELINE_ROOT" \
  --reference-preparation "$METAPROTEOMICS_OUTPUTS/package_mapping/preparation" \
  --output "$NEW_ROOT" --workers "$SLURM_CPUS_PER_TASK"
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_incremental \
  --prepared "$NEW_ROOT/preparation" \
  --previous-prepared "$METAPROTEOMICS_OUTPUTS/package_mapping/preparation" \
  --previous-scan "$METAPROTEOMICS_OUTPUTS/package_mapping/scan" \
  --output "$NEW_ROOT/scan" --workers "$SLURM_CPUS_PER_TASK"
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_reduce_concurrent \
  --prepared "$NEW_ROOT/preparation" --scan-output "$NEW_ROOT/scan" \
  --output "$NEW_ROOT/reduction" --scratch-root "${TMPDIR:-/tmp}" \
  --threads "$SLURM_CPUS_PER_TASK" --memory-gb 192
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_figures \
  --prepared "$NEW_ROOT/preparation" --reduced "$NEW_ROOT/reduction" \
  --work "$NEW_ROOT/figure_update" \
  --search-assignments "$NEW_ROOT/fig5_search_assignments_uhgp90.csv"
```

The final command binds the fresh AN-/AN+ identification tables rather than copying
old template counts. Prediction-conversion supplements requiring a separate
prediction-only search are not carried over from the old cohort. Canonical Figure 5,
species panels and shared legends are regenerated in the canonical shared summary;
historical searches and mapping evidence remain unchanged.

### Full-cohort depth-three package-rule expansion

`package_mapping_expanded` extends a completed package mapping without changing its
accepted spectrum owners, normalized peptides, references, or taxonomy. Sequence
rewrites use the package substitution table through three steps. Bag expansion
composes the existing fragment-tolerant bag rules through three steps; it does not
introduce an arbitrary amino-acid substitution table inside bags. The baseline
one-step sequence, original bag, and CAM evidence remains part of every result.
Only exactly equivalent baseline query coverage is reused; every uncovered
searchable alias is scanned against all four references, without a hit cap.

Run these stages in order, from the repository root, on compute nodes:

```bash
python -m experiments.metaproteomics_explorations.package_mapping_expanded prepare \
  --source "$METAPROTEOMICS_OUTPUTS/package_mapping_pooled_20260924T074608Z" \
  --output "$METAPROTEOMICS_OUTPUTS/package_depth3_full_20260924/preparation" \
  --workers 192 --query-groups 32 --memory-gb 1000
python -m experiments.metaproteomics_explorations.package_mapping_expanded scan \
  --prepared "$METAPROTEOMICS_OUTPUTS/package_depth3_full_20260924/preparation" \
  --output "$METAPROTEOMICS_OUTPUTS/package_depth3_full_20260924/scan" \
  --workers 192 --concurrent-groups 8
python -m experiments.metaproteomics_explorations.package_mapping_expanded reduce \
  --prepared "$METAPROTEOMICS_OUTPUTS/package_depth3_full_20260924/preparation" \
  --scan-output "$METAPROTEOMICS_OUTPUTS/package_depth3_full_20260924/scan" \
  --output "$METAPROTEOMICS_OUTPUTS/package_depth3_full_20260924/reduction" \
  --scratch-root "${TMPDIR:-/tmp}" \
  --threads 32 --memory-gb 192
```

Submit through `slurm/29_expanded_mapping.sbatch` using `sbatch`, with
`REPO`, `OUTPUT_ROOT`, and `STAGE=prepare|scan|reduce`. Preparation also requires
`SOURCE_ROOT`, `QUERY_GROUPS`, and `MEMORY_GB`; scanning requires
`CONCURRENT_GROUPS`; reduction requires `MEMORY_GB`. Set matching SLURM CPU
allocations and stage dependencies. The throughput-oriented configuration above
uses 192 physical workers, eight independent indices shared across 24 workers
each, and a 1900 GiB allocation for preparation/scanning. The indices partition
queries, not the accepted cohort. Measure physical-core/SMT throughput before
changing worker geometry; the sequence alias count alone is not a full-index RAM
measurement. All hashing and large-artifact validation stays on compute nodes.

Stages resume only against matching input and producer provenance. Preparation
commits source batches and group routing; scanning reuses completed cells;
reduction commits baseline and per-group typed file stages. Do not edit bound
producer modules while a run is active.

`reduction/depth2/` and `reduction/depth3/` contain owner outcomes, distinct-peptide
maps and taxonomic memberships. Sequence evidence is projected to its original
normalized peptide; bag evidence stays observation-local before the full
peptide-level union. An unsearchable allowed bag expansion makes that
observation incomplete at the corresponding depth: known positive hits remain,
but a complete all-hit LCA is withheld. `COMPARE.json` reports baseline/depth-two/
depth-three rescue counts, completeness changes and rank transitions, separately
for spectra and distinct peptides. More permissive matches are not independent
evidence of biological novelty or a calibrated false-discovery rate.

### Bounded short-bag option 3 with owner-local precursor filtering

`package_mapping_bounded` retains the complete accepted cohort and baseline
exact, depth-one sequence, CAM/form and original-bag candidate coverage. It adds
depth-two sequence aliases and at most **two total rewrite steps across the
eligible bags of each original pattern**. Only bags originally containing two
or three residues are eligible. Intermediate and resulting bag growth is allowed;
larger original bags, resolved anchors and bag boundaries are unchanged. A bag
that shrinks to one residue remains an unresolved bag, not a new anchor.

All candidates, including baseline and reused candidates, are checked against
each original spectrum owner's native neutral-precursor windows: 20 ppm,
isotope offsets 0–3, fixed CAM C, and at most three variable modifications in
total (M oxidation and protein-N-terminal acetylation). An acetyl-required match
must occur at a genuine protein N terminus, including initiator-M excision.
Selective reference rereads verify the full original record identity before
applying that predicate. This workflow does **not** add native per-interval mass
constraints.

Bounded preparation exports its original sources and baseline keys directly,
then generates exactly the required depth-two sequence aliases and terminal
bag aliases. It requires no depth-three preparation. `--sequence-groups`
controls sequence grouping; terminal bag grouping remains separate. Query IDs
are deterministic for a fixed cohort and grouping, and cached evidence remains
bound to the exact original modified form or owner-specific bag.


From the repository root, submit one allocation for all dependent stages:

```bash
export REPO="$PWD"
export SOURCE_ROOT="$METAPROTEOMICS_OUTPUTS/package_mapping_pooled_20260924T074608Z"
export OUTPUT_ROOT="$METAPROTEOMICS_OUTPUTS/package_bounded_option3_20260925"
export STAGE=all MEMORY_GB=1000 CONCURRENT_GROUPS=8
mkdir -p "$OUTPUT_ROOT"
sbatch --partition=p.hpcl94c --qos=normal --nodes=1 --ntasks=1 \
  --cpus-per-task=384 --threads-per-core=2 --mem=1200G --time=12:00:00 \
  --job-name=bounded-option3 --output="$OUTPUT_ROOT/slurm.%j.log" --export=ALL \
  experiments/metaproteomics_explorations/slurm/31_bounded_mapping.sbatch
```

The launcher runs `package_mapping_bounded prepare`, `scan` and `reduce` in
sequence within that allocation. Scanning shares one immutable native index
within each of eight concurrent groups, with 48 pinned logical workers per group.
CPU topology records distinguish physical cores from SMT siblings. Preparation
and reduction use bounded pools and the explicit file-stage memory budget; heavyweight
validation stays on compute nodes. Stage logs and aggregate progress are written
under the output root.

For interrupted work, submit `STAGE=prepare`, `scan` or `reduce` for the failed or
incomplete stage with its original inputs and resource parameters. Preserve
completed upstream manifests already bound by downstream checkpoints. Do not
edit bound producer modules while the run is active.

`preparation/PREPARATION.json`, `scan/SCAN.json` and
`reduction/REDUCTION.json` record completion and provenance.
`reduction/owner_outcomes.parquet` retains every accepted spectrum owner;
`peptide_maps.parquet` unions the filtered **raw taxa**, not owner LCAs, for each
distinct normalized peptide; `memberships.parquet` retains sample membership.
Unsearchable allowed patterns remain explicitly incomplete even when other modes
produce hits. Expanded matching is not independent evidence of biological
novelty or a calibrated false-discovery rate.

## Prediction input

This workflow consumes an existing directory of `*_predictions.csv` files. It does not
produce predictions. `merge` records the resolved path, size, modification time, and
SHA-256 digest of every CSV. Saved prediction rows are retained when their score is at
least 0.9, peptide length is at least 9, and at least 9 residue positions were resolved
by the spectrum. Length and resolved-position eligibility stays under this experiment;
score filtering, I/L normalization, modified-spelling handling, and verification FASTA
construction reuse the unchanged `alphanovo.cli.extend_fasta` implementation. A changed CSV,
reference manifest, exact hit table, bag manifest, mass completion manifest, producer file, or
output digest invalidates the lineage before folding or summarizing.

The resolved-position-floor data panel embeds no legend. Use
`resolved_floor_legend.{pdf,svg,png}` beside it.
`summary/RESOLVED_FLOOR_PROVENANCE.json`, with schema
`resolved_floor_provenance/v1`, recursively binds the producer, pattern source, both bag-arm
completion graphs, and the exact output family. The command invalidates the old provenance
before generation and publishes the replacement atomically only after every bound output,
including all three legend files, exists. Validation therefore rejects stale nested inputs
and any missing or changed table, panel, or legend instead of accepting a partially
regenerated family.

## Run on the cluster

The run-root-based SLURM entry points require an explicit `OUTPUT_ROOT`.
Reuse one exported shared run path for the chain and every direct `sbatch` call.

```bash
cd experiments/metaproteomics_explorations/slurm
export REPO=/path/to/stable/alphanovo
export OUTPUT_ROOT="$METAPROTEOMICS_OUTPUTS/metaproteomics_explorations"
export PREDICTIONS_DIR=/path/to/prediction_csvs
./00_submit_chain.sh              # exact -> bag and six mass sweeps -> one finalize(both)
./00_submit_chain.sh match-rust   # rebuild exact, then run both rescue layers
./00_submit_chain.sh bags         # resume bag patterns/arms, then finalize(bags)
./00_submit_chain.sh mass         # resume six mass arms, then finalize(mass)
./00_submit_chain.sh both         # resume both sweep families, then finalize(both)
./00_submit_chain.sh finalize     # completed sweeps -> finalize(both), no new sweeps
```

Stages use `sbatch` on `p.hpcl94c` with `afterok` dependencies:

| Stage | Script | What |
|---|---|---|
| download | `01_download.sbatch` | fetch and extract UHGP-90, human, and cRAP; write MANIFEST |
| prepare | `02_prepare.sbatch` | shard partitions and build shuffled decoys |
| match-rust | `03_match_rust.sbatch` | exact match per source into `matches/rust/*_hits.tsv` |
| bags | `06_bag_patterns.sbatch`, `07_anchor_bag_fanout.sbatch` | create residual patterns, then target and decoy arrays without an extra sweep-time anchor floor |
| mass | `04_submit_mass.sh`, `04_mass.sbatch` | run all six source/arm sweeps after exact matching |
| finalize | `05_finalize.sbatch` | merge once, fold bags before mass when `RESCUE=both`, summarize, and publish root provenance |

The measured mass profiles request one CPU each. UHGP-90 uses 18 GB and 2 hours;
human and cRAP use 10 GB and 30 minutes. Hyde exposes two hardware threads for that
requested core, and `04_mass.sbatch` caps native thread pools at two. These replace the
old 8 CPU, 96 GB, 12 hour microbial request.

Override `N_SHARDS` and `BAG_ARRAY_CONCURRENCY` through the environment.
`02_prepare.sbatch` builds `N_SHARDS` shards. `00_submit_chain.sh` submits each bag
arm as `0-(N_SHARDS-1)%BAG_ARRAY_CONCURRENCY`; the worker has no fixed array range.

## Per-run DDA verification

Run upstream `summarize` first and wait for it to publish `PROVENANCE.json` and the
provenance-bound `summary/analysis_runs.csv`. At submission time, read that exact cohort,
sort it the same way as the array worker, and derive the array range from the resulting
run list. A fresh figure root requires three searches: predictions-only, the UHGP-90 + human
+ cRAP catalogue alone, and the same catalogue augmented with that run's AlphaNovo sequences.

The source/reproducibility panels additionally require one pooled `uhgp90` search: run
`build-fasta --unscreened`, the `25_depth2_screen.sbatch` array and
`26_depth2_screen_merge.sbatch`, then `24_dda_pooled_search.sbatch`, which runs
`build-fasta` (screened), `add-decoys`, and `manifest` and passes the generated workflow and
manifest to one headless FragPipe invocation. The per-run `uhgp90` arms read the same merged
screen table, so submit them after the merge. The figure validates that the
manifest contains exactly the provenance-bound mzML cohort and binds the pooled target
FASTA, target-decoy database, workflow, manifest, `psm.tsv`, and `filter.log`.

```bash
cd experiments/metaproteomics_explorations
export REPO=/path/to/stable/alphanovo
export OUTPUT_ROOT=/path/to/output_root
export PREDICTIONS_DIR=/path/to/prediction_csvs
export FROZEN_ANALYSIS=0  # set to 1 only when extending a fully validated frozen root

mapfile -t RUNS < <(
  awk -F, 'NR > 1 { print $1 }' "$OUTPUT_ROOT/summary/analysis_runs.csv" |
    LC_ALL=C sort
)
((${#RUNS[@]} > 0)) || {
  echo "analysis_runs.csv has no runs" >&2
  exit 1
}
ARRAY_LAST=$((${#RUNS[@]} - 1))
ARRAY_SPEC="0-${ARRAY_LAST}%24"

PREDS_JOB=$(
  sbatch --parsable --array="$ARRAY_SPEC" \
    --export="ALL,OUTPUT_ROOT=${OUTPUT_ROOT},SPACE=preds,AUGMENTED=1" \
    slurm/23_dda_verify_perrun.sbatch
)
HUMAN_STANDARD_JOB=$(
  sbatch --parsable --array="$ARRAY_SPEC" \
    --export="ALL,OUTPUT_ROOT=${OUTPUT_ROOT},SPACE=human,AUGMENTED=0" \
    slurm/23_dda_verify_perrun.sbatch
)
HUMAN_JOB=$(
  sbatch --parsable --array="$ARRAY_SPEC" \
    --export="ALL,OUTPUT_ROOT=${OUTPUT_ROOT},SPACE=human,AUGMENTED=1" \
    slurm/23_dda_verify_perrun.sbatch
)
printf 'DDA arrays: preds=%s human_standard=%s human=%s\n' \
  "$PREDS_JOB" "$HUMAN_STANDARD_JOB" "$HUMAN_JOB"
```

Wait for all three arrays to finish before running `figures.py`. The launcher accepts only
`AUGMENTED=0|1` and `FROZEN_ANALYSIS=0|1`. The latter explicitly permits new DDA searches
over an older, fully revalidated analysis root without relabelling its original producer.
The launcher passes those choices to the same `per-run` transaction. `per-run` rebuilds stale
directories, creates the database and configs, runs FragPipe once, validates `psm.tsv` and
`filter.log`, then atomically publishes `COMPLETE.json`. The completion payload binds the
prediction CSV, mzML, background FASTA, workflow, generated configs, available tool
identities and versions, search arm, filters, cohort, producer code, and accepted outputs.

Figure generation freezes one validated root-analysis identity and uses it for all three
arm reads. Each read still validates every run identity, accepted row count, and cohort
count. `FIGURES_PROVENANCE.json` then embeds each validated
`ValidatedRunSearch.completion` payload verbatim by arm and run, rather than binding only
the corresponding `COMPLETE.json` file. Recursive identity validation therefore catches
changes to nested generated inputs or DDA outputs even when `COMPLETE.json` itself is
unchanged. Missing, extra, partial, or stale runs stop rendering.

## Reference attribution scans

The separate sequential attribution tiers beyond the searched catalogue come from
`attribution.py scan`, not the current main source-groups panel, with one SLURM
array task per reference file (`slurm/27_attribution_scan.sbatch`, `FILELIST` = one FASTA
per line, `LABEL` = the tier key, `DEAMIDATION=1` for the catalogue re-scan). Hit tables land
under `reference_extra/attribution/<label>/` and record the scanned file in `source_file`;
`redraw` recomputes the tiers from them, so a tier-rule change needs no rerun. The Figure 5
root (`/fs/pool/pool-mann-projects/Lebedev/metaproteomics/uhgp_root`, readable by the
b_mann, b_borgwardt, b_cox and b_borner groups) was scanned against:

| label | scanned files | origin |
| --- | --- | --- |
| `catalogue_deamidation` | `verification/reference_uhgp90.faa` (the searched catalogue) | `reference/MANIFEST.json` |
| `diet`, `fungi` | `reference_extra/diet.faa`, `reference_extra/fungi.faa` | `reference_extra/references.json` (UniProt reference proteomes, URLs and sha256) |
| `gpd` | 2 chunks | GPD proteome, `pool-mann-borgwardt/alphanovo/metaproteomics/explorations/expanded_reference_benchmark/catalogs/gpd/` (`manifest.json`: EBI URL, sha256) |
| `uhgp100` | 28 chunks | UHGP-100 v2.0.2, `.../catalogs/uhgp100/` (`manifest.json`: EBI URL, sha256) |
| `uniref100` | 81 chunks | UniRef100, `.../catalogs/uniref100/` (`manifest.json`: source `pool-protein-databases/UNIPROT/uniref_fasta/uniref100.fasta.gz`, sha256) |

The chunks are the 1.5 GB splits of those three catalogues under
`/fs/pool/pool-mann-projects/Lebedev/dark/shared/beam10_window_bags_novel_blast/blastdb/chunks/`
(`analysis_results/beam10_window_bags_novel_blast/split_fasta.py`); scanning the whole
files gives the same tables. UniRef100 superkingdoms are resolved through
`reference_extra/ncbi_taxonomy/nodes.dmp`, the NCBI taxdump shipped with FragPipe 23.1's
metaproteomics tools.

## Spectrum-constrained Figure 5

The canonical anchor-mapping figure uses `spectrum_constrained_mass_intervals/v1`,
not the depth-two sequence grid below. Its full AN+ freeze is
`$METAPROTEOMICS_OUTPUTS/anchor_mapping_anplus/INPUTS.json`. Evidence extraction retains accepted
spectrum owners, preparation constructs their constrained mass-interval patterns,
and completed reference coverage and reduction precede figure generation. A changed
identification cohort requires new preparation and owner-level reduction, but not
rescanning constraints whose exact coverage is already available. Layout-only changes
do not require either.

The figure's independent AN- comparison is reduced from AN- spectrum outcomes in the
original completed mapping. Filtering an old mixed-population peptide-LCA table would
not recover an independent baseline. `BASELINE.json` binds this comparison separately;
`DATA.json` binds the AN+ population, memberships, completion states and source/rank counts.

The incremental producer, `outputs.anchor_mapping_incremental`, keeps the entire
new AN+ population. Its `plan` command compares the new preparation with the original
completed mapping and partitions each query's inclusive integer mass windows into
cached and uncovered domains. Reuse requires the same seed, seed interval, ordered
interval masses, integer mass profile, native engine and protein-reference bytes;
matching peptide names alone is insufficient. The coverage certificate proves that
cached and delta domains are disjoint and cover every new searchable query.

Run `plan`, `probe` and `run` through `sbatch`, including their large-file provenance
checks. `probe` measures the uncovered queries and checks physical-core versus SMT
witness invariance; `run` requires that completed probe at the same worker width.
Only uncovered domains are scanned. Assembly verifies the historical shard hashes,
rebases pattern IDs and preserves witness multiplicities. Its `scan_mode: composite`
manifest reports complete coverage, not a fictitious new full-query native execution.

Before figure generation, `outputs.anchor_mapping_incremental_verify` compares a
deterministic stratified query subset against fresh scans of both complete references.
Then `outputs.anchor_mapping_nvme reduce` applies the full new owner table to the
composite witnesses; old owner or peptide LCAs are never copied into the AN+ result.
The coverage plan, delta measurements, composite source and verification report remain
separate provenance artifacts under `$METAPROTEOMICS_OUTPUTS/anchor_mapping_anplus/`; `launches.json`
records the submitted commands and allocations.

Submit the figure command to a compute node; it validates large nested provenance:

```bash
sbatch --partition=p.hpcl94c --cpus-per-task=32 --mem=64G --time=04:00:00 \
  --output="$METAPROTEOMICS_ROOT/logs/anchor-figure-%j.log" \
  --chdir="$PWD" --wrap='uv run --no-sync python -m outputs.anchor_mapping_figure \
    --mapping "$METAPROTEOMICS_OUTPUTS/anchor_mapping_anplus/reduction_nvme" \
    --baseline-mapping "$METAPROTEOMICS_OUTPUTS/anchor_mapping_full/reduction_nvme" \
    --work "$METAPROTEOMICS_OUTPUTS/anchor_mapping_anplus/figure_update" \
    --summary "$METAPROTEOMICS_ROOT/summary" --threads 32'
```

For layout-only changes, add `--reuse-data`: the completed catalogue and data manifests
are validated before reuse. Keep the canonical shared filenames and verify the
new counts, artwork and provenance together; do not create a local publication copy.

## Separate UHGP-100 GTDB lineage analysis

The optional UHGP-100 analysis keeps the *existing* accepted AN+ UHGP-90 search
identifications. It does not rerun the spectral search, replace Figure 5's
UniRef100/NCBI LCA, or mix GTDB names with NCBI TaxIDs. It uses the frozen
`$METAPROTEOMICS_OUTPUTS/anchor_mapping_anplus/mapping/` spectrum-constrained preparation:
every accepted observation retains its own sequence intervals and precursor
mass windows. The native mapper scans the complete uncompressed UHGP-100 FASTA
under those same constraints. Only a hit inside an observation's own mass
window can contribute its protein's `MGYG` genome to the peptide-level
taxonomy; all compatible observations and hits contribute, including hits
from different genomes.

The genome-to-lineage lookup is the `Genome`/`Lineage` mapping from the original
UHGP genome metadata under `uhgp_root/reference/genomes-all_metadata.tsv`.
GTDB lineage is reported at the deepest rank shared by every compatible hit.
Count columns have explicit `int64` types and completeness columns are booleans.
An unknown genome, missing lineage, or incomplete observation prevents a
resolved all-hit peptide LCA; no-hit peptides remain in the output with a
separate status. This join must be audited against the UHGP-100 FASTA because
the catalogue and genome metadata have separate release provenance. Neither
a GTDB species name nor a UHGP protein identifier supplies an NCBI TaxID.

The experiment-local CLIs run on compute nodes. From the repository root, submit
the native scan and then the reduction as separate `sbatch` jobs, with the
reduction depending on successful scan completion:

```bash
scan_job=$(sbatch --parsable --partition=p.hpcl94c --cpus-per-task=64 --mem=256G --time=12:00:00 \
  --output="$METAPROTEOMICS_ROOT/logs/uhgp100-gtdb-scan-%j.log" \
  --wrap='uv run --no-sync python -m experiments.metaproteomics_explorations.uhgp100_gtdb_scan \
    --threads "$SLURM_CPUS_PER_TASK"')

sbatch --partition=p.hpcl94c --cpus-per-task=16 --mem=128G --time=12:00:00 \
  --dependency="afterok:$scan_job" --output="$METAPROTEOMICS_ROOT/logs/uhgp100-gtdb-reduce-%j.log" \
  --wrap='uv run --no-sync python -m experiments.metaproteomics_explorations.uhgp100_gtdb_reduce \
    --scan "$METAPROTEOMICS_OUTPUTS/uhgp100_gtdb/scan/SCAN.json" \
    --metadata /fs/pool/pool-mann-projects/Lebedev/metaproteomics/uhgp_root/reference/genomes-all_metadata.tsv \
    --output "$METAPROTEOMICS_OUTPUTS/uhgp100_gtdb/reduction" --threads "$SLURM_CPUS_PER_TASK" --memory-gb 112'
```

Create `$METAPROTEOMICS_ROOT/logs/` before submission; choose allocation sizes after a resource probe
on the target node. Both stages require fresh output directories. The native
scan publishes `SCAN.json` only after every reference shard completes; the
reducer writes `owner_gtdb_lca.parquet`, `peptide_gtdb_lca.parquet` and
`COMPLETION.json` to its separate reduction directory. `complete_hit` means
at least one compatible genome and no unresolved genome; `gtdb_lca_rank`
records the deepest common rank, or `root` when compatible genomes have no
shared GTDB domain. `complete_no_hit` reports complete negative coverage,
and missing metadata or an unsearchable observation prevents a completed
peptide-level LCA. Keep the existing NCBI figure output unchanged.

## Optional depth-two sequence-grid analysis

This is a distinct scientific model, not a replacement for spectrum-constrained
Figure 5 results. It runs **no new spectral searches**. `species_contribution.py prepare`
uses the frozen original input graph to validate the complete `uhgp90_standard` and
`uhgp90` run cohorts, then freezes every accepted non-decoy AN+ peptide.
Catalogue and appended membership flags describe AN+ assignments; the display counts
catalogue-only peptides and peptides with any appended assignment as disjoint groups.
AN- is supplied separately to `merge` through a completed `BASELINE.json` directory.

The AN+ population is mapped to the complete UniRef100 and UHGP-90
FASTA files. Mapping reuses `build_swap_table` and `_depth2_patterns`: I/L normalization
plus up to two composed mass-equivalent residue/di-residue substitutions, with the package
mass tolerance. This is sequence-constrained mapping, not precursor-mass-only matching;
it does not add deamidation. Every compatible UniRef100 cluster taxid contributes to the
LCA, including deeper substitutions when an exact match exists. The current presence-only
attribution tables are insufficient and are not reused for species assignment.

Taxonomy comes from the UniRef100 **cluster** TaxID and NCBI nodes/scientific names from
one taxdump. It does not use the representative organism name or merge GTDB and NCBI
names. Unknown or incomplete matching taxonomy makes the affected peptide unresolved
rather than falsely specific. Intermediate missing ranks do not erase known lower ranks.
All compared peptides, including unmatched peptides, remain in the underlying
peptide-LCA table; Figure 5 d-f display only completed UniRef100 hits.

An **AN-only detected species** has species-resolved AN+ peptide support and no
species-resolved support in the explicit independent AN- comparison. This is descriptive
detection, not discovery of a previously unknown species, independent validation or a
species-level FDR claim. Per-species counts expose single-peptide
support rather than hiding it. Shared/ambiguous peptides assigned above species cannot
establish an AN-only species. The full species table is uncapped; the wheel reserves display
slots for AN-only lineages and reports how many AN-only species remain pooled or unshown.

The original mapping's `beyond_uhgp90` flag means a UniRef100 isobaric hit with no
UHGP-90 isobaric hit; it is retained unchanged in the scientific mapping tables.
The figure's stricter `outside_catalogue` annotation additionally excludes human and
cRAP matches under identical I/L-normalized depth-two rules. It requires positive
UniRef100 evidence, not merely failure to match the catalogue. Both flags are independent
of AN-only species detection: a new peptide can belong to a species already detected
canonically or represented in the catalogue.

`figure_sources.py` annotates the frozen peptide LCA table with `source_group` and
`outside_catalogue` without changing its original rows or columns. Source classification
uses valid ancestry of the common LCA across compatible hits; it cannot infer plants
from a representative protein name, equate plants with diet, or force unresolved
ancestry into a specific group. `reference_extra/anplus_isobaric_taxonomy/peptide_sources.parquet`
stores cached annotations; `FIGURE_SOURCES.json` binds their mapping, taxonomy,
catalogue components and producer. Figure provenance v5 includes these identities.
The exported contribution tables add `source_group` and `outside_catalogue_peptides`.
The original `reference_extra/isobaric_taxonomy/` freeze remains an immutable input,
not an AN+ cache to relabel or overwrite.

Run `slurm/28_isobaric_taxonomy.sbatch` on compute nodes, setting `REPO`, `OUTPUT_ROOT`
and `STAGE`. Submit `prepare` with `UNIREF_FASTA`, `NODES` and `NAMES`. This writes
`INPUTS.json`, the frozen populations and reference provenance, independently of execution
geometry. Its producer records the original creator, not the code used for later mapping.
Existing frozen inputs can be replanned without rerunning spectral searches or extracting
peptides again.
Set `BASELINE_COMPARISON` to the directory containing the completed independent
comparison's `BASELINE.json`; the merge launcher requires it explicitly.

Next submit `plan` with `QUERY_SHARDS` and `REFERENCE_PARTITIONS`; allocate the desired
validation CPUs with `--cpus-per-task`. Planning fully hashes every unique frozen input
with at most `SLURM_CPUS_PER_TASK` concurrent validators, checks the scientific rules and
cohort population, and only then publishes `PLAN.json` binding the frozen input identity,
current execution code and grid dimensions. The equivalent direct command is:

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.species_contribution plan \
  --output-root "$OUTPUT_ROOT" --query-shards 16 --reference-partitions 8 --validation-workers 8
```

Submit `map` as one single-node, one-task job, not an array. `--cpus-per-task` sets
the number of concurrent mapping processes, independently of the plan's grid size:
16 query shards × 8 reference partitions still means 128 cells, but 16 workers run
at most 16 unfinished cells at once. Each cell gets a fresh process, releasing its
automaton and taxonomy heap on exit. The launcher runs the coordinator through
`srun --nodes=1 --ntasks=1 --cpus-per-task=N --exact --cpu-bind=verbose,threads`;
workers each pin themselves to a distinct logical CPU from the coordinator's allowed
CPU set. Array invocation is rejected.

After `prepare` succeeds, this submits a plan → pool → merge chain (set `REPO` and
`OUTPUT_ROOT` to the checkout and canonical experiment root first):

```bash
: "${REPO:?set AlphaNovo checkout}"
: "${OUTPUT_ROOT:?set canonical experiment root}"
: "${BASELINE_COMPARISON:?set completed independent AN- comparison directory}"
export REPO OUTPUT_ROOT BASELINE_COMPARISON
LAUNCHER="$REPO/experiments/metaproteomics_explorations/slurm/28_isobaric_taxonomy.sbatch"
mkdir -p logs
PLAN_JOB=$(sbatch --parsable --cpus-per-task=8 --mem=12G \
  --export=ALL,STAGE=plan,QUERY_SHARDS=16,REFERENCE_PARTITIONS=8 "$LAUNCHER")
MAP_JOB=$(env -u SBATCH_HINT -u SLURM_HINT sbatch --parsable --dependency="afterok:${PLAN_JOB}" \
  --nodes=1 --ntasks=1 --cpus-per-task=16 --threads-per-core=2 \
  --mem=196G --time=24:00:00 --export=ALL,STAGE=map "$LAUNCHER")
MERGE_JOB=$(sbatch --parsable --dependency="afterok:${MAP_JOB}" \
  --export=ALL,STAGE=merge "$LAUNCHER")
printf 'Isobaric jobs: plan=%s map=%s merge=%s\n' "$PLAN_JOB" "$MAP_JOB" "$MERGE_JOB"
```

Choose a partition/node with enough CPUs and memory, adding your site's partition/account
options if required. `--threads-per-core=2` permits both SMT threads on two-thread cores;
use `--threads-per-core=1` for one logical CPU per physical core. Do not combine these with
`--hint`, `-B`, or `--ntasks-per-core`: hints can conflict with the explicit thread binding,
and there is only one Slurm task, regardless of the number of worker processes. The example
removes inherited hints (including site-default `nomultithread`) at submission; the launcher
also clears `SLURM_HINT` before `srun` in case login-shell startup reintroduces it.
Slurm must expose the requested logical CPUs through its affinity/cgroup configuration. Check the
verbose binding mask and worker CPU assignments on the target hardware. SMT siblings share
execution units, caches and memory bandwidth; using both may help throughput, but does not
double speed and can slow each scan.

Memory scales with concurrent workers, not total grid cells. Current production workers
peak around 9 GiB each; the example conservatively reserves 12 GiB per worker plus 4 GiB
coordinator headroom (`16 × 12 + 4 = 196G`). Recalculate this explicit `--mem` reservation
when changing worker count and measure peak usage for different query shards or references.
The script's default 12G is not a multi-worker memory budget. More grid cells than workers
require successive waves of scans; size the wall-time allowance accordingly.

To resume, submit only `STAGE=map` against the existing `PLAN.json`, followed by `merge`
dependent on that new map job. Valid committed cells are checked against the plan and
their output identities and skipped; cells without a completion marker are scanned again.
Corrupt committed outputs fail rather than being silently overwritten. Never run a legacy
array and a pool, or multiple pools, as concurrent writers to the same plan. Running cells
cannot migrate into a pool without restarting their scans; let existing jobs finish before
resuming, preserving all valid completed cells.

A flat cell index selects query shard and reference partition by
`divmod(cell, REFERENCE_PARTITIONS)`. Each uncompressed FASTA is
partitioned independently by proportional byte offsets; the partition containing a
record's header owns the entire record, including multiline sequences. Grid outputs and
completion manifests use `partitions/{plan_digest}/{query_shard}_{reference_partition}`
filenames. Replanning isolates the new grid without deleting or mixing earlier results.

Finally, `merge` runs after the pool succeeds. Every grid cell must be present,
bound to the current plan, and contain exactly its expected query population. All partial
hits are combined: minimum match depths, unioned reference presence and all-hit NCBI LCA.
Unknown/incomplete taxonomy in any partition keeps the final peptide unresolved. No
first-hit or reference-chunk truncation can inflate resolution. Replanning changes the
execution binding; stale or mixed grid outputs are rejected rather than reused.
Preparation, planning, merging and full figure provenance validation perform large-artifact
checks and must not run on a login node. Artifacts live under
`reference_extra/anplus_isobaric_taxonomy/`; `MAPPING.json` binds inputs, plan,
execution producer, baseline comparison, grid completions and final outputs.
Only after merge succeeds should `figures taxonomy` export this sequence-grid analysis
into that analysis root's `summary/`; do not substitute it for the anchor-mapping bundle.

### Reverting an exploratory rendering

Before replacing canonical files, preserve `summary/` and the pre-change figure source,
tests and README under a timestamped `rollback/` snapshot in the experiment root.
Restore the snapshot's `summary/` contents and source files to recover the original
rendering and its provenance. Isobaric mapping writes only its own reference-extra
directory; it never modifies the existing FragPipe search results. Newly introduced
legend/contribution outputs can be removed separately when reverting.

## Local subcommands

These commands default to `$METAPROTEOMICS_OUTPUTS/metaproteomics_explorations`.
Pass `--output-root` to select another shared run directory.

```bash
uv run python experiments/metaproteomics_explorations/cli.py --help
```

Regenerate the composite from the materialized outputs on a compute node and remove summary
files that neither `PROVENANCE.json` nor `FIGURES_PROVENANCE.json` binds. This command
performs experiment-scale provenance hashing and therefore belongs in an `sbatch` job:

```bash
uv run python -m experiments.metaproteomics_explorations.figures taxonomy \
  --output-root /path/to/output-root --prune-unprovenanced
```

`taxonomy` also writes the frames the composite is drawn from
(`summary/fig5_identifications_by_run.parquet`, `summary/fig5_peptide_lca.parquet`, and the cohort-aggregated
`summary/fig5_search_assignments_uhgp90.csv`). The peptide-LCA frame carries the bound
`source_group` and `outside_catalogue` annotations. After a layout-only change, redraw
the composite without remapping. `redraw` validates the complete mapping and source
annotation provenance and rejects a changed peptide table, which requires `taxonomy`
to refresh the supplements as well:

```bash
uv run python -m experiments.metaproteomics_explorations.figures redraw \
  --output-root /path/to/output-root
```


## Notes

- "Unmatched" means *not explained by UHGP-90*, not wrong: UHGP-90 clustering
  collapses homologs, so a real microbial peptide can be absent from a cluster
  representative. A pattern is reported as `unsearchable` rather than unmatched when the
  automaton can seed on nothing in it: no contiguous anchor of 4 residues, and no spaced
  set of anchors totalling 4 with a longest run of 3 (`is_searchable_pattern`).

## Isolated pooled FASTA-change comparison

`pooled_comparison` compares one pooled UHGP-90 + human + cRAP search with the
same pooled search augmented by the updated AlphaNovo FASTA construction. It
does not relaunch per-run searches or replace existing figures. Distinct overlapping
predictions are retained and filtered independently; score, length and resolved-position
eligibility remain unchanged. The pinned package supplies the mass-equivalence relation,
including directional D-to-N and E-to-Q reversions after the entrapment rebase.
The package prefilter explicitly uses one substitution, followed by the bounded,
sharded depth-two screen. Their combined peptide membership equals package filtering
at depth two; modified-CAM variants remain a separate union, not extra swap rounds.

Each launch reserves a new directory under the shared
`/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/` pool. `LAUNCH.json`
records `source_root`, `predictions_dir`, and `mzml_dir`; `SOURCE.json` records
the pinned source snapshot and its digests. The saved SLURM scripts and
`SUBMISSION*.json` document the resources, dependencies, and job IDs of each attempt.
Never point this workflow at an existing search generation.

The compute-node stages are:

1. `preflight ROOT` validates the frozen upstream provenance, binds the complete
   mzML cohort, and constructs one common catalogue basis.
2. `build ROOT` generates the unscreened extended FASTA using the package API.
3. `screen ROOT` screens candidates in one multi-CPU allocation with a bounded
   process pool. Each worker is bound to one allocated logical CPU; the stage
   records SMT siblings and observed worker peak memory.
4. `search ROOT --augmented` and `search ROOT --no-augmented` run independently.
   The latter needs only preflight; the former also needs the completed screen.
5. `compare ROOT` waits for both search completions and writes
   `comparison/COMPLETE.json` and `comparison/peptide_membership.tsv`.
   To retain an equivalent catalogue-only control from an earlier generation, use
   `compare ROOT --standard-root PREVIOUS_ROOT`. It validates the cohort, catalogue
   and mzML contents, bound tool/template identities, and generated workflow settings
   before comparing; the new record references the original control completion rather
   than rewriting its provenance. An AN+ FASTA-rule change alone does not justify
   rerunning that catalogue-only search.

Invoke a stage with
`python -m experiments.metaproteomics_explorations.pooled_comparison` from the
pinned snapshot. Submit stages using `sbatch`, not on the login node. The source
snapshot is separate from the working checkout so later edits cannot change queued
jobs. Each stage exclusively creates its own directory and refuses a repeated
invocation instead of deleting or reusing partial output.

The two searches use identical FragPipe settings apart from the database path:
one pooled experiment, the same cohort, eight database slices, mass calibration
disabled, no ProteinProphet, and PSM/peptide/ion filtering at 1%. Each search owns
its FASTA, decoys, private mzML copies, FragPipe home, temporary directory, and
outputs. Existing source inputs and previous search results are never write targets.

Comparison counts distinguish PSMs, spectra (run and scan, irrespective of charge),
and distinct I/L-normalized peptides. It reports shared and search-specific
sets. An appended-protein assignment is recorded separately and does not establish
biological novelty; the two searches apply FDR filtering independently.

## Cross-fitted technical reinjections

`reinjection_crossfit`, `reinjection_screen_workflow`, and `reinjection_results`
implement a separate experiment over the twelve technical injections in the
provenance-bound 48-run stool cohort. Reserve a **new, exclusive**
`reinjection_crossfit_<timestamp>/` directory under the canonical shared
`outputs/` root; keep every generated artifact there. Keep the source used for
preflight fixed throughout that generation. The intact Figure 5 rerun uses a
frozen shared source snapshot, independent of subsequent worktree edits.
Neither the historical per-run searches nor the pooled comparison above supplies
held-out results for this experiment.

Folds use injection numbers: A tests 1/4/7/10, B tests 2/5/8/11, and C tests
3/6/9/12. Each candidate database uses only its other eight acquisitions.
Preflight freezes physical input identities, folds, selection, acceptance and
matched FragPipe settings before outcomes are examined. Discovery extraction
reuses package score/length/resolved-position eligibility and retains every
observation owner. Candidate deduplication uses the package I/L representation;
literal sequences and modified forms remain in the provenance tables.

Stages, submitted through `sbatch` from the source worktree:

1. `python -m experiments.metaproteomics_explorations.reinjection_crossfit
   preflight --root "$ROOT" --source-root "$SOURCE_ROOT"` freezes inputs.
2. `reinjection_crossfit discover --root "$ROOT" --fold A` extracts discovery
   observations; repeat independently for B and C. Here and below, invoke
   module names with `python -m experiments.metaproteomics_explorations.`.
3. Validate the current scientific implementation against the package, exhaustive
   tractable cases and real resource probes. Bind the successful evidence and
   producer identities in `provenance/SCREEN_VALIDATION.json`; submission alone
   is not validation.
4. Build the native-domain occurrence partitions with `--native-digest PATH`,
   using the actual engine-exported definition, then build a compact
   `reinjection_catalog` for every partition. Adopt them with
   `reinjection_screen_workflow index-adopt --root "$ROOT"
   --source-root "$UHGP_ROOT" --source-index-root "$UHGP_ROOT/spectra/native_index"
   --catalog-root "$UHGP_ROOT/spectra/catalog"`.
   The experiment-owned `screen/index/reference.json` binds every occurrence
   index and covering catalog. Ordered literal-record and partition equivalence
   are prerequisites. `--verified-reference PATH` can reuse an existing full
   physical-index validation instead of hashing the same large databases again.
   Bare or partially cataloged descriptors cannot certify production absence.
   Prepare each acquisition once with `cache-prepare --root "$ROOT" --run RUN`.
   `owners-prepare --root "$ROOT" --block-size 2048` then assigns physical owners
   to globally contiguous native-neutral-mass blocks, across acquisitions.
   Run `screen-block --root "$ROOT" --block N` for every declared block.
   Identical physical observations shared by two discovery folds are evaluated
   once; `merge-shared --root "$ROOT" --fold A` projects only that fold's eight
   discovery acquisitions. Repeat for B and C. Sharing computation never merges
   spectrum constraints or permits held-out acquisitions to select candidates.
5. Run the reference-only `standard` databases and searches for A, B and C with
   `reinjection_crossfit database --root "$ROOT" --fold A --arm standard`, then
   `submit --root "$ROOT" --fold A --arm standard`. They need no discovery
   predictions and can finish independently of discovery screening.
   `reinjection_runtime --root "$ROOT"` freezes the shared installed Java and
   search/rescoring executables before any launch. After the baselines and
   native construction proofs complete, `reinjection_search_space "$ROOT"`
   records construction compatibility without rewriting historical completion
   markers. It validates executed parameters, the common reference components,
   and the actual frozen-runtime boundary and native-digestion proofs.
   Then build and submit each `augmented` arm. These require complete discovery
   screening and add only that fold's matched candidate targets and decoys.
   Every search independently rescores exactly four held-out acquisitions.
6. After all six search completion records exist, run
   `reinjection_results prepare "$ROOT"` and
   `reinjection_results cache-assessment "$ROOT" --run RUN` for every acquisition
   with accepted AN+ observations. These caches include all accepted AN+ scans,
   not only scans eligible for discovery. Run `reinjection_results prepare-assessment
   "$ROOT" "$ROOT/screen/index/reference.json"
   "$ROOT/provenance/SCREEN_VALIDATION.json" --block-size 2048`.
   This prepares global mass-contiguous owner blocks and immutable fold-specific
   accepted AN− and candidate pools. Run `reinjection_results assess "$ROOT"
   "$ROOT/screen/index/reference.json" "$ROOT/provenance/SCREEN_VALIDATION.json"
   --shard N --block-size 2048` for every declared block.
   `reinjection_results merge-assessment "$ROOT" "$ROOT/screen/index/reference.json"
   "$ROOT/provenance/SCREEN_VALIDATION.json" --block-size 2048` requires exact,
   disjoint observation and witness coverage before `reinjection_results report
   "$ROOT"` can publish results.

### Existing full-search yield reference

The completed fully specific pooled search can supply a **descriptive same-file
yield reference** without rerunning MSFragger. Restrict its accepted PSMs to each
original four-injection evaluation group, intersect literal peptide and
modified-sequence/charge ion report membership, then normalize I/L and count the
fold union. Do not sum per-injection peptide counts or divide by the full
48-acquisition peptide population. A yield ratio compares counts; the fraction
of historical peptide identities recovered requires a separate set intersection.

The provenance-bound recount is under
`/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/outputs/reinjection_all_discovery_20260929T080259Z/historical_recount/`.
`RESULTS.json` binds inputs, parameter differences and interpretation limits;
`per_fold.csv` and `per_injection.csv` retain both denominators. The selected
mzML content identities match the cross-fit inputs, and executed MSFragger
parameters differ only in database path and thread count. This is nevertheless
not a controlled discovery-holdout comparison: the historical search rescored
48 acquisitions together and used earlier candidate screening/construction.
The historical main-artwork generation `outputs/fig5_full_search_percent_20260929T084044Z/`
bound this recount and displayed its fold-level yield percentages in panel c.
The matched all-12-discovery cutover supersedes that denominator; the recount
and previous figure generations remain immutable provenance.

### Matched all-injection discovery workflow

`reinjection_all_discovery prepare --root NEW_ROOT --source-root CROSS_FIT_ROOT`
constructs one isolated all-twelve discovery database from completed physical
screening observations. Each physical prediction has two original discovery
owners; both payloads and statuses must agree before deduplication. Retention
is recomputed over all observations, rather than unioning retained fold FASTAs.
Additional observations can exclude candidates, so this condition is not a
guaranteed upper bound.

`reinjection_all_discovery submit` with the same root options submits three
independent four-acquisition searches concurrently. Each owns a byte-identical
private database copy, inputs, indexes and rescoring workspace.
After all searches complete, `reinjection_discovery_comparison --root NEW_ROOT
--source-root CROSS_FIT_ROOT` writes the matched three-condition comparison.
All commands run as `uv run --no-sync python -m
experiments.metaproteomics_explorations.MODULE`; use `sbatch` for computation.
Keep `NEW_ROOT` under the canonical shared `outputs/` directory.

Original experiments remain read-only. `SCREEN_REUSE.json` binds any historical
nonrequired report-producer changes separately; the existing scientific validator
still rejects every missing or changed required screening producer. Yield reports
retain the original incomplete reference-assessment qualification and make no new
subset-FDR or exhaustive-absence claim. Preparation completed under SLURM job
`6025416` in `outputs/reinjection_all_discovery_20260929T080259Z/`; its
`provenance/RESUMED_SEARCH_SUBMISSION.json` records the launch contract.
All three searches completed successfully as array `6025423_0–2` (folds A–C);
`submissions/SUBMITTED.json` binds the database and allocation. Comparison job
`6025766` validated all nine matched search batches and published
`results/comparison/COMPLETE.json`, `comparison.json`, `per_fold.csv`,
`per_condition.csv` and peptide-membership/observation-audit tables in that run.
That generation's panel c (current main a) uses the `normalized_sequence` rows'
`heldout_over_all_yield` ratio.
The cutover generation `outputs/fig5_matched_all12_20260929T115254Z/` binds the
completed comparison, the preserved preceding figure, measured artwork checks
and actual PDF visual review. Render job `6025863` and publication job `6025924`
completed successfully. `summary/CUTOVER.json` records old/new fold values,
generated source-table identities and byte-preservation checks.

### Reference digestion and intact AlphaNovo inputs

The reusable [DDA search workflow](../../docs/dda_search_workflow.md) lives
alongside DIA. These experiments use its native peptide-input adapter and shared
FragPipe launcher; candidate discovery and scientific reporting remain here.

This prospective construction follows `METAPROTEOMICS_SEARCH_HANDOFF.md`.
It does not convert the experiment to DIA or library search, relabel the frozen
Figure 5 population, or require new clustering searches.

Reference proteins retain the executed strict tryptic cleavage and
missed-cleavage rules. AlphaNovo entries are already peptides: targets and
decoys enter intact, regardless of internal K/R sites, missed-cleavage counts
or leading methionines. Both sources retain the native length and digest-mass
bounds. MSFragger applies the digest-mass interval to
**bare residue mass before water, fixed CAM or variable modifications**, with an
exclusive lower and inclusive upper bound. `NativeSearchSpace.java` exports the
actual engine's float32 residue masses and arithmetic definition. Every index
binds that export; package neutral-mass tables are not a substitute. An eligible
peptide's final modified mass can exceed the digest ceiling. Screening must not
apply the digest interval again to that final mass. Earlier occurrence indexes
that filtered fixed-modified neutral mass are incomplete for this domain and
must be rebuilt; the frozen FASTA partitions can be reused.

The native reference alphabet also includes searchable **U and O**. Their
`add_U`/`add_O` settings are modification deltas, not switches that disable the
residues. Digestion exports all positive native residue masses; reference
chemistry and package fragment generation retain U/O using AlphaBase's physical
mass tables. A 20-residue index cannot certify complete native-reference absence.
The existing package substitution table is unchanged: U/O are inert ordered
boundaries, and canonical blocks on either side are rewritten independently.
They cannot be freely permuted through a canonical composition vector.

[`scripts/dda_search/IntactPeptideMSFragger.java`](../../scripts/dda_search/IntactPeptideMSFragger.java)
isolates the source-specific step in a wrapper
bound by SHA-256 to the installed MSFragger 4.1 JAR. It retains native reference
digest occurrences, replaces all AN occurrences with eligible full parents,
then uses the native deduplication, modification expansion and peptide-index
writer. Scoring and subsequent joint FragPipe rescoring stay native. This is an
adapter for private engine interfaces, not a public MSFragger digestion option.

AN parents retain the `XK` transport prefix. Candidate-only Philosopher decoys
are generated **before** applying the same prefix to targets and decoys. The
prefix keeps the actual peptide internal to its synthetic FASTA entry, so AN
cannot receive artificial protein-N-terminal acetylation or initiator-M
clipping. Reference terminal chemistry remains enabled. Protein-C-terminal
modifications are rejected because an artificial entry end cannot establish
that biological context. The current frozen chemistry has none.

The constructor reuses the audited common reference target and target/decoy
components unchanged, appending only matched additions. Native pre-deduplication
occurrences preserve every parent ID and zero-based half-open interval.
`searchable_products.parquet` records the engine-enumerated localized forms
and native masses. Every product spans its whole parent; shorter AN products
are rejected. Retained parents can still be outside native length/mass bounds,
so retained-parent and searchable-parent denominators remain separate. For
intact inputs, searchable-parent and full-length-searchable-parent counts must
agree. The addition-only native-form
count describes engine representative rows, not deduplicated chemical identities:
the engine can retain separate reference and AN representatives of identical
chemistry. Preserve those supported source associations rather than forcing
coalescence. Addition-only counts are not additive with reference counts after
native deduplication.

Each new search compiles a private wrapper through
[`scripts/dda_search/peptide_inputs.py`](../../scripts/dda_search/peptide_inputs.py) and
exposes it as `MSFragger-4.1.jar` in a private tools view selected through
FragPipe 22's `--config-tools-folder`. Other installed tools remain referenced
through links, and the original engine JAR is unchanged. Each actual database shard
prepares its own native index before searching. Native readback must preserve
the prepared arrays, and the actual search must reuse the same cache bytes.
`intact_index_proofs.json` binds successful per-shard proofs; missing evidence,
regenerated indexes and changed inputs prevent completion. Shard FASTAs,
parameters and caches are retained through verified hard links beneath
`intact_indices/`, so the native splitter's temporary-directory cleanup cannot
delete the evidence. The combined FASTA also uses a search-local hard link;
index files are private while immutable source bytes remain shared.

The adapter currently requires the frozen DDA configuration with
`calibrate_mass=0`. A different engine binary, calibration workflow or unsupported
terminal chemistry fails explicitly. Reference compatibility audits publish
under `provenance/intact_search/`, preserving historical construction records.
Intact AN+ databases and affected searches require new output workspaces.
Compatible reference-only searches and reference screening indexes can be
reused after validation; old digested AN+ results cannot be relabelled as intact.
The Figure 5 rerun reconstructs the frozen plain AlphaNovo targets and decoys,
retains every frozen candidate parent without filtering on historical
digested-product searchability flags, and validates re-encoding against the
historical database identities. Both
reference-only and intact-augmented searches run again in isolated workspaces.
The [Figure 5 Methods reference](../../docs/figure5_search_methods.md) identifies
all eleven batches and their original candidate-selection qualifications.
The frozen Figure 5 bundle remains the earlier result generation until new
scientific reports and artwork are regenerated from these completed searches.

Run portable checks with `uv run --no-sync python -m pytest
tests/unit/test_dda_peptide_inputs.py tests/test_metaproteomics_intact_inputs.py`.
The actual-engine tests in `tests/test_metaproteomics_intact_msfragger.py`
require `MSFRAGGER_JAR` and `MSFRAGGER_JAVA_HOME` pointing to the pinned JAR and
JDK. They compare actual reference forms, intact targets and decoys, terminal
chemistry, native mass bounds and real spectrum searches through the wrapper.
`tests/test_dda_search_splitter.py` additionally requires `MSFRAGGER_SPLITTER`
and verifies complete shard coverage after the original splitter's cleanup.

The new `composition_reachability` package extension consumes the current
`build_swap_table` rather than maintaining another substitution table. Its
count-vector search checks that adjacent permutations and a positive
nominal-mass bound justify the exact quotient; it has no substitution-depth cap.
`reinjection_screen` verifies final chemical forms, precursor/isotope windows
and observation-owned raw fragment constraints, preserving occurrence witnesses.
Fragment batching reuses package theoretical-fragment construction and native
spectrum annotation, then fully verifies retained forms. It does not prune
intermediate rewrites by final precursor or fragment constraints.
Reference-absence decisions use `screen_complete_pairwise` and
`screen_complete_reference`: every allowed frozen peptidoform must pass its
own precursor/isotope window and all source-observation fragment constraints.
Backbone-rewrite evidence remains in separate `package_status`,
`package_witnesses` and `package_coverage` fields. A chemical explanation can
exist outside the unmodified rewrite graph, including oxidation or terminal
acetylation mass bridges; it still vetoes a reference-absence claim.
The screening model is not an assertion that every compatible alternative is
an accepted search identification. Chemistry outside the frozen workflow is not
silently enabled. `reinjection_spectra.read_observations` preserves native
run/scan ownership and measured arrays; callers must exhaust it to detect missing
or duplicate owners before publishing completion.
`reinjection_raw_cache` stores exact native scan metadata and peak arrays in an
acquisition-bound JSON manifest, a typed Parquet scan index and two append-only
peak-byte files, retaining original dtypes, byte order, peak order
and zero intensities. Every worker requests only its actual owned scan set.
Source, parser, adapter and physical-cache identities are checked before use and
at completion; a late duplicate or missing source scan prevents publication.
This avoids reparsing eight full mzML acquisitions per screening worker.
`validate_cache_binding` performs the full cache/source hash and coverage check
once. Workers consume that explicit validated binding, check portable physical
states, use immutable file readers with an owned scan selection,
and recheck inputs before publication. They do not rehash or recount a whole
cache for each shard. Reusing a cache after helper changes requires an explicit
historical extraction-equivalence proof and direct native-array comparison;
metadata alone is not a trust decision.
Single-core arrays can use `p.hpcl93,p.hpcl94c` with BLAS/OpenMP/Numba threads
limited to one; choose concurrency and memory from the recorded real-input
throughput/RSS probes rather than assigning idle cores to scalar Python loops.

Size fold reductions separately from screening workers. `merge-shared`, database
retention validation and final experiment validation materialize nested
per-fragment witness dictionaries; compressed Parquet size and pandas'
`memory_usage(deep=True)` do not measure their full resident footprint. Measure
actual decoding and reserve space for all live fold tables and serialization
buffers. Keep the complete witness artifacts; a memory shortfall is not grounds
for dropping observations, witnesses or incomplete states.

Reference occurrences and peptide identities are externally sorted into typed
Parquet files. Numeric mass and occurrence keys use NumPy mmap indexes and
bounded row-group caches. `max_index_bytes` limits completed file bytes; exceeding
the limit leaves no completion record. Private scratch is cleaned before the
completion barrier. Benchmark a full shard before scaling out.

`reinjection_catalog` publishes a compact covering index of eligible peptide
base masses, sequences and terminal availability, bound to its occurrence
partition. `reinjection_cohort` unions each block's owned precursor/isotope
windows, queries disjoint shifted mass windows once, and enumerates allowed
chemistry in bounded batches. Package fragment matrices are generated once per
candidate batch, not permanently materialized for the entire reference.
Every survivor still undergoes owning-charge scalar verification; physical
occurrences are expanded only afterward, retaining all applicable witnesses.
Full-chemistry and package-rewrite evidence remain separate.

Catalogs bind the reference's existing mass-sorted files, avoiding another copy.
File byte budgets are failure limits, never truncation thresholds.
Publication binds complete hashes and portable physical states, avoiding
repeated large-file hashing by consumers. The full-fragment-cache path remains
available for diagnostic comparisons, but is not a production prerequisite.

`ReferenceIndex(path)` reuses numeric file indexes and bounded
row-group caches. Use it only for provenance-validated published
indexes; device/inode, size and modification/change times are checked across
the context. Publish assessment completion only after the reader context exits
successfully. Account for every open shard when sizing row-group caches.
The process-cached wrapper uses `reinjection_index.finalize_reference` as its
terminal publication barrier: small-file identities are checked and every
reader context is closed before a completion marker is written.
The uncached comparison path first retrieves peptide identifiers from the
covering mass index, then fetches sequences in identifier order. Full-chemistry fragment
filtering precedes protein-occurrence reads; every occurrence of each surviving
form is retained. Candidate counters after this filter are not counts of all
physical forms in the baseline. No nominal/backbone-rewrite restriction is used
for this early fragment rejection.

A completed composite index binds a once-validated full digest and portable
inode/size/modification/change-time state for every physical partition.
Device IDs are client-local on GPFS and are excluded from cross-node comparisons;
inode replacement or size/time changes still invalidate a published artifact.
Workers check those states and actual file completion metadata rather than
rehashing the entire reference on entry and exit. Each open reader additionally
guards its local device/inode identity. Historical producer records are audit
evidence, not immutable data files; current scientific validation remains a
separate prerequisite. Sharing indexes between experiments requires proven
ordered literal-record and partition equivalence, matching frozen numerical
definitions, and separate experiment-owned descriptors.

Only candidates whose eligible discovery observations are all
`complete_no_hit` can be appended. A conflicting hit or invalid observation
excludes that candidate; resource-incomplete partitions cannot publish a
completed database. Partial evidence stays on disk without becoming negative
matches. Completed stages require matching inputs and scientific producer
identities. `--resume` restarts only provenance-compatible interrupted work,
preserving the failed attempt and refusing live or unknown SLURM executions.
Physical reference partitions are verified before screening and again before
publishing completion; cached read-only file readers enforce the same barrier.
Keep execution provenance distinct from current-source validation. If a completed
run's gate also bound display-only code, preserve its original producer snapshot
before integrating a verified layout correction. Record the display-only delta
and actual renderer separately; do not rewrite historical gates or claim they
validate the new source tree.

The primary endpoint intersects independently filtered peptide, ion and PSM
reports, not merely peptide strings appearing in `psm.tsv`. The reducer retains
raw report rows and target/decoy score-file provenance, counts spectra as
run/native-scan pairs, and distinguishes gains, losses, net change, appended
assignment and reference absence. Pairwise isobaric witnesses distinguish
same-spectrum alternatives from alternatives accepted elsewhere; there is no
transitive compatibility clustering. Recovery uses the frozen candidate
denominator and at-least-one held-out support, with literal full-length and
isobarically ambiguous support reported separately.
Literal-sequence gains/losses are retained alongside I/L-normalized counts;
appended PSM, spectrum and sequence units remain separate.

Source attribution is applied after the accepted PSM/ion/peptide intersection.
It consumes primary `Protein` and alternative `Mapped Proteins` accessions,
resolved against the bound target FASTA IDs; no new sequence mapper is used.
Literal and I/L-normalized peptide summaries aggregate all accepted observations.
The disjoint categories are reference/shared, explicit AN-only, and unresolved:
any known reference assignment takes precedence, while unknown accessions or
missing primary assignment prevent an AN-only claim. Separate flags retain
shared-source and unresolved-accession audits even under reference precedence.
Both AN source attribution and candidate recovery require a native-offered
intact chemical form. MSFragger can report an AN accession for a reference
peptide that is merely a substring of its parent; those AN assignments are
rejected and retained in the audit while valid reference assignments remain.
An accession alone cannot grant artificial terminal chemistry or establish
full-length recovery.

Native scan and charge must agree with the owned raw spectrum. Reported and theoretical
precursors must satisfy the frozen package isotope/ppm windows; calibrated
report m/z remains an annotation rather than an acquisition identity check.
The frozen `override_charge=false` retains positive known native charges outside
the `precursor_charge=1 4` guessing range; that range is not a native-charge cap
([MSFragger parameter semantics](https://github.com/Nesvilab/MSFragger/wiki/Setting-the-Parameters#precursor_charge)).
An accepted identification outside those frozen windows remains accepted for
descriptive gains/losses, but its comparisons are explicitly unresolved, never
negative. Do not round it into coverage or silently remove it. Qualified figures
may show observed positive recovery without treating the remaining candidates as
proven non-recoveries; retain the scientific `INCOMPLETE.json` marker and publish
the coverage qualification separately.
Results are descriptive technical-repeat comparisons, not biological
replication or a claim of 1% error among additions.

## UHGP-90 representative-selection mechanism

The `uhgp_clustering_*` commands implement the separate catalogue-clustering
analysis in a fresh canonical shared `outputs/uhgp_clustering_mechanism_<timestamp>/`
directory. They do not run new spectral searches, change Figure 5, or edit the
manuscript. Submit substantial stages with `sbatch`; use `p.hpcl93` and
`p.hpcl94c` according to measured CPU, memory and I/O throughput. Parallelize
independent protein pairs and observation-owned screening work, rather than
reserving cores for serial processing.

The frozen main population is the reconciled paired pooled **PSM-derived**
identification population. Separately filtered peptide-report membership is an
annotation, not a replacement acceptance gate. Appended assignment considers
primary and mapped proteins; literal/full-length, normalized/full-length and
subsequence recovery remain distinct. AN+-exclusive membership is not inferred
from appended assignment.
The clustering population and its existing source annotations remain frozen.
The prospective reinjection disjoint-source policy is not substituted into this
analysis or Figure 5's historical primary-accession counts.


- `uhgp_clustering_population` binds the actual paired reports, search settings,
  target FASTAs and acquisitions and retains accepted observation ownership.
- `uhgp_clustering_mapping validate` compares streamed exact witnesses with
  package `peptide_search`, exhaustive overlapping coordinates and alternate
  byte partitions. `run` scans every accepted appended peptide against the full
  target baseline and UHGP-100, retaining every physical protein occurrence.
  Coordinates are zero-based, half-open; `record_index` is physical FASTA order.
  Historical spectrum-constrained negatives cannot establish exact absence.
  The scan verifies completed population fingerprints and requires the baseline
  digest to match the frozen searched target FASTA; a microbial-only subset
  cannot certify absence from the human- and contaminant-inclusive search space.
- `uhgp_clustering_links audit-archive` binds the release-specific archive
  FASTAs and membership tables. `extract-links` joins UHGP-100 representative
  → original member → UHGP-90 representative. Both membership TSVs are headerless:
  column one is the catalogue representative, column two the original protein.
  All original-member witness triples, missing links and conflicting original
  memberships remain auditable. Extracted representatives must also match a
  full literal protein sequence in the actual searched baseline.
- `uhgp_clustering_align --output-root ROOT --workers N` uses Biopython's global
  affine aligner on actual linked proteins, with bounded parallel pair batches.
  Matching treats I/L as equivalent; displayed alignments retain literal source
  spelling, so an I/L glyph difference is not evidence of distinguishable variation.
  Direct original-member assignments and indirect UHGP100-cluster routes stay
  distinct: the latter provide context but cannot certify omission of a locus
  in the peptide-bearing protein itself. The [published UHGP method](https://www.nature.com/articles/s41587-020-0603-3)
  permits partial coverage even at 100% identity, so cluster membership does not
  establish full-protein identity. Its declared alignment criteria require a unique
  optimum, adequate paired identity/coverage, and immediate exact flanking
  anchors for named local differences. Ambiguous, unlinked, conflicting and
  unsearched-representative cases remain unresolved. An exact peptide retained
  in a searched representative contradicts global absence and stops publication
  for reconciliation.
- `uhgp_clustering_spectra` retains each accepted observation's own raw peaks,
  precursor and modified form. Reference alternatives use the package's frozen
  chemistry and depth-free reachability, not a two-substitution cap. Package
  rewrite witnesses remain separate from exhaustive frozen-chemistry witnesses:
  an allowed precursor- and fragment-compatible reference peptidoform can veto
  absence even when its backbone is outside the unmodified rewrite graph.
  Local distinguishing evidence is evaluated at changed positions or boundaries;
  precursor incompatibility alone is not a locally distinguishing fragment.
  Nontryptic aligned regions are labelled context, not searchable alternatives.
  Native-domain execution reuses the frozen protein partitions, not the earlier
  fixed-modified-mass indexes: run `index --root ROOT --shard N --native-digest
  PATH` for every partition and build its compact `reinjection_catalog`.
  `catalog-reference --root ROOT` requires every occurrence partition and catalog
  before publishing the complete reference descriptor. Run `owners --root ROOT
  --block-size 2048` once to assign all accepted owners to global mass-contiguous
  blocks, and `prepare-local --root ROOT --native-digest PATH` to bind linked
  alternatives to the same native digestion definition. Then run `assess --root
  ROOT --shard N` for every owner block and `merge --root ROOT`. These commands
  change computational partitioning and correct reference-domain coverage; they
  do not select a new accepted peptide population or launch new searches.
  Owner-block identities bind path, size and SHA256; assessment entry, exit and
  merging validate that same immutable content identity.
- `uhgp_clustering_report --root ROOT` aggregates completed evidence into
  distinct-peptide flow, overlapping mechanism memberships and auditable
  examples. Counts supported at one locus and consistently across all assessed
  loci are separate. Every eligible peptide stays in the denominator, including
  unresolved and incompletely screened cases.
  Table canvases use measured text height with a stroke-sized vertical margin.
  Spectrum labels use measured horizontal spacing and leader lines when displaced;
  peak coordinates and selected ion evidence stay unchanged. Publication rejects
  overlapping ion labels as well as overflowing or insufficiently filled panels.

Stage records distinguish completed negative searches from interruptions or
unsupported evidence. The strongest reported subset requires exact catalogue
support, full-baseline absence, authoritative linkage, an interpretable omitted
locus, local distinguishing spectral evidence and complete reference screening
without a compatible explanation. These results are not matched-metagenome
validation, strain identification, evolutionary direction, novel proteins or
addition-specific error control.
