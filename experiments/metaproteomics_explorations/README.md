# Metaproteomics explorations

Match high-confidence AlphaNovo de novo peptides from Peter's stool
metaproteomics samples against MGnify UHGP-90 v2.0.2, human UniProt
UP000005640, and cRAP. Target and shuffled-catalogue counts are descriptive
coincidence controls. None of the layer ratios is a formal FDR estimate.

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

Everything lives under `--output-root`. Local Python commands default to
`outputs/metaproteomics_explorations`, resolved from the process working directory
and normally run from the repository root. SLURM scripts have no output-root default:
set `OUTPUT_ROOT` explicitly for every submission.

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

The upstream `summarize` command writes `summary/analysis_runs.csv` directly from
the complete filtered match table. DDA searches cannot start from an unbound run
list: the root `PROVENANCE.json` records its digest and row coverage.

Figure 5 counts **unique I/L-normalized peptide identifications**, not prediction rows
or spectrum matches. Panel b compares independent AN- and AN+ searches. Panels c-f
use AN+ identifications throughout; AN- is not unioned into their evaluated population.
Repeated observations of a peptide contribute once to the cohort-wide counts and once
per observed run to run-level counts.

Panel c compares the AN+ peptide sets identified in each run. Its Jaccard denominator is
the union of the two runs' sets, not their spectrum counts or pooled prediction support.

Panels d-f use only the distinct AN+ peptides with a completed UniRef100 search
and at least one taxonomic hit (`complete_hit`). Panel b retains the full AN+
identification cohort, so its AN+ total is larger. The underlying peptide-LCA
table retains the no-hit and incomplete-search peptides for provenance.

- **d:** one donut partitions the hit cohort into all-hit-LCA biological groups
  (bacteria/archaea, plants, fungi, human, viruses, other eukaryotes) and
  unresolved broad UniRef100 LCAs (root or cellular organisms). Each peptide
  occupies one sector; percentages use the complete-hit distinct-peptide
  denominator. UHGP-90 presence alone supplies no NCBI taxonomy. This is not
  reference-hit precedence, and plants do not establish dietary intake.
- **e:** taxonomic coverage by rank for the same hit cohort, without a
  viral/nonviral split. Each row shows the number and percentage of complete-hit
  peptides with a named assignment at that rank. Rows overlap; a peptide can
  contribute at several ranks. Missing ancestors are not inferred from a known
  descendant, so a lineage may contribute at a lower rank without a named domain.
- **f:** the phylum-assigned subset of those hits, with placed and hit-cohort
  counts shown separately. The display preserves a named viral lineage when one
  is available. Viral peptides without a named phylum remain in d/e and the hit
  denominator, but are not called out in the wheel; no artificial viral domain
  or phylum is inserted.

The wheel retains rank-specific support in parent and pooled nodes; it is not a
species-only chart and does not assign the entire hit cohort to displayed branches.
The separate historical GTDB preview remains spectrum-weighted and labels that unit.

Panel b compares two provenance-bound UHGP-90 + human + cRAP searches over the same run
cohort. `AN-` reads `uhgp90_standard`, which searches the catalogue alone. `AN+` reads
`uhgp90`, which searches the same catalogue with that run's AlphaNovo sequences appended;
`extend_fasta` screens those sequences against the catalogue first, and the `uhgp90` space
adds a depth-two generalized mass-equivalent screen (`screen-depth2` shards over the pooled appended set,
`merge-depth2-screen`; `build-fasta` and `per-run` drop every entry the merged table reaches),
so every appended entry is absent from the catalogue up to two composed substitutions by
construction. New generations inherit directional deamidation reversions from the package:
predicted D/E can match reference N/Q, but not the reverse. Historical searches retain
their original no-deamidation provenance. Every `uhgp90` search, pooled
and per-run, runs without ProteinProphet and filters at PSM, ion and peptide level.
Panel b draws only cohort-distinct peptide counts. In the artwork, **reference**
means the UHGP-90 + human + cRAP search FASTA, not the UniRef100 taxonomy search.
Within AN+, reference-only and appended-assigned peptides form a disjoint display
partition: any appended assignment puts a peptide in the appended partition, even
if another run assigned it to a reference entry. All AN+ spectrum owners still
contribute to its taxonomy. AN- rejects appended assignments and retains its own
independent peptide set.

The assignment CSVs retain spectrum counts for auditing, but these are not plotted as
peptide counts. The comparison reports the two observed searches without an inferential
statistic.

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
summary/fig5.pdf                    full-width composite: design, AN-/AN+ unique peptides, AN+ Jaccards, source/evidence classes, named ranks and taxonomy
summary/fig5.svg                    editable vector artwork
summary/fig5.png                    300 dpi raster
summary/fig5_preview.png            screen preview at 200 dpi
summary/fig5_taxonomy_legend.*      standalone group/phylum, reference/appended and independent-marker key
summary/fig5_species_contributions.csv  resolved species with disjoint catalogue/appended counts and nullable independent AN- markers
summary/fig5_species_contributions_by_run.csv  the same contributions within each AN+ run
summary/fig5_identifications_by_run.parquet  AN+ sample/norm memberships used by panel c
summary/fig5_peptide_sources.csv    panel d's complete-hit attribution categories, unique counts and hit-cohort denominator
summary/fig5_taxonomic_resolution.csv  complete-hit explicit named-rank counts for panel e
summary/species_by_sample_legend.*  standalone depth-fill and dot-size legend for both species-by-sample supplements
summary/species_by_sample_nbt.*     supplement: distinct peptides per species per run, as a heatmap
summary/species_by_sample_dots_nbt.*  the same matrix as dots: dot radius is log count, colour is phylum
summary/species_by_sample.csv       the matrix behind both, drawn species plus the pooled tail
summary/prediction_conversion_nbt.*  supplement: share of appended search-space entries with run-level peptide support; prediction_conversion.csv has per-run counts
summary/analysis_runs.csv           complete filtered cohort, produced upstream and bound by PROVENANCE.json
summary/fig5_search_assignments_uhgp90.csv  panel b's cohort-aggregated AN-/AN+ spectra and distinct peptide sequences; fig5_search_assignments_uhgp90_by_run.csv has per-run counts and the spectrum counting unit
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
`species_by_sample_legend.{pdf,svg,png}` with either panel. The Figure 5 composite carries
panel b's fill key under its title, the tree's bar-scale key, and a compact **Taxonomy legend**
directly beneath panel f, confined to its column. **Group · phylum · distinct peptides**
and **Peptide contribution** are separately titled blocks. The former pairs readable
groups with formal phyla, including plants–Streptophyta and animals (including human)–Chordata.
Standard Matplotlib legends arrange their entries; marker definitions sit below the
contribution key. A separate food-associated data inset occupies the remaining footer width.
The footer clears the lowest rendered wheel label rather than its square axes boundary.
The source-panel denominator, final rank row, taxonomy key and food entries share
one bottom baseline at the canvas edge. Panel e has no explanatory footer; its
rank rows fill the available panel height. Footer text uses the minimum publication
size from `plot_settings`; panel letters retain the figure-wide hierarchy.
Panels d and e use the same full column boundaries as b and c, respectively, including
the upper panels' axis-label space. Panel d's single donut shows the biological-source
groups and broad UniRef LCA sector, with labels beside the ring and the hit-cohort
denominator beneath it. The key and ring diameter are measured within the fixed column
without reducing publication type size.
The wheel is scaled within its column while its text and legend width stay unchanged.
The schematic yields spare height to the measured footer as the source list grows.
Only colour labels, contribution swatches and brief marker definitions appear in the key.
Methods and caveats belong in the caption, not above the wheel.
The page is sized from the rendered wheel and measured footer together, excluding unused
polar-axes margin. The standalone taxonomy legend retains the bottom-aligned arrangement
and remains the shared key for the species supplements.
Figure provenance binds the species legend files, so a missing or changed legend invalidates
the figure family.
Screen previews are downsampled from the publication PNG, so font-metric changes at a
lower raster resolution cannot move or clip tightly fitted labels.

The food inset uses an explicit NCBI species-taxid-to-common-name mapping in
`FOOD_HIGHLIGHT_LABELS`, not a rule that calls every plant a food. It highlights sesame,
cacao, faba bean, poppy, lentil, wheat, cattle, oat, pea, chicken and pig as selected
familiar food-associated examples; it is not an exhaustive food inventory. It does not
change the wheel's taxon selection or the full species tables.
`figure_foods.py` reuses `species_contribution.species_counts` on the same cohort LCA table.
Count pairs read **reference / appended**: distinct species-resolved AN+ peptides with
the same disjoint assignment partition used in b and f. When independently assessed,
blue, bold names with `*` mark absence of detected AN- species support, not absence of
reference assignments in the selected food subset. Unassessed comparisons receive no
star or name emphasis. Neither a food association nor an AN-only flag establishes
dietary intake, a newly discovered species or species-level FDR control.

The composite scripts panel letters `a` through `f` in reading order. Panel d's
donut sectors sum to its complete-hit cohort denominator. Panel e's widest rank
fills the available width; narrower ranks retain their relative counts on the
same count scale. Its percentages use the same complete-hit denominator.
The taxonomy disc uses phylum hues for containment and separate reference/appended
bars. Its group–phylum key and panel d share common-LCA ancestry. Workflow accents and
appended-AN food counts
share AlphaNovo blue, taxonomic resolution uses a sequential blue ramp, and panel d
retains its muted source-partition colours.
Unmatched or unresolved material is neutral grey rather than a competing bright accent.
Artwork uses 5 to 7 pt final-size type, with 7 pt bold panel labels, and is intended for
two-column placement in the Springer Nature Overleaf template:

```latex
\includegraphics[width=\textwidth]{fig5.pdf}
```

## AN+ package-rule remapping

`package_mapping.py` remaps the complete accepted **AN+ augmented-search cohort**:
both original catalogue and appended AlphaNovo assignments. It does not select only
AlphaNovo-assigned identifications, add a prediction-score filter, or run AN- mapping.
Frozen evidence-file identities and absolute row offsets preserve every PSM owner;
the preparation verifies spectrum uniqueness and the complete frozen AN+ census.

This is a local analysis workflow. Its frozen provenance, catalogue and taxonomy
helpers under `outputs/anchor_*` are required alongside the retained native preparation;
they are not part of a fresh checkout. Keep those source artifacts unchanged. Matching
itself uses package functions. The focused `test_metaproteomics_package_*.py`
regressions require the same local helper artifacts.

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

Shared sequence queries, modified forms and owner-specific bags are factored in SQLite.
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
  --output outputs/package_mapping/scan_shared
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

`package_mapping_reduce_concurrent` is the DuckDB analysis entry point. It replaces
per-hit SQLite inserts and custom process-pool merging with native threaded
deduplication and joins. Scientific taxonomy attribution and output writing reuse
the existing reducer. Python taxonomy resolution remains sequential.

Submit from the repository root with `sbatch`, a CPU allocation matching `--threads`,
and node-local scratch. For example, the payload of an allocation with sufficient
memory is:

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_reduce_concurrent \
  --prepared outputs/package_mapping/preparation \
  --scan-output outputs/package_mapping/scan \
  --output outputs/package_mapping/reduction_duckdb \
  --scratch-root /scratch --threads "$SLURM_CPUS_PER_TASK" --memory-gb 32
```

`--memory-gb` limits DuckDB-managed memory, not total process RSS; reserve additional
memory for Arrow batches and the existing taxonomy resolver. Native joins and sorts
spill to scratch. No database server or durable database is introduced: the temporary
DuckDB file and spill files are removed after the three Parquet outputs are copied
and verified. `REDUCTION.json` is published last.

Use a fresh output directory, not an existing serial reduction's partial database.
No reference scan or spectral search is repeated. Comparisons against serial results
are local analysis checks, not a separate benchmark framework. Existing jobs and their
figure dependencies are not changed by this command.

Artifacts default to ignored `outputs/package_mapping/`: `PREPARATION.json` under
`preparation/`, `WORK.json`, partition completions and `SCAN.json` under `scan/`, and
`REDUCTION.json`, `owner_outcomes.parquet`, `peptide_maps.parquet` and
`memberships.parquet` under `reduction/`. `mapping_by_assignment.csv` and the
figure-ready tables are under `figure_update/data/`. Stage logs sit outside fresh
stage directories. Progress defaults to roughly one minute plus stage completions;
the scan aggregates counters in the parent without per-query logging or periodic
rewrites of the growing completion manifest.

Run only the package mapping pipeline and its dependent reduction and figure steps;
no native interim mapping or figure is required. The figure payload uses the existing
published template as a read-only layout reference. It verifies the supplied AN+
identification counts against the prepared cohort and regenerates scientific tables
and artwork under `outputs/anchor_mapping_full/figure/summary/`.
The figure adapter verifies the full AN+ population and memberships, records the
package model, and leaves `an_only_species` unknown with
`baseline_comparison: not_performed`. It does not infer new species or absence from
AN- from catalogue assignment. Panel b uses bound search-identification counts;
those counts do not supply an AN- taxonomic comparison. Inspect the regenerated
artwork before publishing it to the shared summary directory.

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
`NEW_ROOT`. The annotation worker count and scan worker count must match their
respective CPU allocations:

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_pooled \
  --launch-root "$SEARCH_LAUNCH_ROOT" --baseline-root "$BASELINE_ROOT" \
  --reference-preparation outputs/package_mapping/preparation \
  --output "$NEW_ROOT" --workers "$SLURM_CPUS_PER_TASK"
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_incremental \
  --prepared "$NEW_ROOT/preparation" \
  --previous-prepared outputs/package_mapping/preparation \
  --previous-scan outputs/package_mapping/scan \
  --output "$NEW_ROOT/scan" --workers "$SLURM_CPUS_PER_TASK"
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_reduce_concurrent \
  --prepared "$NEW_ROOT/preparation" --scan-output "$NEW_ROOT/scan" \
  --output "$NEW_ROOT/reduction" --scratch-root "$NEW_ROOT/scratch" \
  --threads "$SLURM_CPUS_PER_TASK" --memory-gb 192
uv run --no-sync python -m experiments.metaproteomics_explorations.package_mapping_figures \
  --prepared "$NEW_ROOT/preparation" --reduced "$NEW_ROOT/reduction" \
  --work "$NEW_ROOT/figure_update" \
  --search-assignments "$NEW_ROOT/fig5_search_assignments_uhgp90.csv"
```

The final command binds the fresh AN-/AN+ identification tables rather than copying
old template counts. Prediction-conversion supplements requiring a separate
prediction-only search are not carried over from the old cohort. Canonical Figure 5,
species panels and shared legends are regenerated in place; shared publication
directories and historical searches/mapping evidence remain untouched.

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
  --source outputs/package_mapping_pooled_20260924T074608Z \
  --output outputs/package_depth3_full_20260924/preparation \
  --workers 192 --query-groups 32 --memory-gb 1000
python -m experiments.metaproteomics_explorations.package_mapping_expanded scan \
  --prepared outputs/package_depth3_full_20260924/preparation \
  --output outputs/package_depth3_full_20260924/scan \
  --workers 192 --concurrent-groups 8
python -m experiments.metaproteomics_explorations.package_mapping_expanded reduce \
  --prepared outputs/package_depth3_full_20260924/preparation \
  --scan-output outputs/package_depth3_full_20260924/scan \
  --output outputs/package_depth3_full_20260924/reduction \
  --scratch-root outputs/package_depth3_full_20260924/scratch \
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
reduction commits baseline and per-group SQL transactions. Do not edit bound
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

The preserved depth-three preparation supplies the exact depth-two sequence
aliases without regenerating the depth-three closure. Completed legacy scan
partitions provide raw candidate supersets only: depth-three and old bag aliases
are excluded, and prior unconstrained taxonomic assignments are never reused.
Each reuse certificate binds reference, engine, native query-population and
partition provenance. Incomplete legacy groups can contribute individually
committed partitions; uncovered partitions are scanned freshly. The bounded bag
policy gets its own query groups. Production retains the legacy 32 sequence
groups and adds eight bag groups; neither queries nor hits are capped.

From the repository root, submit one allocation for all dependent stages:

```bash
export REPO="$PWD"
export SOURCE_ROOT="$PWD/outputs/package_mapping_pooled_20260924T074608Z"
export EXPANDED_ROOT="$PWD/outputs/package_depth3_full_20260924"
export OUTPUT_ROOT="$PWD/outputs/package_bounded_option3_20260925"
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
and reduction use bounded pools and the explicit SQL memory budget; heavyweight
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

Every SLURM entry point requires an explicit `OUTPUT_ROOT`; none falls back to the local
Python default. Reuse one exported value for the chain and every direct `sbatch` call.

```bash
cd experiments/metaproteomics_explorations/slurm
export REPO=/path/to/stable/alphanovo
export OUTPUT_ROOT=/path/to/stable/output_root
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

Panel d's tiers beyond the searched catalogue come from `attribution.py scan`, one SLURM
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
`outputs/anchor_mapping_anplus/INPUTS.json`. Evidence extraction retains accepted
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
separate provenance artifacts under `outputs/anchor_mapping_anplus/`; `launches.json`
records the submitted commands and allocations.

Submit the figure command to a compute node; it validates large nested provenance:

```bash
sbatch --partition=p.hpcl94c --cpus-per-task=32 --mem=64G --time=04:00:00 \
  --chdir="$PWD" --wrap='uv run --no-sync python -m outputs.anchor_mapping_figure \
    --mapping outputs/anchor_mapping_anplus/reduction_nvme \
    --baseline-mapping outputs/anchor_mapping_full/reduction_nvme \
    --work outputs/anchor_mapping_anplus/figure_update \
    --summary outputs/anchor_mapping_full/figure/summary --threads 32'
```

For layout-only changes, add `--reuse-data`: the completed catalogue and data manifests
are validated before reuse. Keep the canonical filenames, and publish a shared bundle
only after its new counts, artwork and provenance have passed validation.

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

These commands default to `outputs/metaproteomics_explorations`, resolved from the
process working directory. Pass `--output-root` to read or write another root.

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
