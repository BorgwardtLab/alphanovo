# Metaproteomics explorations

Match high-confidence AlphaNovo de novo peptides from Peter's stool
metaproteomics samples against MGnify UHGP-90 v2.0.2, human UniProt
UP000005640, and cRAP. Target and shuffled-catalogue counts are descriptive
coincidence controls. None of the layer ratios is a formal FDR estimate.

Any exact, accepted anchor-bag, or mass-equivalent hit maps the row. `matched_any` is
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

The publication taxonomic analysis uses cohort-pooled peptide support. `build-fasta`
combines every provenance-bound prediction file after the score, length, and resolved-position
filters into one `preds` FASTA over cRAP. `manifest` places every analysed mzML in one
FragPipe experiment against that FASTA. If the pooled search accepts a normalized peptide
assigned to an appended AlphaNovo entry, the filter retains every prediction row carrying
that peptide, regardless of run. The predictions-only target rate is not a precision estimate.

Panel b compares two provenance-bound UHGP-90 + human + cRAP searches over the same run
cohort. `AN-` reads `uhgp90_standard`, which searches the catalogue alone. `AN+` reads
`uhgp90`, which searches the same catalogue with that run's AlphaNovo sequences appended;
`extend_fasta` screens those sequences against the catalogue first, and the `uhgp90` space
adds a depth-two mass-equivalent screen (`screen-depth2` shards over the pooled appended set,
`merge-depth2-screen`; `build-fasta` and `per-run` drop every entry the merged table reaches),
so every appended entry is absent from the catalogue up to two composed substitutions by
construction. New generations inherit directional deamidation reversions from the package:
predicted D/E can match reference N/Q, but not the reverse. Historical searches retain
their original no-deamidation provenance. Every `uhgp90` search, pooled
and per-run, runs without ProteinProphet and filters at PSM, ion and peptide level, so panel
b and the pooled support behind panels d-f apply one FDR method. The panel reports accepted
spectra and cohort-distinct
I/L-normalized sequences for each search on separate y axes. AN+ stacks assignments to the
catalogue and to appended entries; AN- rejects any appended assignment.

For spectra, the reader uses `Spectrum`, `Spectrum ID`, `Scan`, or `Scan Number` together
with `Spectrum File` when one is present, and rejects duplicate accepted identifiers. If
none is present, it explicitly counts accepted rows. The comparison reports the two observed
searches as-is. It computes no difference or inferential statistic.

CLI summaries use one source partition: `microbial`, `human`, `contaminant`, `shared`,
`unmatched`, and `unsearchable`. A row matching two or more reference partitions is
`shared`. Figure 5's panel d refines that partition into the attribution tiers of
`attribution.py`: the searched catalogue by exact, anchor-bag, mass-equivalent and
deamidated match, then UHGP-100, the Gut Phage Database, the diet and fungal proteomes,
then UniRef100 split by NCBI superkingdom, then unmatched. The ring draws the tiers folded
by origin into the slices of `attribution.GROUPS` (microbial, phage / viral, human, diet,
fungal, other eukaryotic, cRAP, unmatched), largest first, every slice labelled directly;
a row shared between UHGP-90 and human is drawn as microbial;
`summary/fig5_attribution_tiers.csv` lists every tier with its group, rows and share, and
`summary/fig5_attribution_controls.csv` repeats
every tier on reversed peptide spellings with the tier order's sequential denominators. The taxonomic
containment hierarchy uses exact and bag genome evidence. Displayed species share a
sector when their displayed GTDB lineages share the same displayed genus; genus sectors
are nested within their displayed phylum. Sector order, width, and radial distance are
layout only; the caption states this. They do not encode abundance. The outer
log-count bars carry the quantitative encoding. A microbial row rescued only by mass
remains in the distinct-peptide denominator as unresolved because a peptide-only mass hit
supplies no genome assignment.

```
summary/FIGURES_PROVENANCE.json      producer, root analysis, lineage, full validated DDA completion payloads, and output identities
summary/fig5.pdf                    full-width lettered composite: design, AN-/AN+ accepted spectra and sequences, descriptive Jaccards, source attribution, taxonomic resolution, taxonomic containment hierarchy
summary/fig5.svg                    editable vector artwork
summary/fig5.png                    600 dpi raster
summary/fig5_preview.png            screen preview at 200 dpi
summary/fig5_attribution_tiers.csv  panel d's tiers with the slice each is drawn in, rows and share
summary/fig5_attribution_controls.csv  panel d's tiers with their reversed-spelling coincidence controls
summary/species_by_sample_legend.*  standalone depth-fill and dot-size legend for both species-by-sample supplements
summary/species_by_sample_nbt.*     supplement: distinct peptides per species per run, as a heatmap
summary/species_by_sample_dots_nbt.*  the same matrix as dots: dot radius is log count, colour is phylum
summary/species_by_sample.csv       the matrix behind both, drawn species plus the pooled tail
summary/prediction_conversion_nbt.*  supplement: share of appended search-space entries with run-level peptide support; prediction_conversion.csv has per-run counts
summary/analysis_runs.csv           complete filtered cohort, produced upstream and bound by PROVENANCE.json
summary/fig5_search_assignments.csv  panel b's pooled AN-/AN+ spectra and distinct normalized sequences; fig5_search_assignments_by_run.csv has per-run counts and the spectrum counting unit
summary/resolved_floor_legend.*     standalone legend for the resolved-position-floor data panel
summary/RESOLVED_FLOOR_PROVENANCE.json  resolved_floor_provenance/v1 producer, input graph, and exact output-family identities
```

The species supplement is the per-run check the composite cannot make. Figure 5 pools all
runs into one taxonomic containment hierarchy, so it cannot say whether a clade is
carried by every run or by one deep run. Rows are the species holding most of the
species-resolved signal; nearly all are present in every run. Columns are runs grouped
by arm. Cells are distinct peptides on a log scale, and the stacked marginal bar splits
each run's depth into the drawn species and pooled tail. Run depth varies by roughly
threefold, so read a cell against that bar rather than across columns. The drawn species,
pooled count, and each run's depth are root-specific and land in
`summary/species_by_sample.csv`; `figures.py` logs the retained-row and per-rank resolution
shares. Neither species panel embeds its depth or dot-size key. Use
`species_by_sample_legend.{pdf,svg,png}` with either panel. The Figure 5 composite carries
its own keys: panel b's fill key under its title, the tree's bar-length and phylum keys.
Figure provenance binds the species legend files, so a missing or changed legend invalidates
the figure family.

The composite scripts panel letters `a` through `f` in reading order. Panel d directly
annotates each minor source wedge to the left of its donut and the searched-catalogue wedge
beneath it, panel e narrows cumulative resolution
through a rank funnel, and the taxonomy disc keeps its bar-length and phylum keys. Cool hues
carry workflow and taxonomy, warm orange is reserved for unmatched or unresolved material,
and greys mark original-basis, cRAP, or pooled categories. Artwork uses 5 to 7 pt final-size
type, with 8 pt bold panel labels, and is intended for two-column placement in the Springer
Nature Overleaf template:

```latex
\includegraphics[width=\textwidth]{fig5.pdf}
```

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

The taxonomic peptide population additionally requires one pooled `uhgp90` search: run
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
(`summary/fig5_supported_rows.parquet`, `summary/fig5_peptide_lca.parquet`, and the pooled
`summary/fig5_search_assignments_uhgp90.csv`). After a layout-only change, redraw the
composite from those frames without recomputing support or taxonomy:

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
