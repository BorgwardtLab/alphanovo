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
artifacts. Do not reuse `matches/`, `summary/`, or `verification/perrun/` across
prediction sets.

The upstream `summarize` command writes `summary/analysis_runs.csv` directly from
the complete filtered match table. DDA searches cannot start from an unbound run
list: the root `PROVENANCE.json` records its digest and row coverage.

The publication analysis uses run-level peptide support. `dda_verification.py per-run`
searches one run's spectra against that run's prediction CSV over the selected background.
Run-level support for panels c–f comes from the `uhgp90` search: if FragPipe accepts a
normalized peptide in that run, whichever entry it credits, the filter retains every
prediction row with that normalized peptide in the run. The `preds` search feeds only the
conversion supplement; it has no competing proteome, so its retained count is not a
precision estimate.

Panel b compares two provenance-bound UHGP-90 + human + cRAP searches over the same run
cohort. `AN-` reads `uhgp90_standard`, which searches the catalogue alone. `AN+` reads
`uhgp90`, which searches the same catalogue with that run's AlphaNovo sequences appended;
`extend_fasta` screens those sequences against the catalogue first, so every appended entry
is absent from it by construction. The panel reports accepted spectra and cohort-distinct
I/L-normalized sequences for each search on separate y axes. AN+ stacks assignments to the
catalogue and to appended entries; AN- rejects any appended assignment.

For spectra, the reader uses `Spectrum`, `Spectrum ID`, `Scan`, or `Scan Number` together
with `Spectrum File` when one is present, and rejects duplicate accepted identifiers. If
none is present, it explicitly counts accepted rows. The comparison reports the two observed
searches as-is. It computes no difference or inferential statistic.

CLI summaries and Figure 5 use one source partition: `microbial`, `human`,
`contaminant`, `shared`, `unmatched`, and `unsearchable`. A row matching two or more
reference partitions is `shared`. Match routes are not source categories. The taxonomic
containment hierarchy uses exact and bag genome evidence. Displayed species share a
sector when their displayed GTDB lineages share the same displayed genus; genus sectors
are nested within their displayed phylum. Sector order, width, and radial distance are
layout only. They do not encode abundance and have no evolutionary meaning. The outer
log-count bars carry the quantitative encoding. A microbial row rescued only by mass
remains in the distinct-peptide denominator as unresolved because a peptide-only mass hit
supplies no genome assignment.

```
summary/FIGURES_PROVENANCE.json      producer, root analysis, lineage, full validated DDA completion payloads, and output identities
summary/fig5.pdf                    full-width unlettered composite: design, AN-/AN+ accepted spectra and sequences, descriptive Jaccards, source attribution, taxonomic resolution, taxonomic containment hierarchy
summary/fig5.svg                    editable vector artwork
summary/fig5.png                    600 dpi raster
summary/fig5_preview.png            screen preview at 200 dpi
summary/fig5_legend.*               standalone AN+ basis/appended and phylum legend with the non-phylogenetic sector interpretation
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
`species_by_sample_legend.{pdf,svg,png}` with either panel; the phylum key remains in
`fig5_legend.*`. Figure provenance binds all three species legend files, so a missing
or changed legend invalidates the figure family.

The composite has no scripted panel letters and embeds neither the assignment nor phylum
legend. Use `fig5_legend.*` beside the Figure 5 family. Artwork uses 5 to 7 pt final-size
type and is intended for two-column placement in the Springer Nature Overleaf template:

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

```bash
cd experiments/metaproteomics_explorations
export REPO=/path/to/stable/alphanovo
export OUTPUT_ROOT=/path/to/output_root
export PREDICTIONS_DIR=/path/to/prediction_csvs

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
`AUGMENTED=0|1`. It passes `--no-augmented` or `--augmented` to the same `per-run`
transaction and checks the corresponding completion directory. `per-run` rebuilds stale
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

## Local subcommands

These commands default to `outputs/metaproteomics_explorations`, resolved from the
process working directory. Pass `--output-root` to read or write another root.

```bash
uv run python experiments/metaproteomics_explorations/cli.py --help
```

Build Figure 5 from the materialized outputs and the five per-run DDA arms, and remove
summary files that neither `PROVENANCE.json` nor `FIGURES_PROVENANCE.json` binds:

```bash
uv run python -m experiments.metaproteomics_explorations.figures taxonomy \
  --output-root /path/to/output-root --prune-unprovenanced
```

`taxonomy` also writes the frames the composite is drawn from
(`summary/fig5_supported_rows.parquet`, `summary/fig5_peptide_lca.parquet`, and the pooled
`summary/fig5_search_assignments_uhgp90.csv`). After a layout-only change, redraw the
composite and its legend from those frames without recomputing support or taxonomy:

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
