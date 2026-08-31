# Metaproteomics explorations

Match high-confidence AlphaNovo de novo peptides from Peter's stool
metaproteomics samples against MGnify UHGP-90 v2.0.2, human UniProt
UP000005640, and cRAP. The shuffled catalogue is a descriptive coincidence
control, not a formal FDR.

Matching runs in two layers:

1. **Exact (Rust).** Peter's `fasta_extractor` (FastaLake) does memory-mapped,
   Rayon-parallel aho-corasick peptide→protein matching per source — I/L
   normalized, `score ≥ 0.9`, length `≥ 9`. ~13.8M proteins in minutes.
2. **Anchor-bag rescue (Python, streaming).** `anchor_bag_map.py search` streams the
   microbial shards past the pattern automaton in `alphanovo/utils/anchor_bag_matcher.py`,
   and `fold-bags` folds a hit in only where the exact pass missed the peptide. A pattern
   comes from `sequence_with_bags`: the bags are the regions the spectrum did not resolve,
   so a hit means the catalogue holds a sequence consistent with the spectrum's own
   ambiguity. Bags admit the isobaric swaps `N↔GG` and `Q↔AG` (`MASS_EQUIVALENCES`) and a
   pattern is searched only when it carries an anchor the automaton can seed on.

The rescue layer is scoped by what the model left ambiguous, which is the whole reason it
is defensible: expanding a bag-free peptide asserts an ambiguity the spectrum contradicts.
Both sweep arms consume the same manifest-bound pattern file and complete every
manifest-declared shard. `matches/anchor_bag/rescue_fdr.json` records the selected
anchor cut and the descriptive shuffled-to-target ratio. A rescued count is an
upper bound on what the reference can explain, not an added identification.

`fold-bags` fails loudly when either sweep arm is absent or incomplete. A
prepared-but-never-run sweep must not look like a measured null in downstream summaries.

## Artifacts (not committed)

Everything lives under `--output-root`
(default `/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations`):

```
reference/   FASTA partitions and MANIFEST.json
matches/rust/       exact hit tables and their input-bound MANIFEST.json
matches/MERGE_MANIFEST.json       prediction, reference, exact-hit, filter, code, row, and parquet identities
matches/peptide_matches_exact.parquet       preserved merge output validated before every summary
matches/peptide_matches.parquet             current exact or provenance-bound folded table
matches/anchor_bag/FOLD_MANIFEST.json       validated pattern and shard-completion identities plus selected anchor cut
summary/analysis_runs.csv         every run in the filtered match table, written before DDA
summary/per_sample_summary.csv, per_sample_breakdown.png
PROVENANCE.json       validated merge/fold lineage, current operating point, cohort, and summary-output digests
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
If FragPipe accepts a normalized peptide in that run, the filter retains every prediction
row with that normalized peptide in the run. The `preds` search has no competing proteome,
so the retained count is not a precision estimate.

Panel b compares two provenance-bound human+cRAP searches over the same run cohort. `AN-`
reads `human_standard`, which searches the basis alone. `AN+` reads `human`, which searches
the same basis with that run's AlphaNovo sequences appended. The panel reports accepted
spectra and cohort-distinct I/L-normalized sequences for each search. AN+ stacks assignments
to the original basis and appended entries; AN- rejects any appended assignment.

For spectra, the reader uses `Spectrum`, `Spectrum ID`, `Scan`, or `Scan Number` together
with `Spectrum File` when one is present, and rejects duplicate accepted identifiers. If
none is present, it explicitly counts accepted rows. The comparison reports the two observed
searches as-is. It computes no difference or inferential statistic.

CLI summaries and Figure 5 use one source partition: `microbial`, `human`,
`contaminant`, `shared`, `unmatched`, and `unsearchable`. A row matching two or more
reference partitions is `shared`. Exact and anchor-bag matches are routes into the same
source categories, not source categories themselves. Taxonomy uses only exact and
anchor-bag microbial rows; no mass-only route enters its denominator.

```
summary/fig5.pdf                    full-width unlettered composite: design, AN-/AN+ accepted spectra and sequences, descriptive Jaccards, source attribution, taxonomic resolution, taxonomy tree
summary/fig5.svg                    editable vector artwork
summary/fig5.png                    600 dpi raster
summary/fig5_preview.png            screen preview at 200 dpi
summary/fig5_legend.*               standalone AN+ basis/appended and phylum legend
summary/species_by_sample_nbt.*     supplement: distinct peptides per species per run, as a heatmap
summary/species_by_sample_dots_nbt.*  the same matrix as dots: dot radius is log count, colour is phylum
summary/species_by_sample.csv       the matrix behind both, drawn species plus the pooled tail
summary/prediction_conversion_nbt.*  supplement: share of appended search-space entries with run-level peptide support; prediction_conversion.csv has per-run counts
summary/analysis_runs.csv           complete filtered cohort, produced upstream and bound by PROVENANCE.json
summary/fig5_search_assignments.csv  panel b's pooled AN-/AN+ spectra and distinct normalized sequences; fig5_search_assignments_by_run.csv has per-run counts and the spectrum counting unit
summary/resolved_floor_evidence.*   descriptive entrapment sweep by resolved-position count, as csv, chart and report
```

The supplement is the per-run check the composite cannot make: Figure 1 pools all
runs into one tree, so it cannot say whether a clade is carried by every run or by
one deep one. Rows are the species holding most of the species-resolved signal, each
present in nearly every run, columns are runs grouped by arm, cells are distinct peptides on
a log scale, and the stacked marginal bar is each run's depth split into the drawn species
and the pooled tail. Run depth varies by roughly threefold, so read a cell against that bar
rather than across columns. The drawn species, the pooled count and each run's depth are
root-specific and land in `summary/species_by_sample.csv`; the retained-row and per-rank
resolution shares are logged by the `figures.py` run that produced them.

The composite has no scripted panel letters and embeds neither the assignment nor phylum
legend. Use `fig5_legend.*` beside the Figure 5 family. Artwork uses 5 to 7 pt final-size
type and is intended for two-column placement in the Springer Nature Overleaf template:

```latex
\includegraphics[width=\textwidth]{fig5.pdf}
```

## Prediction input

This workflow consumes an existing directory of `*_predictions.csv` files. It does not
produce predictions. `merge` records the resolved path, size, modification time, and
SHA-256 digest of every CSV. The retained filter uses the top beam, score at least 0.9,
peptide length at least 9, and at least 9 spectrum-resolved residue positions. A changed
CSV, reference manifest, exact hit table, bag manifest, producer file, or output digest
invalidates the lineage before folding or summarizing.

## Run on the cluster

```bash
cd experiments/metaproteomics_explorations/slurm
export PREDICTIONS_DIR=/path/to/prediction_csvs
./00_submit_chain.sh              # exact match -> target/decoy bag arrays -> bag fold
./00_submit_chain.sh match-rust   # resume from an already-built reference/ + shards/
```

Stages (`sbatch`, partition `p.hpcl94c`, chained with `afterok`):

| Stage | Script | What |
|---|---|---|
| download | `01_download.sbatch` | fetch and extract UHGP-90, human, and cRAP; write MANIFEST |
| prepare | `02_prepare.sbatch` | shard partitions and build shuffled decoys |
| match-rust | `03_match_rust.sbatch` | exact match per source into `matches/rust/*_hits.tsv` |
| bags | `07_anchor_bag_fanout.sbatch` | target and decoy anchor-bag arrays, one task per shard |
| finalize | `05_finalize.sbatch` | merge exact matches, fold completed bag sweeps, write analysis_runs.csv, summarize, and atomically publish PROVENANCE.json |

Override `REPO`, `OUTPUT_ROOT`, `PREDICTIONS_DIR`, `N_SHARDS`, and
`BAG_ARRAY_CONCURRENCY` through the environment. `02_prepare.sbatch` builds `N_SHARDS`
shards. `00_submit_chain.sh` submits each bag arm as
`0-(N_SHARDS-1)%BAG_ARRAY_CONCURRENCY`; the worker script has no fixed array range.

## Per-run DDA verification

Run upstream `summarize` first. It publishes the complete cohort and root provenance.
Then submit one array for each required search. Panel b requires `SPACE=human` with both
`AUGMENTED=0` for `human_standard` and `AUGMENTED=1` for `human`:

```bash
cd experiments/metaproteomics_explorations
export REPO=/path/to/stable/alphanovo
export OUTPUT_ROOT=/path/to/output_root
export PREDICTIONS_DIR=/path/to/prediction_csvs
for AUGMENTED in 0 1; do
  sbatch --export=ALL,SPACE=human,AUGMENTED="$AUGMENTED" slurm/23_dda_verify_perrun.sbatch
done
```

The launcher accepts only `AUGMENTED=0|1`. It passes `--no-augmented` or `--augmented` to
the same `per-run` transaction and checks the corresponding `human_standard` or `human`
completion directory. `per-run` rebuilds stale directories, creates the database and
configs, runs FragPipe once, validates `psm.tsv` and `filter.log`, then atomically publishes
`COMPLETE.json`. The completion identity binds the prediction CSV, mzML, background FASTA,
workflow, generated configs, available tool identities and versions, search arm, filters,
cohort, producer code, and accepted outputs.

Every figure reader validates root provenance, the recorded run manifest, both complete run
cohorts, and each run's `COMPLETE.json`, including source, generated-input, and output
identities. Missing, extra, partial, or stale runs stop rendering.

## Local subcommands

```bash
uv run python experiments/metaproteomics_explorations/cli.py --help
```

Regenerate the composite from the materialized outputs:

```bash
uv run python -m experiments.metaproteomics_explorations.figures
```


## Notes

- "Unmatched" means *not explained by UHGP-90*, not wrong: UHGP-90 clustering
  collapses homologs, so a real microbial peptide can be absent from a cluster
  representative. A pattern is reported as `unsearchable` rather than unmatched when the
  automaton can seed on nothing in it: no contiguous anchor of 4 residues, and no spaced
  set of anchors totalling 4 with a longest run of 3 (`is_searchable_pattern`).
