# Metaproteomics explorations

Match high-confidence alphanovo de novo peptides from Peter's stool
metaproteomics samples against a broad gut protein reference (MGnify **UHGP-90**,
v2.0.2) plus **human** (UniProt UP000005640) and **contaminant** (cRAP)
partitions, and report per sample how many confident peptides each source
explains — with a shuffled-decoy entrapment FDR.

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
Both arms of the sweep run over the same shards and the same pattern file — the target arm
over the real catalogue, the decoy arm over the composition-preserving shuffled one, which
is size-matched by construction — and their ratio is the entrapment rate in
`matches/anchor_bag/rescue_fdr.json`. Read a rescued count as an upper bound on what the
reference can explain, not as added identifications.

`fold-bags` and `fold-mass` both fail loudly when an arm's output is absent. A
prepared-but-never-run sweep previously read as zero rescues, which is indistinguishable
from a measured null in every downstream summary.

**The mass sweep (`mass-sweep`, `04_mass.sbatch`, `fold-mass`) is the generalized
mass-equivalence layer.** It runs the same `extend_fasta` matcher the verification side uses
to deny novelty — the swap table at its mass tolerance, single↔di and di↔di pairs, plus
carbamidomethyl variants — so matching and denial share one equivalence relation. It applies
to every peptide whether or not the model was uncertain, its decoy arm prices that expansion
per source, and `fold-mass` composes on top of the bag layer: `matched_by` ranks
`exact > bag > mass` because the three do not carry the same weight.

## Artifacts (not committed)

Everything lives under `--output-root`
(default `/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations`):

```
reference/   raw downloads, microbial.faa / human.faa / contaminant.faa, MANIFEST.json
reference/shards/   record-aligned shards + shards.json / decoy_shards.json
matches/     peptide_matches.parquet, one row per confident prediction; matched_by names its layer
matches/rust/       {source}_hits.tsv exact peptide->protein, {source}_proteins.stats.json
matches/anchor_bag/ patterns.txt, hits/{bag,bag_decoy}_shard_*.tsv,
                    microbial_bag_genome_hits.tsv (rescued peptide->genome, read by the LCA),
                    rescue_fdr.json (chosen min_anchor plus yield and entrapment at every rung)
summary/     per_sample_summary.csv, entrapment_fdr.json, per_sample_breakdown.png
```

A root reuses another's `reference/` by symlink: the catalogue depends on the release, not on
the predictions, so a rerun against a new checkpoint only needs its own `matches/` and
`summary/`. `figures.py` reads the per-run searches from `<root>/verification/perrun/preds`,
so symlink that too when the searches live under their own verification root.

The publication composite is generated under `summary/`. It covers **48 runs**: the
four replicate arms, after two acquisition series are dropped everywhere. The
differential-centrifugation series is a fractionation experiment rather than a stool
sample in its own right, and the one-piece "finest cut" series subsamples a single
stool specimen, so it measures within-specimen heterogeneity while the retained arms
form a hierarchy of between-sample variance. **It is built from the prediction rows a
search engine recovered, not from the raw confident predictions:**
`dda_verification.py per-run` searches each run's spectra against that run's own de
novo peptides over a cRAP background (MSFragger/FragPipe, 1% FDR), and `figures.py`
keeps only the rows that search confirmed, roughly three quarters of them. That
search has no competing proteome and confirms a peptide from the same spectrum that
predicted it, so it drops predictions no search recovers at all rather than
corroborating the rest independently; the retained count is not a precision estimate.
Run the per-run searches before regenerating the figure.

Panel b is the additions comparison: the same spectra searched twice against the
`human` basis (human.faa + contaminant.faa), once bare (`--no-augmented`, under
`verification/perrun/human_standard`) and once with each run's own predictions
appended (`verification/perrun/human`). The stacked segment is what AlphaNovo adds
over the conventional host+contaminant search; peptide counts are pooled
mass-equivalence classes, and the AlphaNovo class count is the prediction-only set
difference, so an isobaric re-spelling of a basis peptide is never sold as a gain.
Both arms must cover every analysed run or `figures.py` refuses to draw. Read the
additions as "beyond the host proteome", not "absent from any reference": most of a
stool sample is bacterial, so a peptide can be new to this basis and still sit in
UHGP-90.

```
summary/fig5.pdf                    full-width composite: design, AlphaNovo search gain, reproducibility, hit provenance, taxonomic resolution, taxonomy tree
summary/fig5.svg                    editable vector artwork
summary/fig5.png                    600 dpi raster
summary/fig5_preview.png            screen preview at 200 dpi
summary/species_by_sample_nbt.*     supplement: distinct peptides per species per run, as a heatmap
summary/species_by_sample_dots_nbt.*  the same matrix as dots: dot radius is log count, colour is phylum
summary/species_by_sample.csv       the matrix behind both, drawn species plus the pooled tail
summary/taxonomy_sankey_nbt.*       microbial supplement: the GTDB tree as conserved linear flows; grey sinks carry rows whose resolution stops
summary/prediction_conversion_nbt.*  supplement: share of appended search-space entries each run's search confirmed, per arm; prediction_conversion.csv has the per-run counts
summary/analysis_runs.csv           runs the composite covers; dda_verification.py reads this
summary/fig5_search_yield.csv       panel b's pooled counts; fig5_search_yield_by_run.csv has the per-run splits
summary/resolved_floor_evidence.*   why the resolved-positions floor: sweep entrapment per resolved count, as csv, chart and report (resolved_floor_evidence.py)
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

The publication files contain no in-figure titles and use 5–7 pt final-size
type. The composite is intended for two-column placement in the Springer Nature
Overleaf template:

```latex
\includegraphics[width=\textwidth]{fig5.pdf}
```

## Predictions

Latest alphanovo inference: 48 CSVs in
`/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/inference_jbd_epoch08`, decoded from
the `joint_bidirectional_epoch08` checkpoint. Filter: top beam (`beam_rank == 0`),
`score >= 0.9`, peptide length `>= 9`, and at least 9 spectrum-resolved residue positions
(pattern letters outside bag brackets); predictions below that floor leave the analysis
entirely. Earlier prediction sets live beside it under their own
directory; each root's `PROVENANCE.json` records which one built it, because the inference
script does not write the checkpoint into the CSVs.

## Run on the cluster

```bash
cd experiments/metaproteomics_explorations/slurm
./00_submit_chain.sh              # full: download -> prepare -> match-rust -> mass -> finalize
./00_submit_chain.sh match-rust   # resume from an already-built reference/ + shards/
```

Stages (`sbatch`, partition `p.hpcl94c`, chained with `afterok`):

| Stage | Script | What |
|---|---|---|
| download | `01_download.sbatch` | fetch + extract UHGP-90, human, cRAP; write MANIFEST |
| prepare | `02_prepare.sbatch` | shard partitions + build shuffled decoys |
| match-rust | `03_match_rust.sbatch` | Rust exact match per source → `matches/rust/*_hits.tsv` |
| mass | `04_mass.sbatch` | mass-equivalent rescue via the extend_fasta matcher, one job per source and arm (`04_submit_mass.sh`) |
| bags | `07_anchor_bag_fanout.sbatch` | anchor-bag rescue of the residual, one task per shard, `ARM=target\|decoy` |
| finalize | `05_finalize.sbatch` | merge exact hits onto predictions, fold `RESCUE=bags\|mass\|both\|none`, summarize |

Override `OUTPUT_ROOT`, `PREDICTIONS_DIR`, `N_SHARDS` via the environment.
`N_SHARDS` sets the shard count `02_prepare.sbatch` builds, so it must match the
`--array` range in `07_anchor_bag_fanout.sbatch`, which runs one task per shard.

## Local subcommands

```bash
uv run python experiments/metaproteomics_explorations/cli.py --help
```

Regenerate the composite from the materialized outputs:

```bash
uv run python -m experiments.metaproteomics_explorations.figures
```

Against UHGP-100 the taxonomy LCA loads a 190M-row hits table, which needs far
more memory than a login node should carry. Use `slurm/27_figures.sbatch` instead.

```bash
cd experiments/metaproteomics_explorations/slurm
sbatch --export=ALL,OUTPUT_ROOT=/path/to/root 27_figures.sbatch
```

## UHGP-100 rerun

`explorations_uhgp100/` holds an exact-only rerun with MGnify **UHGP-100**
(95.3M proteins) replacing UHGP-90 as the microbial partition, over the same 97
runs and predictions. Its `reference/` symlinks the existing verified
UHGP-100 FASTA plus the shared human/contaminant/GTDB-metadata files, so no
partition is downloaded twice; `reference/MANIFEST.json` records the provenance.

Reproduce with the chain stages, overriding the root (the shards and decoys are
only inputs to the rescue sweep, so `02_prepare` is skipped):

```bash
cd experiments/metaproteomics_explorations/slurm
ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_uhgp100
sbatch --cpus-per-task=32 --mem=128G --time=04:00:00 \
    --export=ALL,OUTPUT_ROOT=$ROOT,THREADS=64 03_match_rust.sbatch
sbatch --mem=96G --export=ALL,OUTPUT_ROOT=$ROOT 05_finalize.sbatch   # afterok
sbatch --export=ALL,OUTPUT_ROOT=$ROOT 27_figures.sbatch              # afterok
```

UHGP-100 matches 21.5M of 95.3M proteins and moves ~2.7% of prediction rows from
unmatched to microbial (55.1% → 57.8%). It also makes taxonomy markedly less
specific: the deepest-LCA species share falls from 34.1% to 12.6%, because 90%
clustering hides the other genomes carrying a peptide and inflates apparent
species-level resolution.

## Notes

- "Unmatched" means *not explained by UHGP-90*, not wrong: UHGP-90 clustering
  collapses homologs, so a real microbial peptide can be absent from a cluster
  representative. A pattern is reported as `unsearchable` rather than unmatched when the
  automaton can seed on nothing in it: no contiguous anchor of 4 residues, and no spaced
  set of anchors totalling 4 with a longest run of 3 (`is_searchable_pattern`).
- The existing exact-match run searched 20,000 composition-preserving shuffled
  proteins as a sampled entrapment control. Its shuffled/target match ratio is
  descriptive entrapment evidence, not a formal FDR and not a same-size decoy
