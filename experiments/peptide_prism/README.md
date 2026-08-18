# Peptide-PRISM integration

Shared code and dataset-specific settings are stored separately:

- `alphanovo/peptide_prism/` contains prediction conversion, output parsing,
  target-decoy filtering, and genomic-annotation aggregation.
- `alphanovo/cli/peptide_prism.py` exposes those operations as Typer commands.
  Callers supply input and output paths, score calibration, peptide-length
  bounds, FDR thresholds, and annotation priorities.
- `scripts/peptide_prism/` contains the generic GEDI adapter and the patched
  Peptide-PRISM FDR resource.
- `mpnst/` contains the MPNST dataset paths, score calibration, genome choice,
  annotation priority, compute resources, and launchers.

Shared modules contain no MPNST, A375, plasma, worktree, or cluster-data paths.

## Package CLI

Run from the repository root:

```bash
uv run --frozen python -m alphanovo.cli.peptide_prism --help
```

The commands are:

- `convert-file`: convert one AlphaNovo prediction CSV to Peptide-PRISM's
  PEAKS-formatted input using supplied score anchors and peptide-length bounds.
- `convert-cohort`: fit the supplied percentile calibration independently for
  each prediction CSV, then write PEAKS-formatted CSVs, `manifest.tsv`, and
  `calibration.json` (per-file `lo` and `hi`, plus shared `min_len` and
  `max_len`) to an explicit output directory.
- `aggregate`: filter and aggregate an explicit Peptide-PRISM output directory
  using an explicit annotation priority.

## Generic GEDI runner

`scripts/peptide_prism/run_prism.sh` runs one CSV that is already in
Peptide-PRISM's PEAKS-compatible input format. The CSV does not need to come
from PEAKS: `convert-file` and `convert-cohort` create PEAKS-formatted CSVs from
AlphaNovo predictions with `Fraction`, `Scan`, `Peptide`, integer `ALC (%)`,
and provenance `length` columns. The runner does not convert arbitrary CSV
schemas.

The dataset launcher must export `PRISM_GEDI`, `PRISM_GENOME`, `PRISM_XMX`,
`PRISM_CATEGORIES`, `PRISM_MIN_LENGTH`, `PRISM_MAX_LENGTH`, and `PRISM_RLIB`.
`run_prism.sh` does not select dataset defaults.

The runner prepends `scripts/peptide_prism/fdr_patch` to GEDI's classpath.
GEDI 1.0.6f otherwise enters its mixture fit for peptide lengths without a
fitted decoy/reference model, which can abort or reuse the previous length's
model. The patch resets model state and skips those uncontrolled lengths
without modifying the shared GEDI jar.

## MPNST workflow

[`mpnst/README.md`](mpnst/README.md) documents the GRCh38/Ensembl-110 MPNST
HLA-I search.

## Personal proteome generation

[`personal_proteome_panel/`](personal_proteome_panel/) builds the per-donor variant
proteomes the origin panels search: VEP plus `vcf2maf` turn a Mutect2 VCF into a MAF,
then `vcf_to_fasta.py` and `merge_cohort_fasta.py` turn that MAF into per-donor and
cohort FASTAs. Stage 2 runs on a login node because it fetches RefSeq transcripts from
NCBI Entrez, which compute nodes cannot reach. Submit the SLURM stages from the
repository root so `SLURM_SUBMIT_DIR` resolves the script directory.

## Plasma panel series

The plasma plotting commands read finalized tables for the paired 18-donor
cohort. They do not run searches or alter the finalized tables. Every
Matplotlib panel writes compact, unlettered PNG and PDF files plus a
self-contained HTML document with the same SVG embedded inline. Legends and pie labels
are drawn directly in their data panels rather than exported as separate
panels. The Plotly Sankey writes PDF, SVG, and PNG plus deterministic standalone
HTML containing the exported SVG, with no Plotly JavaScript.
`plasma_panel_gallery` embeds all 30 static-SVG HTML panels in narrative order
as one self-contained gallery.

Run each entry point from the repository root:

```bash
uv run --frozen python -m experiments.peptide_prism.ig_panels --help
uv run --frozen python -m experiments.peptide_prism.plasma_bcr_panels --help
uv run --frozen python -m experiments.peptide_prism.plasma_bcr_validation_panels --help
uv run --frozen python -m experiments.peptide_prism.plasma_sample_panels --help
uv run --frozen python -m experiments.peptide_prism.plasma_private_ig_panels --help
uv run --frozen python -m experiments.peptide_prism.plasma_literature_panels --help
uv run --frozen python -m experiments.peptide_prism.plasma_sankey --help
uv run --frozen python -m experiments.peptide_prism.plasma_sankey_plotly --help
uv run --frozen python -m experiments.peptide_prism.plasma_panel_gallery --help
```

Use each command's path options to select finalized cohort results. Outputs
default to `runs/peptide_prism/plasma_panels`. Most cohort panels default to
`lab_cohort_holdout_per_run`; the matched ``search-yield`` panel defaults to
`lab_cohort_holdout_per_run_mass_equiv`, which contains both extended and
canonical-control reports.

The search-yield conversion annotation is computed independently for every fixed
donor as the exact `Confirmed AlphaNovo peptides / Novel FASTA entries` ratio
from `Ind*/dia_search_report.txt`, then summarized by the median and min-max
range across all 18 donors. Its numerator accepts any AlphaNovo FASTA
assignment. The blue search-yield stack is stricter: every accession in the
reported protein group must be AlphaNovo-derived.

`plasma_literature_panels` renders four analyses selected from primary-literature
precedents rather than visual similarity alone:

- AlphaNovo score against independent paired-DIA confirmation adapts Noble et al.
  (2024), Fig. 2a, DOI `10.1038/s41467-024-49731-x`.
- Cumulative peptide discovery over 10,000 random donor orders adapts Schwenk et al.
  (2017), Fig. 1, DOI `10.1021/acs.jproteome.7b00467`.
- Origin-stratified Neat/SPEC overlap adapts Zhang et al. (2020), Fig. 3C,
  DOI `10.1021/acs.jproteome.9b00607`.
- The two BCR specificity nulls apply the decoy-model warning in Boutz et al.
  (2014), Fig. 3D-F, DOI `10.1021/ac4037679`.

Run the four deterministic panels together:

```bash
uv run --frozen python -m experiments.peptide_prism.plasma_literature_panels \
  --out-dir runs/peptide_prism/plasma_panels
```

The score curve includes only candidates appended to a donor search FASTA;
unappended sequences were never testable. Its interval resamples the 18 donors,
not peptide rows. The rarefaction bands describe donor-order uncertainty and
are not a hypothesis-test null. The preparation panel reports donor-macro
fractions. The BCR panel starts from the full length-9 candidate population,
before donor-specific retention, so its null comparison is not conditioned on
the reported 294 positives.

### Mass-equivalence status

The panel series is not yet uniformly mass-equivalent. `plasma_search_yield`
already reads the mass-equivalent DIA-search tree. The confirmation, origin,
sample-overlap and BCR panels still read the finalized I/L-collapsed tree.
The mass-equivalent tree currently contains search reports and
`mass_equiv_filter_summary.tsv`, but not the donor-level
`peptide_confirmations.tsv`, `personal_origins`, `prism_dark`, BCR matching or
BCR null outputs required by the other panels.

A valid transition therefore belongs in the upstream analysis pipeline, not in
these plotting loaders. Grouping the frozen summary tables after the fact could
deduplicate counts, but it could not recover mass-equivalent repertoire or FASTA
matches and could change origin priority without rerunning assignment. The
upstream rerun must produce, in order:

1. donor-level mass-equivalent DIA confirmations and accepted sample peptide sets;
2. personal-origin and dark-category assignments over that accepted population;
3. BCR owner matching, depth controls and both empirical null distributions using
   the same mass-equivalence relation; and
4. WGS variant-recovery tables under that relation.

Once those artifacts exist together in one finalized result tree, every plotting
entry point can be repointed through its existing `--data-root` or
`--results-dir` option without changing panel semantics.

After rendering every individual panel, combine the complete series:

```bash
uv run --frozen python -m experiments.peptide_prism.plasma_panel_gallery \
  --panel-dir runs/peptide_prism/plasma_panels
```

``plasma_panel_gallery`` writes ``plasma_panels.html`` beside the individual
files and fails if a required panel is missing or an unexpected HTML file could
make the gallery ambiguous. Each card pairs enlarged vector artwork with its
claim and axes/encoding explanation. The combined file contains all 30 SVGs
inline and no JavaScript or external resources, so it can be downloaded or
copied without the individual panel files.

The Sankey entry point also emits the origin percentage views and the
AlphaNovo DDA-to-DIA flow as separate panels:

```bash
uv run --frozen python -m experiments.peptide_prism.plasma_sankey origin-strata-pie
uv run --frozen python -m experiments.peptide_prism.plasma_sankey grouped-origins-pie
uv run --frozen python -m experiments.peptide_prism.plasma_sankey alphanovo-flow
uv run --frozen python -m experiments.peptide_prism.plasma_sankey alphanovo-origins-pie
```

The AlphaNovo flow counts cohort-unique, I/L-collapsed sequences from
`peptide_confirmations.tsv`, splits them by whether they survived the canonical
FASTA screen and whether either paired DIA run confirmed them at
`Q.Value <= 0.01`, then assigns confirmed sequences with
`personal_origins/peptide_origins.tsv`.

The Plotly Sankey shows coding-sequence, immunoglobulin, and Unknown peptides;
Unknown is the search-validated set with no match in the searched origin sources.
The 14 Dark and 15 CDS-variant assignments are omitted because their target/decoy
separation is materially weaker or absent. The panel states the shown/full
accepted-peptide denominator
and its hierarchical width encoding: group widths use ``log10(group count + 1)``,
while children divide each group in proportion to ``log10(child count + 1)``.
Node labels retain exact counts.

Plotly static export uses Kaleido and a local Chrome installation. Install its
browser once with `uv run --frozen plotly_get_chrome -y`.
