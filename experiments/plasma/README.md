# Plasma cohort analyses

One cohort, 18 donors, two acquisitions. DDA spectra give AlphaNovo predictions that are
matched against each donor's antibody repertoire; DIA searches give FDR-controlled
identifications whose molecular origin is then assigned. Both halves live here because they
answer one question — how much of a plasma proteome is personal — from two directions.

| Directory | Contents |
|---|---|
| `bcr/` | The DDA/repertoire pipeline: numbered stages `01_aggregate_alphanovo.py` through `20_null_analytic.py`, the shared matching core (`pipeline_core.py`, `bcr.py`), IgBLAST and pool builders, the Snakefile, and the SLURM runners. Needs `blastp` and IgBLAST, so it carries its own pixi environment. |
| `panels/` | Figure modules. One unlettered panel per file in PDF, PNG, SVG and self-contained HTML, plus `plasma_panel_gallery.py` which embeds the whole series as one file. |
| `personal_proteome_panel/` | Per-donor variant proteomes: VEP plus `vcf2maf` turn a Mutect2 VCF into a MAF, then `vcf_to_fasta.py` and `merge_cohort_fasta.py` turn that MAF into per-donor and cohort FASTAs. |
| `tests/` | Tests for the analysis entry points below; panel tests live in `tests/unit/test_plasma_*.py`. |

Top-level entry points: `personal_origins.py` assigns each accepted DIA peptide an origin,
`airr_to_fasta.py` builds the per-donor repertoire FASTAs it searches, `ig_cohort.py` and
`ig_permutation_null.py` supply the repertoire primitives and the permutation null.

## Personal proteome generation

Stage 2 of `personal_proteome_panel/` runs on a login node because the faithful generator
fetches RefSeq transcripts from NCBI Entrez, which compute nodes cannot reach. Submit the
SLURM stages from the repository root so `SLURM_SUBMIT_DIR` resolves the script directory.

## Origin assignment

```bash
sbatch experiments/plasma/run_personal_origins.sbatch                 # mass-equivalent
MATCHING=exact sbatch experiments/plasma/run_personal_origins.sbatch  # exact control
```

Matching is exact by default and the relation is recorded in
`personal_origins_summary.json`, so a rerun states which question it answered. Under mass
equivalence each accepted peptide also searches for every string one mass-equivalent
substitution away, which turns roughly 49,000 peptides into 1.5 million search strings
scanned against the reference proteome, the 18 repertoire FASTAs and the variant proteomes.

## Panel series

The plotting commands read finalized tables and neither run searches nor alter them.

```bash
uv run --frozen python -m experiments.plasma.panels.ig_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_bcr_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_bcr_validation_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_sample_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_private_ig_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_literature_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_sankey --help
uv run --frozen python -m experiments.plasma.panels.plasma_sankey_plotly --help
uv run --frozen python -m experiments.plasma.panels.plasma_panel_gallery --help
```

Outputs default to `runs/plasma/panels`. Most cohort panels default to
`lab_cohort_holdout_per_run`; the matched `search-yield` panel defaults to
`lab_cohort_holdout_per_run_mass_equiv`, which contains both extended and
canonical-control reports.

The search-yield conversion annotation is computed independently for every fixed donor as
the exact `Confirmed AlphaNovo peptides / Novel FASTA entries` ratio from
`Ind*/dia_search_report.txt`, then summarized by the median and min-max range across all 18
donors. Its numerator accepts any AlphaNovo FASTA assignment. The blue search-yield stack is
stricter: every accession in the reported protein group must be AlphaNovo-derived.

`plasma_literature_panels` renders four analyses selected from primary-literature
precedents rather than visual similarity alone:

- AlphaNovo score against independent paired-DIA confirmation adapts Noble et al. (2024),
  Fig. 2a, DOI `10.1038/s41467-024-49731-x`.
- Cumulative peptide discovery over 10,000 random donor orders adapts Schwenk et al. (2017),
  Fig. 1, DOI `10.1021/acs.jproteome.7b00467`.
- Origin-stratified Neat/SPEC overlap adapts Zhang et al. (2020), Fig. 3C,
  DOI `10.1021/acs.jproteome.9b00607`.
- The two BCR specificity nulls apply the decoy-model warning in Boutz et al. (2014),
  Fig. 3D-F, DOI `10.1021/ac4037679`.

```bash
uv run --frozen python -m experiments.plasma.panels.plasma_literature_panels \
  --out-dir runs/plasma/panels
```

The score curve includes only candidates appended to a donor search FASTA; unappended
sequences were never testable. Its interval resamples the 18 donors, not peptide rows. The
rarefaction bands describe donor-order uncertainty and are not a hypothesis-test null. The
preparation panel reports donor-macro fractions. The BCR panel starts from the full length-9
candidate population, before donor-specific retention, so its null comparison is not
conditioned on the reported 294 positives.

### Mass-equivalence status

`personal_origins.py` and `alphanovo.cli.peptide_confirmations` now run under either
relation, so the confirmation, origin and sample-overlap panels can be rendered
mass-equivalent from a tree that carries both artifacts. The BCR chain is still exact: its
candidates come from the DDA lineage in `bcr/02_categorise_peptides.py`, and moving it
requires rerunning owner matching, the retention screen and both nulls under the same
relation, or the 294-versus-90.82 comparison stops being one test. The PRISM dark track
stays exact because it is gated on an external Peptide-PRISM run.

## DIA-confirmed population

The repertoire analysis can start from de novo predictions alone or from the subset a
paired DIA run independently identified at 1% FDR in the same donor. The gate is keyed on
the (donor, peptide) pair, because a sequence confirmed in one donor says nothing about
another. `load_candidates` in `bcr/plasma_bcr_data.py` is the one place that decides this,
so owner matching, depth rarefaction and both nulls cannot drift apart.

```bash
cd experiments/plasma/bcr
DIA=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/lab_cohort_holdout_per_run_mass_equiv
uv run --frozen python 05_match_peptides_to_bcr.py --min-len 9 --dia-confirmed-root "$DIA"
sbatch --cpus-per-task=32 --mem=200G --time=08:00:00 --export=ALL,STAGE=13 run_dia_confirmed.sbatch
```

Stage 05 appends its summary to `RESULTS_DIR/REPORT.md` whatever `--out-dir` says, so a
gated rerun needs its own `PLASMA_BCR_RESULTS_DIR` with the upstream tables symlinked in.
Writing into the canonical tree truncates the report of the run that produced the frozen
numbers.

On the full-depth cohort the gate costs depth and buys evidence:

| | All DDA candidates | 1% DIA-confirmed |
|---|---:|---:|
| Candidate (donor, peptide) pairs | 153,002 | 44,128 |
| Own-repertoire hits | 27,285 | 16,062 |
| Donor-specific peptides | 333 | 217 |
| Retained after contaminant and human screens | 294 | 217 |
| CDR consensus | 221 (75.2%) | 163 (75.1%) |
| Placed on the IMGT V-domain frame | 285 | 212 |
| Peptide-scramble null mean (FDR) | 0.66 (0.22%) | 0.28 (0.13%) |
| Repertoire-scramble null mean (FDR) | 90.82 (30.89%) | 52.02 (23.97%) |

Both permutation p values stay at 1/201 in either population. The CDR share barely moves, so
the gate removes peptides roughly uniformly across regions rather than enriching one class,
and deeper repertoire sampling still lowers the donor-specific count (280 at 1M records to
217 at full depth), which is the direction that argues against a depth artifact. The
composition-preserving null is what the gate really buys: requiring independent DIA evidence
takes the estimated false-discovery fraction from 30.9% to 24.0%.

## Gallery

```bash
uv run --frozen python -m experiments.plasma.panels.plasma_panel_gallery \
  --panel-dir runs/plasma/panels
```

`plasma_panel_gallery` writes `plasma_panels.html` beside the individual files and fails if
a required panel is missing or an unexpected HTML file could make the gallery ambiguous.
Each card pairs enlarged vector artwork with its claim and axes/encoding explanation. The
combined file contains all 30 SVGs inline and no JavaScript or external resources, so it can
be downloaded or copied without the individual panel files.

## Origin flows

```bash
uv run --frozen python -m experiments.plasma.panels.plasma_sankey origin-strata-pie
uv run --frozen python -m experiments.plasma.panels.plasma_sankey grouped-origins-pie
uv run --frozen python -m experiments.plasma.panels.plasma_sankey alphanovo-flow
uv run --frozen python -m experiments.plasma.panels.plasma_sankey alphanovo-origins-pie
```

The AlphaNovo flow counts cohort-unique, I/L-collapsed sequences from
`peptide_confirmations.tsv`, splits them by whether they survived the canonical FASTA screen
and whether either paired DIA run confirmed them at `Q.Value <= 0.01`, then assigns confirmed
sequences with `personal_origins/peptide_origins.tsv`.

The Plotly Sankey shows coding-sequence, immunoglobulin, and Unknown peptides; Unknown is the
search-validated set with no match in the searched origin sources. The 14 Dark and 15
CDS-variant assignments are omitted because their target/decoy separation is materially
weaker or absent. The panel states the shown/full accepted-peptide denominator and its
hierarchical width encoding: group widths use `log10(group count + 1)`, while children divide
each group in proportion to `log10(child count + 1)`. Node labels retain exact counts.

Plotly static export uses Kaleido and a local Chrome installation. Install its browser once
with `uv run --frozen plotly_get_chrome -y`.
