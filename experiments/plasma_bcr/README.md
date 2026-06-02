# Plasma BCR-V Peptide Pipeline

Pipeline for matching AlphaNovo de novo plasma peptides to each individual's own
BCR-seq repertoire and validating the individual-specific, non-canonical hits as
immunoglobulin variable-region peptides. The cohort is 18 individuals with paired
plasma DDA proteomics and BCR/TCR amplicon (AIRR-seq) data.

## Pipeline overview

```mermaid
flowchart TD
    A[alphanovo/*_predictions.csv] --> B[01_aggregate_alphanovo.py]
    B --> C[peptides_all.parquet]
    C --> D[02_categorise_peptides.py]
    R[refs/UP000005640_9606*.fasta] --> D
    D --> E[peptide_categories.parquet]
    C --> F[03_per_individual_report.py]
    E --> F
    F --> G[peptides_classified.parquet + non_canonical_candidates.tsv + REPORT.md]
    Q[P1045_BCR_TCR/conc.fastq] --> H[04_igblast.py]
    H --> I[igblast/sample_S*/airr.tsv]
    G --> J[05_match_peptides_to_bcr.py]
    I --> J
    J --> K[peptides_for_blast.tsv]
    K --> L[06_remote_blast.py]
    L --> M[blast_summary.tsv]
    M --> N[07_final_report.py]
    N --> O[validated_candidates.tsv]
    O --> P[08_cdr_overlap.py]
    O --> S[09/10/11 visualisation]
```

## Layout

| Module | Role |
|--------|------|
| `plasma_bcr_data.py` | Single source of truth for all paths plus thin data loaders. |
| `bcr.py` | I=L collapse, AIRR pool building/scanning, FR/CDR region helpers. |
| `01`–`08` | Aggregation, categorisation, reporting, IgBLAST, BCR matching, BLAST validation, final report, CDR overlap. |
| `09`–`11` | Track plots, cross-individual overlap, origin-tree figures. |
| `docs/REVIEW.md` | Independent correctness review of the original analysis and its caveats. |

All scripts are Typer CLIs; run them from the repo root.

## Data layout

Paths are resolved in `plasma_bcr_data.py` and split into a read-only source (read
in place, never copied) and a writable output root (both overridable with
environment variables):

```text
PLASMA_BCR_SOURCE  (read-only)  default /fs/pool/pool-mann-projects/Johannes/Plasma_BCR
├── alphanovo/*_predictions.csv          # AlphaNovo DDA predictions
├── analysis/refs/                       # UniProt + IMGT references, germline DBs
├── analysis/tools/                      # IgBLAST install (Windows build; see below)
└── P1045_BCR_TCR/
    ├── conc.fastq/                       # raw 2x300 BCR/TCR amplicon FASTQs
    └── igblast/sample_S*/airr.tsv        # IgBLAST AIRR output

PLASMA_BCR_OUTPUT  (writable)  default /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
├── results/                             # all pipeline outputs (tables, REPORT.md)
│   └── figures/
└── igblast_germline/                    # germline DBs built by `04 build-db`
```

Nothing is written into the source; all outputs go under `PLASMA_BCR_OUTPUT`.

## Usage

```bash
uv run python experiments/plasma_bcr/01_aggregate_alphanovo.py
uv run python experiments/plasma_bcr/02_categorise_peptides.py
uv run python experiments/plasma_bcr/03_per_individual_report.py
uv run python experiments/plasma_bcr/05_match_peptides_to_bcr.py
uv run python experiments/plasma_bcr/06_remote_blast.py        # hits NCBI; run on a login node
uv run python experiments/plasma_bcr/07_final_report.py
uv run python experiments/plasma_bcr/08_cdr_overlap.py
uv run python experiments/plasma_bcr/09_visualize_peptide_tracks.py
uv run python experiments/plasma_bcr/10_visualize_overlaps.py
uv run python experiments/plasma_bcr/11_origin_tree.py
```

Each script accepts `--help`. Re-running IgBLAST (step 04) requires a Linux IgBLAST
1.22 and pRESTO on `PATH` and a writable `--out-root` (the default AIRR directory is
read-only); the committed `tools/` IgBLAST is a Windows build.

```bash
uv run python experiments/plasma_bcr/04_igblast.py build-db
uv run python experiments/plasma_bcr/04_igblast.py run-all --samples 1-18 --n-reads 50000 --out-root <writable>
```

## CLI options

| Script | Flag | Default | Description |
|--------|------|---------|-------------|
| all data scripts | `--results-dir` | `<DATA>/results` | Results directory (input and output) |
| `03`/`05`/`10`/`11` | `--score-cutoff` | 0.9 | AlphaNovo high-confidence score cutoff |
| `03`/`05`/`10`/`11` | `--min-len` | 7 | Minimum candidate peptide length |
| `06_remote_blast.py` | `--batch-size` | 50 | Peptides per NCBI QBlast job |
| `06_remote_blast.py` | `--min-len` | 9 | Minimum peptide length to BLAST |
| `04_igblast.py run-all` | `--samples` | `1-18` | Inclusive sample range |
| `04_igblast.py run-all` | `--n-reads` | 50000 | Reads to subsample per sample (0 = all) |

## Caveats

This pipeline reproduces the collaborator's original analysis with idiomatic
structure; the analytical logic is unchanged. Known correctness and interpretation
issues — stale funnel numbers in step 07, I/L counting, subsample-limited
specificity, and the largely circular BLAST validation — are documented in
[`docs/REVIEW.md`](docs/REVIEW.md) and were **not** silently altered here.
