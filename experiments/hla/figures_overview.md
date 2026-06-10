# HLA figure outputs — overview

Every plot produced by the figure code on this branch, with exact output paths. All
paths are rooted at the single source of truth `FIGURE_DATA_DIR`
(`reference_binder_counts_data.py`):

```
FIGURE_DATA_DIR = /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla
```

Three scripts produce **8 distinct figures**, each written as both `.pdf` and `.png`.
There is no longer a combined `panel_fig2`; every panel is a standalone figure for
manual downstream assembly.

## 1. IFN-γ and Jaccard panels — `plot_reference_binder_counts.py`

```bash
uv run python experiments/hla/plot_reference_binder_counts.py
# subset: --panels ifngamma   or   --panels jaccard
```

Output directory: `<FIGURE_DATA_DIR>/reference_binder_counts_unfiltered_panels/`

| Figure | Exact path (`.pdf` / `.png`) |
|--------|------------------------------|
| IFN-γ, reference peptides, N-terminus | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/reference_binder_counts_unfiltered_panels/panel_ifngamma_no_alphanovo_n.{pdf,png}` |
| IFN-γ, reference peptides, C-terminus | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/reference_binder_counts_unfiltered_panels/panel_ifngamma_no_alphanovo_c.{pdf,png}` |
| IFN-γ, AlphaNovo peptides, N-terminus | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/reference_binder_counts_unfiltered_panels/panel_ifngamma_alphanovo_n.{pdf,png}` |
| IFN-γ, AlphaNovo peptides, C-terminus | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/reference_binder_counts_unfiltered_panels/panel_ifngamma_alphanovo_c.{pdf,png}` |
| Pairwise-Jaccard panel | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/reference_binder_counts_unfiltered_panels/panel_jaccard.{pdf,png}` |

Formats are configurable with `--formats` (default `pdf,png`). A full `--panels all`
run first deletes all existing `*.pdf`/`*.png`/`*.svg` in this directory.

## 2. Motif-logo grids — `plot_motif_logos.py`

```bash
uv run python experiments/hla/plot_motif_logos.py --gradient all
# or: sbatch experiments/hla/plot_motif_logos.sbatch
```

Output directory: `<FIGURE_DATA_DIR>/motif_logos/`

| Figure | Exact path (`.pdf` / `.png`) |
|--------|------------------------------|
| 10ms gradient: 2×3 mirror-logo grid (6 A375 alleles) | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/motif_logos/10ms/motif_logo_grid.{pdf,png}` |
| 3ms gradient: 2×3 mirror-logo grid (6 A375 alleles) | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/motif_logos/3ms/motif_logo_grid.{pdf,png}` |

Each grid shows, per allele, the NetMHCpan/DTU reference motif above the axis and the
AlphaNovo 9-mer binder motif below (information content in bits, I/L merged).
Companion non-plot artifacts in the same directory: `motif_comparison.tsv`,
`motif_logo_caption.txt`.

## 3. Binder-recovery curve grid — `run_binder_curve.py`

```bash
uv run python experiments/hla/run_binder_curve.py            # subset: all (default)
uv run python experiments/hla/run_binder_curve.py --sample-subset controls
uv run python experiments/hla/run_binder_curve.py --sample-subset treated
```

Output directory: `<FIGURE_DATA_DIR>/logo_binder_pipeline/data/binder_recovery/[<subset>/]`
(the `all` subset writes to the root; `controls`/`treated` write to a same-named subdir).

| Subset | Exact path (`.pdf` / `.png`) |
|--------|------------------------------|
| `all` | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/binder_recovery/binder_curve.{pdf,png}` |
| `controls` | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/binder_recovery/controls/binder_curve.{pdf,png}` |
| `treated` | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/binder_recovery/treated/binder_curve.{pdf,png}` |

One figure: rows = {number of binders, binder ratio} × columns = datasets {10ms, 3ms},
per-model curves overlaid under one shared legend. The data table `binder_curve.tsv` and
the markdown report `binder_curve.md` are written alongside it.

## Housekeeping

All scripts were rerun and the output directories cleaned on 2026-06-10, so they now
contain only the current outputs above. Earlier-version artifacts have been removed:
`panel_fig2`, `panel_binder_curves_*`, `panel_logo_HLA-*`, and `panel_model_legend`
(panels dir, cleared by `plot_reference_binder_counts.py --panels all`), and
`binder_count_curve.{pdf,png}` under both `binder_recovery/` and `binder_recovery/controls/`.

A full `plot_reference_binder_counts.py --panels all` run clears stale files in its own
directory automatically; the curve-grid merge means `binder_count_curve.*` is no longer
produced.
