# HLA Immunopeptidome Figure Pipeline

Pipeline for generating the HLA-I benchmark inputs and the individual Figure 2 panels for
A375 de novo peptide predictions. Panels are rendered as standalone figures for manual
downstream assembly rather than composited into a single file, and every figure lands under
one `figures/` directory (`panels/`, `motif_logos/`, `binder_curves/`):
`plot_reference_binder_counts.py` builds the IFN-gamma hydrophobic-shift table and renders the
peptide-sharing Jaccard panel, `plot_ifngamma_grid.py` renders the IFN-gamma data as one
shared-axis 2x2 seaborn grid, `plot_logo_binder_counts.py` renders the per-allele reference
logos with binder-count tables, `plot_motif_logos.py` renders the per-allele sequence-logo
grids, and `run_binder_curve.py` produces the binder-recovery curve grid.

## Pipeline overview

```mermaid
flowchart TD
    A[de novo prediction files] --> B[run_binder_curve.py]
    B --> C[filtered_peptides.tsv]
    B --> D[binding_predictions.tsv]
    B --> E[binder_curve.tsv]
    B --> K[binder-recovery curve plot]
    F[DTU reference .mat files] --> L[plot_motif_logos.py]
    D --> L
    L --> M[motif_logo_grid.pdf / .png -- per-allele logos]
    I[IFN-gamma peptide reports] --> H[plot_reference_binder_counts.py]
    H --> N[panel_jaccard.{pdf,png}]
    H --> P[ifngamma_hydrophobic.tsv]
    P --> Q[plot_ifngamma_grid.py]
    Q --> R[ifngamma_grid.{pdf,png}]
```

`run_binder_curve.py` supports AlphaNovo, InstaNovo, PiPrimeNovo, and staged
AlphaNovo benchmark variants. Binding prediction can either submit NetMHCpan jobs
or reuse existing all-sample `binding_predictions.tsv` files for subset outputs.

## Figure narrative

The panels make two separate arguments on two separate datasets — keep them
distinct when reading the figure:

- **A375 binder recovery** — one melanoma line (CVCL_0132, genotype below).
  *Do de novo predictions recover genuine HLA-I ligands, and is AlphaNovo
  competitive with other de novo models?*
- **IFN-γ immunopeptidome** — 29 paired baseline/IFN-γ cell lines (in-house
  Mann-lab "DARK"/Elledge data; provenance and citations in
  `IFNg_panel_citations.md`). *Does IFN-γ reshape the presented repertoire the
  way the biology predicts, and is that visible in de novo as well as reference
  peptides?*

### A375 binder recovery

- **Binder-recovery curve** (`run_binder_curve.py`). x-axis: confidence
  percentile cutoff on each model's native score; y-axis: cumulative fraction of
  retained peptides that NetMHCpan calls A375 binders (EL %rank ≤ 2). A curve
  that stays high toward the high-confidence end means the model's score is
  informative about true presentation; AlphaNovo is plotted against InstaNovo and
  π-PrimeNovo on the same files. "Binder" is defined by NetMHCpan over its
  supported lengths (8–14, I/L-merged), so this is recovery *relative to
  NetMHCpan*, not ground truth.
- **Reference logos + binder counts** (`plot_logo_binder_counts.py`). Per A375
  allele, the DTU/NetMHCpan reference motif (bits) with each model's binder count
  and binder ratio beneath it. This reports per-allele coverage and yield (how
  many of each model's calls land on each allele), not motif quality.
- **Motif logos** (`plot_motif_logos.py`, supplementary). AlphaNovo's observed
  binder motif mirrored against the reference PSSM per allele. This is an
  **internal consistency check, not independent motif recovery** — the observed
  motif is built only from peptides NetMHCpan already accepted as binders, so
  agreement is largely guaranteed by construction. Full caveats (null floor,
  anti-conservative bootstrap) are in the "Framing (important)" note under
  [Supplementary motif logos](#supplementary-motif-logos-alphanovo-vs-netmhcpan-reference).

### IFN-γ immunopeptidome

IFN-γ up-regulates MHC-I and switches the constitutive proteasome for the
immunoproteasome, changing C-terminal cleavage chemistry and the set of peptides
presented (Zhou 2009). The two IFN-γ panels probe both halves of that.

- **Hydrophobic-shift grid** (`plot_ifngamma_grid.py`; the table is built by
  `plot_reference_binder_counts.py --panels ifngamma`). Per paired cell line:
  y-axis = treated − baseline shift (percentage points) in the frequency of
  hydrophobic residues (`LFYWMIVA`) at the peptide terminus; x-axis = log2
  fold-change of summed HLA-A/B/C proteome signal (how strongly that line
  up-regulates MHC-I). The 2×2 grid is rows = peptide source (reference vs
  AlphaNovo peptides) × columns = N- vs C-terminus, with the dashed linear fit on
  the C-terminus. The intended reading: lines that up-regulate MHC-I more show a
  larger terminal hydrophobicity shift, and the trend holds for de novo
  (AlphaNovo) peptides, not just reference ones.
- **Peptide-sharing Jaccard** (`plot_reference_binder_counts.py`). Pairwise
  Jaccard of reproducibly-detected peptide sets in three strata: technical
  replicates (untreated), technical replicates (IFN-γ), and case-control
  (baseline vs treated). Treatment-driven reshaping shows up as case-control
  overlap sitting below technical overlap; significance on the brackets is a
  per-cell-line paired sign-flip permutation test.

## Dependencies

Install the HLA optional dependency group when regenerating the IFN-gamma panel
inputs:

```bash
uv pip install -e ".[hla]"
```

The panels render with matplotlib and never use LaTeX/PGFPlots or logomaker;
sequence logos are drawn with the shared pure-matplotlib primitives in `logo.py`.
The supplementary motif-logo figure (`plot_motif_logos.py`) additionally uses SciPy for the
similarity statistics, and `plot_ifngamma_grid.py` uses seaborn. The `hla` extra provides
SciPy and seaborn plus the IFN-gamma/AnnData dependencies used by the IFN-gamma panels.

**NetMHCpan 4.2** is a licensed binary from DTU and must be installed separately
when generating new binding predictions. Use `--reuse-binding-predictions` when a
subset is already contained in existing all-sample predictions.

**DTU reference PSSMs** (`.mat` files) must be placed in `data/reference/`. These
are EL-based PSSMs from the DTU MHCMotifViewer. I/L normalization is applied
automatically when loading.

## Usage

Shorthands for regenerating figures live in `experiments/immunopeptidomics/hla_1/Makefile` — run
`make -C experiments/immunopeptidomics/hla_1 help` to list targets (e.g. `make -C experiments/immunopeptidomics/hla_1 ifngamma-grid`,
`make -C experiments/immunopeptidomics/hla_1 figures`).

### Generate controls-only binder recovery outputs without resubmitting NetMHCpan

```bash
uv run python experiments/immunopeptidomics/hla_1/run_binder_curve.py \
    --sample-subset controls \
    --reuse-binding-predictions
```

This writes controls-only curve data under
`.../logo_binder_pipeline/data/binder_recovery/controls/` and the curve-grid figure to
`<FIGURE_DATA_DIR>/figures/hla_1/a375/binder_curve_controls.{pdf,png}`.

Available subsets:

| Subset | Prediction files included |
|--------|---------------------------|
| `all` | all prediction files |
| `controls` | files containing `_wt_` |
| `treated` | files containing `_TYW2_` |

### Build the IFN-gamma table and render the Jaccard panel

```bash
uv run python experiments/immunopeptidomics/hla_1/plot_reference_binder_counts.py
```

This renders `panel_jaccard.{pdf,png}` into `<FIGURE_DATA_DIR>/figures/hla_1/a375/` and (re)builds
the IFN-gamma hydrophobic-shift table `data/ifngamma_hydrophobic.tsv` that
`plot_ifngamma_grid.py` turns into the IFN-gamma figure (no individual IFN-gamma panels are
produced). `--panels jaccard` renders only the Jaccard panel; `--panels ifngamma` only
rebuilds the table. Output formats are configurable with `--formats`.

### Combined IFN-gamma grid

`plot_ifngamma_grid.py` combines the four IFN-gamma panels into a single 2x2 seaborn grid
(rows = peptide source, columns = terminus) with shared axes and minimal inter-panel spacing:

```bash
uv run python experiments/immunopeptidomics/hla_1/plot_ifngamma_grid.py
```

It writes `<FIGURE_DATA_DIR>/figures/hla_1/a375/ifngamma_grid.{pdf,png}`.

### Reference logos with binder-count tables

`plot_logo_binder_counts.py` renders a single 2x3 figure over the A375 alleles: each cell is
the NetMHCpan/DTU reference motif logo (bits) with a per-model binder-count table (count and
ratio) beneath it, models keyed by colour to a shared legend.

```bash
uv run python experiments/immunopeptidomics/hla_1/plot_logo_binder_counts.py
```

It reads the cached per-allele counts (`<FIGURE_DATA_DIR>/reference_binder_counts_unfiltered.tsv`)
and writes `<FIGURE_DATA_DIR>/figures/hla_1/a375/logo_binder_counts.{pdf,png}`.

### Supplementary motif logos (AlphaNovo vs NetMHCpan reference)

`plot_motif_logos.py` renders one mirror-logo grid per gradient: for each A375
allele the NetMHCpan/DTU reference motif is drawn above the axis and the AlphaNovo
9-mer binder motif below it (information content, bits; I/L merged), annotated with
the information-content-weighted Spearman similarity and a bootstrap 95% CI.

```bash
uv run python -m experiments.immunopeptidomics.hla_1.plot_motif_logos --gradient all
# or submit: sbatch experiments/immunopeptidomics/hla_1/plot_motif_logos.sbatch
```

Outputs (default `<FIGURE_DATA_DIR>/figures/hla_1/a375/motif_logos/`):

```text
figures/hla_1/a375/motif_logos/{10ms,3ms}/motif_logo_grid.{pdf,png}
figures/hla_1/a375/motif_logos/motif_comparison.tsv   # per gradient x allele similarity + bootstrap CI + null diagnostic
figures/hla_1/a375/motif_logos/motif_logo_caption.txt # suggested caption with the consistency-check caveats
```

**Framing (important).** The observed motif is built only from AlphaNovo peptides
that NetMHCpan accepted as binders (EL %rank <= 2) and assigned to that allele, and
the reference is a NetMHC/NNAlign-family PSSM, so motif agreement is largely
guaranteed by construction. This figure is an **internal consistency check**
(accepted de novo binders carry the canonical allele motif), **not** independent
motif recovery. The background-null permutation is reported only as a labelled
floor diagnostic (no headline p-value or z-score, since at thousands of binders the
null collapses); the bootstrap CI treats peptides as independent and is
anti-conservative. These caveats are written into `motif_logo_caption.txt`.

### Running external model inference

InstaNovo and PiPrimeNovo inference scripts are in
`external_model_evals/inference/`:

```bash
# InstaNovo (needs mzML input)
sbatch external_model_evals/inference/run_instanovo.sh \
    /path/to/mzml /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/instanovo/10ms /path/to/env

# PiPrimeNovo (needs MGF input, convert from HDF first)
uv run python -m alphanovo.utils.converters.speclib_to_mgf /path/to/hdf /path/to/mgf
sbatch external_model_evals/inference/run_piprimenovo.sh \
    /path/to/mgf /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/piprimenovo/10ms /path/to/env
```

## Data layout

All intermediate pipeline data and generated figure artifacts live outside the
worktree under `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/`:

```text
/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/
├── README.md                       # manifest of the figure output files
├── figures/                        # all figure outputs (one place)
│   ├── panels/                     # panel_ifngamma_*, panel_jaccard, ifngamma_grid
│   ├── motif_logos/{10ms,3ms}/     # motif-logo grids + motif_comparison.tsv, caption
│   └── binder_curves/              # binder_curve_<subset>.{pdf,png}
├── data/                           # intermediate IFN-gamma/Jaccard TSVs (read by --cached-dir)
└── logo_binder_pipeline/data/
    ├── reference/                  # DTU .mat files
    ├── binder_recovery/            # all-sample binder-recovery data (curve TSV, summary, report)
    ├── binder_recovery/controls/   # controls-only binder-recovery data
    ├── bench/                      # staged AlphaNovo benchmark prediction symlinks
    ├── instanovo/{10ms,3ms}/       # InstaNovo predictions and outputs
    └── piprimenovo/{10ms,3ms}/     # PiPrimeNovo predictions and outputs
```

The `FIGURE_DATA_DIR` constant in `reference_binder_counts_data.py` is the
single source of truth for this prefix.

Large upstream source data remains under
`/fs/pool/pool-mann-projects/Maria_Wahle/Projects/` and is not copied into the
figure-data directory.

## HLA allele panel

A375 melanoma HLA class I genotype (Cellosaurus CVCL_0132):

| Locus | Alleles |
|-------|---------|
| HLA-A | A\*01:01, A\*02:01 |
| HLA-B | B\*44:03, B\*57:01 |
| HLA-C | C\*06:02, C\*16:02 |

## CLI options

| Script | Flag | Default | Description |
|--------|------|---------|-------------|
| `predict_binding.py` | `--input` | required | Input peptide TSV with a `peptide` column |
| `predict_binding.py` | `--output` | required | Output binding-prediction TSV |
| `predict_binding.py` | `--alleles` | Sidney 2008 supertypes | Comma-separated HLA alleles; `run_binder_curve.py` passes the A375 genotype |
| `predict_binding.py` | `--rank-threshold` | 2.0 | EL %rank cutoff |
| `predict_binding.py` | `--netmhcpan-home` | project path | NetMHCpan 4.2 path |
| `run_binder_curve.py` | `--sample-subset` | `all` | Prediction files to include: `all`, `controls` (`*_wt_*`), or `treated` (`*_TYW2_*`) |
| `run_binder_curve.py` | `--reuse-binding-predictions` | disabled | Filter existing all-sample binding predictions locally instead of submitting NetMHCpan jobs |
| `run_binder_curve.py` | `--figure-dir` | `<FIGURE_DATA_DIR>/figures/hla_1/a375` | Directory for the curve-grid figure (curve data stays under the binder-recovery root) |
| `plot_reference_binder_counts.py` | `--output-dir` | `<FIGURE_DATA_DIR>/figures/hla_1/a375` | Output directory for the standalone `ifngamma`/`jaccard` panels |
| `plot_reference_binder_counts.py` | `--formats` | `pdf,png` | Comma-separated output formats (e.g. `pdf,svg,png`) |
| `plot_reference_binder_counts.py` | `--panels` | `all` | comma list of `ifngamma,jaccard` (`ifngamma` rebuilds the hydrophobic-shift table; `jaccard` renders the panel) |
| `plot_ifngamma_grid.py` | `--output-dir` | `<FIGURE_DATA_DIR>/figures/hla_1/a375` | Output directory for the combined `ifngamma_grid` |
| `plot_ifngamma_grid.py` | `--data` | `<FIGURE_DATA_DIR>/data/ifngamma_hydrophobic.tsv` | Long-form IFN-gamma hydrophobic-shift TSV |
| `plot_ifngamma_grid.py` | `--formats` | `pdf,png` | Comma-separated output formats |
| `plot_logo_binder_counts.py` | `--counts-input` | `<FIGURE_DATA_DIR>/reference_binder_counts_unfiltered.tsv` | Per-allele × model binder-count TSV |
| `plot_logo_binder_counts.py` | `--reference-dir` | `<DATA_DIR>/reference` | DTU reference `.mat` PSSMs |
| `plot_logo_binder_counts.py` | `--output-dir` | `<FIGURE_DATA_DIR>/figures/hla_1/a375` | Output directory for `logo_binder_counts` |
| `plot_motif_logos.py` | `--gradient` | `all` | Gradient to render: `10ms`, `3ms`, or `all` (two figures + one shared TSV) |
| `plot_motif_logos.py` | `--n-bootstrap` | 1000 | Bootstrap resamples for the similarity CI |
| `plot_motif_logos.py` | `--n-null` | 1000 | Background-null replicates for the floor diagnostic |
| `plot_motif_logos.py` | `--min-peptides` | 20 | Raise (not skip) if any allele has fewer 9-mer binders |
| `plot_motif_logos.py` | `--seed` | 42 | Base seed; one independent stream is spawned per `(gradient, allele)` cell |
| `plot_motif_logos.py` | `--jobs` | 1 | Worker processes over the 12 cells (sbatch passes `$SLURM_CPUS_PER_TASK`) |
| `plot_motif_logos.py` | `--output-dir` | `<FIGURE_DATA_DIR>/figures/hla_1/a375/motif_logos` | Output directory for the grids, TSV, and caption |

## Future directions

- Extend binder recovery to HLA-I 8-11mers instead of 9-mers only.
- Compare de novo peptides against database-search results on the same A375 data.
- Add mono-allelic cell-line benchmarks for cleaner allele-specific validation.
- Add PTM-aware motif panels instead of stripping modification annotations.
