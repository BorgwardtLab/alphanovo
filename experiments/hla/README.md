# HLA Immunopeptidome Figure Pipeline

Pipeline for generating the HLA-I benchmark inputs and the individual Figure 2 panels for
A375 de novo peptide predictions. Panels are rendered as standalone figures for manual
downstream assembly rather than composited into a single file: `plot_reference_binder_counts.py`
emits the IFN-gamma hydrophobic-shift grid and the peptide-sharing Jaccard panel
(`--panels ifngamma,jaccard`), `plot_motif_logos.py` renders the per-allele sequence-logo
grids, and `run_binder_curve.py` produces the binder-recovery curves.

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
    H --> N[panel_ifngamma_*.{pdf,png} + panel_jaccard.{pdf,png} -- standalone panels]
```

`run_binder_curve.py` supports AlphaNovo, InstaNovo, PiPrimeNovo, and staged
AlphaNovo benchmark variants. Binding prediction can either submit NetMHCpan jobs
or reuse existing all-sample `binding_predictions.tsv` files for subset outputs.

## Dependencies

Install the HLA optional dependency group when regenerating the IFN-gamma panel
inputs:

```bash
uv pip install -e ".[hla]"
```

The panels render with matplotlib and never use LaTeX/PGFPlots or logomaker;
sequence logos are drawn with the shared pure-matplotlib primitives in `logo.py`.
The supplementary motif-logo figure (`plot_motif_logos.py`) additionally uses
SciPy for the similarity statistics. The `hla` extra provides SciPy plus the
IFN-gamma/AnnData dependencies used by the IFN-gamma panels.

**NetMHCpan 4.2** is a licensed binary from DTU and must be installed separately
when generating new binding predictions. Use `--reuse-binding-predictions` when a
subset is already contained in existing all-sample predictions.

**DTU reference PSSMs** (`.mat` files) must be placed in `data/reference/`. These
are EL-based PSSMs from the DTU MHCMotifViewer. I/L normalization is applied
automatically when loading.

## Usage

### Generate controls-only binder recovery outputs without resubmitting NetMHCpan

```bash
uv run python experiments/hla/run_binder_curve.py \
    --sample-subset controls \
    --reuse-binding-predictions
```

This writes controls-only outputs under:

```text
/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/binder_recovery/controls/
```

Available subsets:

| Subset | Prediction files included |
|--------|---------------------------|
| `all` | all prediction files |
| `controls` | files containing `_wt_` |
| `treated` | files containing `_TYW2_` |

### Render the IFN-gamma and Jaccard panels

```bash
uv run python experiments/hla/plot_reference_binder_counts.py
```

The default output directory is:

```text
/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/reference_binder_counts_unfiltered_panels/
```

It is populated with the standalone `panel_ifngamma_*.{pdf,png}` and `panel_jaccard.{pdf,png}`
panels (output formats are configurable with `--formats`). Pass `--panels ifngamma` or
`--panels jaccard` to emit just one.

### Supplementary motif logos (AlphaNovo vs NetMHCpan reference)

`plot_motif_logos.py` renders one mirror-logo grid per gradient: for each A375
allele the NetMHCpan/DTU reference motif is drawn above the axis and the AlphaNovo
9-mer binder motif below it (information content, bits; I/L merged), annotated with
the information-content-weighted Spearman similarity and a bootstrap 95% CI.

```bash
uv run python experiments/hla/plot_motif_logos.py --gradient all
# or submit: sbatch experiments/hla/plot_motif_logos.sbatch
```

Outputs (default `<FIGURE_DATA_DIR>/motif_logos/`):

```text
motif_logos/{10ms,3ms}/motif_logo_grid.{pdf,png}
motif_logos/motif_comparison.tsv      # per gradient x allele similarity + bootstrap CI + null diagnostic
motif_logos/motif_logo_caption.txt    # suggested caption with the consistency-check caveats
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
├── README.md                                   # manifest of the figure output files
├── reference_binder_counts_unfiltered_panels/  # IFN-gamma + Jaccard panel PDFs/PNGs
├── motif_logos/{10ms,3ms}/                      # motif-logo grids + motif_comparison.tsv, caption
├── data/                                        # intermediate IFN-gamma/Jaccard TSVs (read by --cached-dir)
└── logo_binder_pipeline/data/
    ├── reference/                  # DTU .mat files
    ├── binder_recovery/            # all-sample binder-recovery outputs + binder_curve.{pdf,png}
    ├── binder_recovery/controls/   # controls-only binder-recovery outputs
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
| `plot_reference_binder_counts.py` | `--output-dir` | `<FIGURE_DATA_DIR>/reference_binder_counts_unfiltered_panels` | Output directory for the standalone `ifngamma`/`jaccard` panels |
| `plot_reference_binder_counts.py` | `--formats` | `pdf,png` | Comma-separated output formats (e.g. `pdf,svg,png`) |
| `plot_reference_binder_counts.py` | `--panels` | `all` | Subset to render: comma list of `ifngamma,jaccard` |
| `plot_motif_logos.py` | `--gradient` | `all` | Gradient to render: `10ms`, `3ms`, or `all` (two figures + one shared TSV) |
| `plot_motif_logos.py` | `--n-bootstrap` | 1000 | Bootstrap resamples for the similarity CI |
| `plot_motif_logos.py` | `--n-null` | 1000 | Background-null replicates for the floor diagnostic |
| `plot_motif_logos.py` | `--min-peptides` | 20 | Raise (not skip) if any allele has fewer 9-mer binders |
| `plot_motif_logos.py` | `--seed` | 42 | Base seed; one independent stream is spawned per `(gradient, allele)` cell |
| `plot_motif_logos.py` | `--jobs` | 1 | Worker processes over the 12 cells (sbatch passes `$SLURM_CPUS_PER_TASK`) |
| `plot_motif_logos.py` | `--output-dir` | `<FIGURE_DATA_DIR>/motif_logos` | Output directory for the grids, TSV, and caption |

## Future directions

- Extend binder recovery to HLA-I 8-11mers instead of 9-mers only.
- Compare de novo peptides against database-search results on the same A375 data.
- Add mono-allelic cell-line benchmarks for cleaner allele-specific validation.
- Add PTM-aware motif panels instead of stripping modification annotations.
