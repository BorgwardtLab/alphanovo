# HLA Immunopeptidome Figure Pipeline

Pipeline for generating the HLA-I benchmark inputs and final composite figure for
A375 de novo peptide predictions. The final PGFPlots figure combines DTU
reference motifs, per-allele binder counts, binder recovery curves, peptide
sharing, and IFN-gamma hydrophobic-shift panels.

## Pipeline overview

```mermaid
flowchart TD
    A[de novo prediction files] --> B[run_binder_curve.py]
    B --> C[filtered_peptides.tsv]
    B --> D[binding_predictions.tsv]
    B --> E[binder_curve.tsv]
    F[DTU reference .mat files] --> G[reference_binder_counts_data.py]
    C --> H[plot_reference_binder_counts_pgfplots.py]
    D --> H
    E --> H
    G --> H
    I[IFN-gamma peptide reports] --> H
    H --> J[reference_binder_counts_unfiltered.pdf]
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

The final PGFPlots rendering path does not use SciPy or logomaker. The `hla`
extra adds the IFN-gamma/AnnData dependencies used by the bottom figure panels.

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
experiments/hla/data/binder_recovery/controls/
```

Available subsets:

| Subset | Prediction files included |
|--------|---------------------------|
| `all` | all prediction files |
| `controls` | files containing `_wt_` |
| `treated` | files containing `_TYW2_` |

### Regenerate the final composite figure from controls-only outputs

```bash
uv run python experiments/hla/plot_reference_binder_counts_pgfplots.py \
    --root experiments/hla/data/binder_recovery/controls \
    --curve-input experiments/hla/data/binder_recovery/controls/binder_curve.tsv
```

The default output is:

```text
experiments/hla/figure/reference_binder_counts_unfiltered.pdf
```

The generated tables rank each numeric column independently: the best value is
bold and the runner-up is underlined for both binder counts and binder ratios.

### Running external model inference

InstaNovo and PiPrimeNovo inference scripts are in
`external_model_evals/inference/`:

```bash
# InstaNovo (needs mzML input)
sbatch external_model_evals/inference/run_instanovo.sh \
    /path/to/mzml experiments/hla/data/instanovo/10ms /path/to/env

# PiPrimeNovo (needs MGF input, convert from HDF first)
uv run python -m alphanovo.utils.converters.speclib_to_mgf /path/to/hdf /path/to/mgf
sbatch external_model_evals/inference/run_piprimenovo.sh \
    /path/to/mgf experiments/hla/data/piprimenovo/10ms /path/to/env
```

## Data layout

All intermediate pipeline data lives under `data/` (gitignored):

```text
data/
├── reference/                      # DTU .mat files
├── binder_recovery/                # all-sample binder recovery outputs
├── binder_recovery/controls/       # controls-only binder recovery outputs
├── bench/                          # staged AlphaNovo benchmark prediction symlinks
├── instanovo/{10ms,3ms}/           # InstaNovo predictions and outputs
└── piprimenovo/{10ms,3ms}/         # PiPrimeNovo predictions and outputs
```

Generated HLA figure artifacts are kept outside the worktree at:

```text
/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/
```

For local VS Code browsing, this worktree keeps ignored symlinks:

```text
experiments/hla/figure -> /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/
experiments/hla/data -> /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/
```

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
| `plot_reference_binder_counts_pgfplots.py` | `--root` | `data/binder_recovery` | Binder recovery output root |
| `plot_reference_binder_counts_pgfplots.py` | `--curve-input` | `<root>/binder_curve.tsv` | Combined binder-curve TSV |

## Future directions

- Extend binder recovery to HLA-I 8-11mers instead of 9-mers only.
- Compare de novo peptides against database-search results on the same A375 data.
- Add mono-allelic cell-line benchmarks for cleaner allele-specific validation.
- Add PTM-aware motif panels instead of stripping modification annotations.
