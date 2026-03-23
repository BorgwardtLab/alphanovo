# Logo Plot Pipeline

Modular pipeline for generating per-allele HLA-I binding motif sequence logos
from AlphaNovo de novo peptide predictions.

## Pipeline overview

```mermaid
flowchart TD
    A[predictions.csv] --> B

    subgraph B[00_csv_to_fasta.py]
        direction TB
        B1[Load and concat CSVs]
        B2[Score filter]
        B3[Drop NaN and deduplicate]
        B4[Write manifest.json]
        B1 --> B2 --> B3 --> B4
    end

    B --> C[peptides.fasta]
    C --> D

    subgraph D[01_filter_9mers.py]
        direction TB
        D1[Parse FASTA]
        D2[Strip special tokens and mods]
        D3[Filter by length]
        D4[Validate amino acids]
        D5[I/L normalization]
        D6[Deduplicate]
        D1 --> D2 --> D3 --> D4 --> D5 --> D6
    end

    D --> E[filtered_9mers.tsv]
    E --> F

    subgraph F[02_predict_binding.py]
        direction TB
        F1[Load peptides]
        F2[Predict IC50 per allele via MHCflurry]
        F3[Assign best allele per peptide]
        F4[Filter by affinity threshold]
        F1 --> F2 --> F3 --> F4
    end

    F --> G[binding_predictions.tsv]
    G --> H

    subgraph H[03_plot_logos.py]
        direction TB
        H1[Group peptides by allele]
        H2[Skip small groups]
        H3[Build information-content matrix]
        H4[Render logo with logomaker]
        H5[Save PDF and PNG]
        H1 --> H2 --> H3 --> H4 --> H5
    end

    H --> I[per-allele logo plots]
```

## Environment setup

This pipeline depends on **MHCflurry** (TensorFlow-based) and **logomaker**,
which pull in TensorFlow and pin `setuptools<78`. To avoid polluting the main
project's PyTorch environment, these dependencies live in an isolated venv.

```bash
cd experiments/logo

# Create isolated venv and install dependencies
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .

# One-time: download MHCflurry prediction models (~200 MB)
.venv/bin/mhcflurry-downloads fetch
```

All scripts must be run with the logo venv Python:

```bash
experiments/logo/.venv/bin/python experiments/logo/00_csv_to_fasta.py ...
```

Or set `PYTHON` for `run_all.sh`:

```bash
PYTHON=experiments/logo/.venv/bin/python bash experiments/logo/run_all.sh ...
```

## Usage

### Full pipeline from AlphaNovo CSVs

```bash
PYTHON=experiments/logo/.venv/bin/python

# From a directory of prediction CSVs (with score filter)
bash experiments/logo/run_all.sh /path/to/predictions/ output/ 0.9
```

### Step by step

```bash
PY=experiments/logo/.venv/bin/python

# Step 0: Convert CSVs to FASTA (optional score filter)
$PY experiments/logo/00_csv_to_fasta.py \
    --input-dir /path/to/predictions/ \
    --output output/peptides.fasta \
    --min-score 0.9

# Step 1: Filter to 9-mers (I/L normalization on by default)
$PY experiments/logo/01_filter_9mers.py \
    --input output/peptides.fasta \
    --output output/filtered_9mers.tsv

# Step 2: Predict HLA-I binding
$PY experiments/logo/02_predict_binding.py \
    --input output/filtered_9mers.tsv \
    --output output/binding_predictions.tsv

# Step 3: Generate logo plots
$PY experiments/logo/03_plot_logos.py \
    --input output/binding_predictions.tsv \
    --output-dir output/logos/
```

### Starting from a FASTA file

Skip step 0 and pass the FASTA directly:

```bash
bash experiments/logo/run_all.sh /path/to/peptides.fasta output/
```

## CLI options

| Script | Flag | Default | Description |
|--------|------|---------|-------------|
| `00_csv_to_fasta.py` | `--min-score` | None | Minimum AlphaNovo score threshold |
| `00_csv_to_fasta.py` | `--peptide-column` | `peptide_prediction_detokenized_unmodified` | CSV column with sequences |
| `01_filter_9mers.py` | `--length` | 9 | Peptide length to keep |
| `01_filter_9mers.py` | `--il-normalize / --no-il-normalize` | enabled | Replace L with I (mass-spec equivalent) |
| `02_predict_binding.py` | `--alleles` | Sidney 2008 supertypes | Comma-separated HLA alleles |
| `02_predict_binding.py` | `--affinity-threshold` | 500 nM | IC50 cutoff for binder classification |
| `03_plot_logos.py` | `--min-peptides` | 20 | Minimum binders per allele to plot |
| `03_plot_logos.py` | `--format` | `pdf,png` | Output image formats |

## Default HLA allele panel

Sidney 2008 HLA-I supertypes (one representative per supertype):

HLA-A\*01:01, HLA-A\*02:01, HLA-A\*03:01, HLA-A\*24:02,
HLA-B\*07:02, HLA-B\*08:01, HLA-B\*27:05, HLA-B\*44:02,
HLA-B\*58:01, HLA-B\*15:01

## Intermediate files

Each step writes its output as a file, so steps can be re-run independently:

| File | Format | Produced by |
|------|--------|-------------|
| `peptides.fasta` | FASTA | `00_csv_to_fasta.py` |
| `peptides.manifest.json` | JSON | `00_csv_to_fasta.py` |
| `filtered_9mers.tsv` | TSV (column: `peptide`) | `01_filter_9mers.py` |
| `binding_predictions.tsv` | TSV (columns: `peptide`, `best_allele`, `affinity`) | `02_predict_binding.py` |
| `{allele}_logo.pdf/png` | Image | `03_plot_logos.py` |
