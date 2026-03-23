# Logo Plot Pipeline

Modular pipeline for generating per-allele HLA-I binding motif sequence logos
from AlphaNovo de novo peptide predictions.

## Pipeline overview

```mermaid
flowchart TD
    A["*_predictions.csv\n(AlphaNovo output)"] --> B["00_csv_to_fasta.py"]
    B -->|"--min-score filtering\nmanifest.json written"| C["peptides.fasta"]
    C --> D["01_filter_9mers.py"]
    D -->|"strip special tokens & mods\nlength filter, I/L normalization\nAA validation, deduplication"| E["filtered_9mers.tsv"]
    E --> F["02_predict_binding.py"]
    F -->|"MHCflurry IC50 prediction\nbest-allele assignment\naffinity threshold filter"| G["binding_predictions.tsv"]
    G --> H["03_plot_logos.py"]
    H -->|"group by allele\ninformation-content matrix\nlogomaker rendering"| I["per-allele logo plots\n(PDF + PNG)"]

    style A fill:#f0f0f0,stroke:#333
    style C fill:#e8f4e8,stroke:#333
    style E fill:#e8f4e8,stroke:#333
    style G fill:#e8f4e8,stroke:#333
    style I fill:#fff3cd,stroke:#333
```

## Environment setup

This pipeline uses **MHCflurry** (TensorFlow-based) and **logomaker**, which
may conflict with the main project's PyTorch dependencies. It requires its own
virtual environment.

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
