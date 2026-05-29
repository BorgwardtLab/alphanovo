# Logo Plot Pipeline

Modular pipeline for generating per-allele HLA-I binding motif sequence logos
from de novo peptide predictions. Supports cross-model comparison (AlphaNovo,
InstaNovo, PiPrimeNovo) with percentile-matched scoring and bootstrapped
confidence intervals.

## Pipeline overview

```mermaid
flowchart TD
    A[predictions] --> B

    subgraph B[csv_to_fasta.py]
        direction TB
        B1[Load and concat CSVs]
        B2[Score filter]
        B3[Drop NaN and deduplicate]
        B1 --> B2 --> B3
    end

    B --> C[peptides.fasta]
    C --> D

    subgraph D[filter_9mers.py]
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

    subgraph F[predict_binding.py]
        direction TB
        F1[Load peptides]
        F2[Predict EL score per allele via NetMHCpan]
        F3[Keep all alleles passing rank threshold]
        F1 --> F2 --> F3
    end

    F --> G[binding_predictions.tsv]
    G --> H
    G --> J

    subgraph H[plot_logos.py]
        direction TB
        H1[Group peptides by allele]
        H2[Build information-content matrix]
        H3[Render logo with logomaker]
        H1 --> H2 --> H3
    end

    H --> I[per-allele logo plots]

    subgraph J[compare_motifs.py]
        direction TB
        J1[Build observed PFMs per allele]
        J2[Load DTU reference PSSMs]
        J3[IC-weighted Spearman and JSD]
        J1 --> J2 --> J3
    end

    J --> K[motif_comparison.tsv + plot]
```

## Results

Cross-model comparison on A375 melanoma DDA data (3 replicates TYW2 + 3 WT per
injection time). Scores are percentile-matched (each model keeps its top N% of
predictions by confidence). Reference motifs are DTU MHCMotifViewer EL-based
PSSMs for the A375 HLA genotype.

### Top 10% (percentile 90), bootstrapped 95% CIs

| Model | Dataset | 9-mers | Binders | Binder Ratio | Spearman (IC-wt) | JSD (IC-wt) |
|-------|---------|--------|---------|-------------|-----------------|-------------|
| AlphaNovo | 10ms | 8,649 | 6,308 | 0.729 [0.720, 0.739] | 0.518 [0.510, 0.525] | 0.511 [0.509, 0.513] |
| InstaNovo | 10ms | 8,059 | 5,930 | 0.736 [0.725, 0.746] | 0.509 [0.500, 0.517] | 0.508 [0.507, 0.510] |
| PiPrimeNovo | 10ms | 7,172 | 5,620 | 0.783 [0.773, 0.793] | 0.519 [0.510, 0.527] | 0.509 [0.507, 0.511] |
| AlphaNovo | 3ms | 13,904 | 7,442 | 0.535 [0.527, 0.543] | 0.521 [0.512, 0.528] | 0.518 [0.517, 0.520] |
| InstaNovo | 3ms | 13,346 | 7,403 | 0.554 [0.546, 0.563] | 0.514 [0.506, 0.522] | 0.510 [0.509, 0.512] |
| PiPrimeNovo | 3ms | 11,345 | 7,188 | 0.634 [0.625, 0.642] | 0.514 [0.506, 0.522] | 0.514 [0.513, 0.516] |

### Top 5% (percentile 95), bootstrapped 95% CIs

| Model | Dataset | 9-mers | Binders | Binder Ratio | Spearman (IC-wt) | JSD (IC-wt) |
|-------|---------|--------|---------|-------------|-----------------|-------------|
| AlphaNovo | 10ms | 4,298 | 3,751 | 0.873 [0.863, 0.882] | 0.515 [0.505, 0.525] | 0.507 [0.505, 0.509] |
| InstaNovo | 10ms | 3,818 | 3,207 | 0.840 [0.828, 0.853] | 0.506 [0.495, 0.516] | 0.509 [0.507, 0.511] |
| PiPrimeNovo | 10ms | 3,749 | 3,219 | 0.859 [0.848, 0.870] | 0.517 [0.507, 0.526] | 0.511 [0.508, 0.513] |
| AlphaNovo | 3ms | 9,843 | 6,267 | 0.637 [0.628, 0.646] | 0.519 [0.511, 0.528] | 0.515 [0.513, 0.517] |
| InstaNovo | 3ms | 8,538 | 5,559 | 0.651 [0.641, 0.661] | 0.506 [0.497, 0.514] | 0.510 [0.509, 0.512] |
| PiPrimeNovo | 3ms | 6,910 | 4,880 | 0.706 [0.695, 0.717] | 0.514 [0.506, 0.523] | 0.515 [0.513, 0.517] |

### Key observations

- Motif quality (Spearman, JSD) is indistinguishable across all three models
  at equal confidence thresholds. CIs overlap in every comparison.
- PiPrimeNovo has a significantly higher binder ratio (fraction of predicted
  9-mers that are HLA binders), meaning its high-confidence predictions are
  more enriched for binding peptides.
- Binder ratios drop on 3ms data for all models, consistent with lower
  spectral quality producing noisier predictions.
- Confidence scores are not comparable across models. AlphaNovo uses
  `prod(token_probs) - mass_mismatch_penalty`, InstaNovo uses
  `sum(log(token_probs))`, and PiPrimeNovo uses CTC beam confidence.
  Percentile matching is used to make the comparison fair.

## Dependencies

Install the `logo` optional dependency group:

```bash
uv pip install -e ".[logo]"
```

This adds `logomaker`. All other dependencies (typer, loguru, pandas, matplotlib,
scipy) are already part of the main project.

**NetMHCpan 4.2** is a licensed binary from DTU and must be installed separately.
The default path is configured in `datasets.yaml` under `netmhcpan_home`.

**DTU reference PSSMs** (`.mat` files) must be placed in `data/reference/`. These
are EL-based PSSMs from the DTU MHCMotifViewer. I/L normalization is applied
automatically when loading.

## Usage

### Config-driven runner (AlphaNovo only)

```bash
uv run python experiments/hla/run_dataset.py --dataset 10ms
uv run python experiments/hla/run_dataset.py --dataset all
```

### Cross-model comparison

```bash
# Top 10% of each model, with 1000 bootstrap iterations
uv run python experiments/hla/run_comparison.py --percentile 90 --bootstrap 1000

# Submit to SLURM
mkdir -p logs/slurm_logs
PERCENTILE=90 BOOTSTRAP=1000 sbatch experiments/hla/run_comparison_slurm.sh
```

### Step by step

```bash
# Step 0: Convert CSVs to FASTA (optional score filter)
uv run python experiments/hla/csv_to_fasta.py \
    --input-dir /path/to/predictions/ \
    --output output/peptides.fasta \
    --min-score 0.9

# Step 1: Filter to 9-mers (I/L normalization on by default)
uv run python experiments/hla/filter_9mers.py \
    --input output/peptides.fasta \
    --output output/filtered_9mers.tsv

# Step 2: Predict HLA-I binding via NetMHCpan 4.2
uv run python experiments/hla/predict_binding.py \
    --input output/filtered_9mers.tsv \
    --output output/binding_predictions.tsv

# Step 3: Generate logo plots
uv run python experiments/hla/plot_logos.py \
    --input output/binding_predictions.tsv \
    --output-dir output/logos/

# Step 4: Compare against DTU reference motifs
uv run python experiments/hla/compare_motifs.py \
    --input output/binding_predictions.tsv \
    --reference-dir data/reference/ \
    --output output/motif_comparison.tsv
```

### Running external models

InstaNovo and PiPrimeNovo inference scripts are in
`external_model_evals/inference/`:

```bash
# InstaNovo (needs mzML input)
sbatch external_model_evals/inference/run_instanovo.sh \
    /path/to/mzml experiments/hla/data/instanovo/10ms /path/to/env

# PiPrimeNovo (needs MGF input — convert from HDF first)
uv run python -m alphanovo.utils.converters.speclib_to_mgf /path/to/hdf /path/to/mgf
sbatch external_model_evals/inference/run_piprimenovo.sh \
    /path/to/mgf experiments/hla/data/piprimenovo/10ms /path/to/env
```

## Data layout

All intermediate pipeline data lives under `data/` (gitignored):

```
data/
├── envs/{instanovo,piprimenovo}/   # isolated model environments
├── mgf/{10ms,3ms}/                 # MGF files (converted from HDF)
├── reference/                      # DTU .mat files
├── alphanovo/{10ms,3ms}/           # AlphaNovo pipeline outputs
├── instanovo/{10ms,3ms}/           # InstaNovo predictions + outputs
└── piprimenovo/{10ms,3ms}/         # PiPrimeNovo predictions + outputs
```

Generated HLA figure artifacts are kept outside the worktree at:

```
/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/
```

For local VS Code browsing, this worktree keeps ignored symlinks:

```
experiments/hla/figure -> /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/
experiments/hla/data -> /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/
```

The historical local `logo_binder_pipeline/data` tree is stored at:

```
/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/
```

That directory contains a README with source-data pointers. Large upstream
source data remains under `/fs/pool/pool-mann-projects/Maria_Wahle/Projects/`
and is not copied into the figure-data directory.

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
| `csv_to_fasta.py` | `--min-score` | None | Minimum score threshold |
| `csv_to_fasta.py` | `--peptide-column` | `peptide_prediction_detokenized_unmodified` | CSV column with sequences |
| `filter_9mers.py` | `--length` | 9 | Peptide length to keep |
| `filter_9mers.py` | `--il-normalize` | enabled | Replace L with I |
| `predict_binding.py` | `--alleles` | A375 genotype | Comma-separated HLA alleles |
| `predict_binding.py` | `--rank-threshold` | 2.0 | EL %rank cutoff |
| `predict_binding.py` | `--netmhcpan-home` | see `datasets.yaml` | NetMHCpan 4.2 path |
| `plot_logos.py` | `--min-peptides` | 20 | Min binders per allele to plot |
| `plot_logos.py` | `--format` | `pdf` | Output format |
| `compare_motifs.py` | `--reference-dir` | required | Directory with DTU .mat files |
| `compare_motifs.py` | `--min-peptides` | 20 | Min peptides per allele |
| `run_comparison.py` | `--percentile` | 95 | Percentile threshold (95 = top 5%) |
| `run_comparison.py` | `--bootstrap` | 0 | Bootstrap iterations (0 = disabled) |
| `run_binder_curve.py` | `--sample-subset` | `all` | Prediction files to include: `all`, `controls` (`*_wt_*`), or `treated` (`*_TYW2_*`) |

## Future directions

### Short-term

- **Multi-length:** extend to 8-11mers (HLA-I presents more than just 9-mers)
- **DB search overlap:** compare de novo peptides vs FragPipe/DIA-NN results on the same A375 data
- **More cell lines:** test on mono-allelic lines (e.g. PXD008572, HLA-B58:01)
- **PTM-aware motifs:** keep phospho/citrullination annotations instead of stripping them

### Medium-term

- **Neoantigen discovery:** find de novo peptides absent from the reference proteome
- **DIA support:** extend pipeline to narrow-window DIA data (already acquired)
- **Binding predictor comparison:** swap NetMHCpan for MHCflurry 2.0 or TransPHLA
- **Add Casanovo:** the eval framework already supports it, just needs inference + comparison

### Long-term

- **De novo-augmented FASTA search:** benchmark how de novo augmentation improves peptide yield per allele
- **HLA-II:** class II needs different lengths, NetMHCIIpan, and different reference motifs
- **Clinical samples:** apply to patient tumors with known HLA genotype from WES
