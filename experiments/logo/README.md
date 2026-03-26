# Logo Plot Pipeline

Modular pipeline for generating per-allele HLA-I binding motif sequence logos
from de novo peptide predictions. Supports cross-model comparison (AlphaNovo,
InstaNovo, PiPrimeNovo) with percentile-matched scoring and bootstrapped
confidence intervals.

## Pipeline overview

```mermaid
flowchart TD
    A[predictions] --> B

    subgraph B[00_csv_to_fasta.py]
        direction TB
        B1[Load and concat CSVs]
        B2[Score filter]
        B3[Drop NaN and deduplicate]
        B1 --> B2 --> B3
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
        F2[Predict EL score per allele via NetMHCpan]
        F3[Keep all alleles passing rank threshold]
        F1 --> F2 --> F3
    end

    F --> G[binding_predictions.tsv]
    G --> H
    G --> J

    subgraph H[03_plot_logos.py]
        direction TB
        H1[Group peptides by allele]
        H2[Build information-content matrix]
        H3[Render logo with logomaker]
        H1 --> H2 --> H3
    end

    H --> I[per-allele logo plots]

    subgraph J[04_compare_motifs.py]
        direction TB
        J1[Build observed PFMs per allele]
        J2[Load DTU reference PSSMs]
        J3[IC-weighted Pearson and JSD]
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

| Model | Dataset | 9-mers | Binders | Pearson (IC-wt) | JSD (IC-wt) |
|-------|---------|--------|---------|-----------------|-------------|
| AlphaNovo | 10ms | 8,649 | 6,308 | 0.350 [0.345, 0.355] | 0.511 [0.509, 0.513] |
| InstaNovo | 10ms | 8,059 | 5,930 | 0.358 [0.352, 0.363] | 0.508 [0.507, 0.510] |
| PiPrimeNovo | 10ms | 7,172 | 5,620 | 0.352 [0.347, 0.358] | 0.509 [0.507, 0.511] |
| AlphaNovo | 3ms | 13,904 | 7,442 | 0.338 [0.334, 0.342] | 0.518 [0.517, 0.520] |
| InstaNovo | 3ms | 13,346 | 7,403 | 0.358 [0.353, 0.363] | 0.510 [0.509, 0.512] |
| PiPrimeNovo | 3ms | 11,345 | 7,188 | 0.342 [0.338, 0.347] | 0.514 [0.513, 0.516] |

### Top 5% (percentile 95), bootstrapped 95% CIs

| Model | Dataset | 9-mers | Binders | Pearson (IC-wt) | JSD (IC-wt) |
|-------|---------|--------|---------|-----------------|-------------|
| AlphaNovo | 10ms | 4,298 | 3,751 | 0.358 [0.352, 0.364] | 0.507 [0.505, 0.510] |
| InstaNovo | 10ms | 3,818 | 3,207 | 0.353 [0.346, 0.359] | 0.509 [0.507, 0.511] |
| PiPrimeNovo | 10ms | 3,749 | 3,219 | 0.347 [0.341, 0.354] | 0.511 [0.509, 0.513] |
| AlphaNovo | 3ms | 9,843 | 6,267 | 0.346 [0.342, 0.351] | 0.515 [0.513, 0.517] |
| InstaNovo | 3ms | 8,538 | 5,559 | 0.355 [0.350, 0.360] | 0.510 [0.509, 0.512] |
| PiPrimeNovo | 3ms | 6,910 | 4,880 | 0.341 [0.335, 0.346] | 0.515 [0.513, 0.516] |

### Key observations

- All three models produce similar motif quality at equal confidence thresholds.
- InstaNovo has a slight edge on 3ms data; on 10ms the models are
  indistinguishable within CIs.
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
uv run python experiments/logo/run_dataset.py --dataset 10ms
uv run python experiments/logo/run_dataset.py --dataset all
```

### Cross-model comparison

```bash
# Top 10% of each model, with 1000 bootstrap iterations
uv run python experiments/logo/run_comparison.py --percentile 90 --bootstrap 1000

# Submit to SLURM
cd experiments/logo
PERCENTILE=90 BOOTSTRAP=1000 sbatch run_comparison_slurm.sh
```

### Step by step

```bash
# Step 0: Convert CSVs to FASTA (optional score filter)
uv run python experiments/logo/00_csv_to_fasta.py \
    --input-dir /path/to/predictions/ \
    --output output/peptides.fasta \
    --min-score 0.9

# Step 1: Filter to 9-mers (I/L normalization on by default)
uv run python experiments/logo/01_filter_9mers.py \
    --input output/peptides.fasta \
    --output output/filtered_9mers.tsv

# Step 2: Predict HLA-I binding via NetMHCpan 4.2
uv run python experiments/logo/02_predict_binding.py \
    --input output/filtered_9mers.tsv \
    --output output/binding_predictions.tsv

# Step 3: Generate logo plots
uv run python experiments/logo/03_plot_logos.py \
    --input output/binding_predictions.tsv \
    --output-dir output/logos/

# Step 4: Compare against DTU reference motifs
uv run python experiments/logo/04_compare_motifs.py \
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
    /path/to/mzml experiments/logo/data/instanovo/10ms /path/to/env

# PiPrimeNovo (needs MGF input — convert from HDF first)
uv run python -m alphanovo.utils.converters.speclib_to_mgf /path/to/hdf /path/to/mgf
sbatch external_model_evals/inference/run_piprimenovo.sh \
    /path/to/mgf experiments/logo/data/piprimenovo/10ms /path/to/env
```

## Data layout

All intermediate data lives under `data/` (gitignored):

```
data/
├── envs/{instanovo,piprimenovo}/   # isolated model environments
├── mgf/{10ms,3ms}/                 # MGF files (converted from HDF)
├── reference/                      # DTU .mat files
├── alphanovo/{10ms,3ms}/           # AlphaNovo pipeline outputs
├── instanovo/{10ms,3ms}/           # InstaNovo predictions + outputs
└── piprimenovo/{10ms,3ms}/         # PiPrimeNovo predictions + outputs
```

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
| `00_csv_to_fasta.py` | `--min-score` | None | Minimum score threshold |
| `00_csv_to_fasta.py` | `--peptide-column` | `peptide_prediction_detokenized_unmodified` | CSV column with sequences |
| `01_filter_9mers.py` | `--length` | 9 | Peptide length to keep |
| `01_filter_9mers.py` | `--il-normalize` | enabled | Replace L with I |
| `02_predict_binding.py` | `--alleles` | A375 genotype | Comma-separated HLA alleles |
| `02_predict_binding.py` | `--rank-threshold` | 2.0 | EL %rank cutoff |
| `02_predict_binding.py` | `--netmhcpan-home` | see `datasets.yaml` | NetMHCpan 4.2 path |
| `03_plot_logos.py` | `--min-peptides` | 20 | Min binders per allele to plot |
| `03_plot_logos.py` | `--format` | `pdf` | Output format |
| `04_compare_motifs.py` | `--reference-dir` | required | Directory with DTU .mat files |
| `04_compare_motifs.py` | `--min-peptides` | 20 | Min peptides per allele |
| `run_comparison.py` | `--percentile` | 95 | Percentile threshold (95 = top 5%) |
| `run_comparison.py` | `--bootstrap` | 0 | Bootstrap iterations (0 = disabled) |

## Future directions

### Short-term

- **Multi-length analysis.** The pipeline currently filters to 9-mers only. HLA-I
  presents 8-11mers; extending to multiple lengths would capture the full binding
  repertoire and reveal length preferences per allele.
- **Database search overlap.** Compare de novo-only peptides against FragPipe/DIA-NN
  database search results from Maria Wahle's existing A375 runs. Quantify how many
  de novo peptides are missed by database search and vice versa.
- **More cell lines.** A375 is a single genotype. Running the same pipeline on
  mono-allelic cell lines (e.g. PXD008572 for HLA-B58:01) would test whether
  motif recovery generalizes.
- **PTM-aware motifs.** Phosphorylation and citrullination alter HLA binding.
  Keeping modification annotations through the pipeline (instead of stripping
  them in step 01) would enable PTM-specific motif analysis.

### Medium-term

- **Neoantigen discovery.** Use de novo peptides that don't match any reference
  proteome as candidate neoantigens. Requires a proteome-subtraction step and
  FDR control for the de novo identifications.
- **DIA support.** Maria Wahle's narrow-window DIA data (16 files) already has
  AlphaNovo predictions. Extending the pipeline to handle DIA-NN + de novo would
  enable quantitative motif analysis with proper precursor intensities.
- **Binding predictor comparison.** Replace or supplement NetMHCpan with
  MHCflurry 2.0 or TransPHLA to check whether motif quality depends on the
  binding predictor rather than the de novo model.
- **Casanovo.** The `external_model_evals/` framework already supports Casanovo.
  Adding it to the comparison would cover the four major de novo models.

### Long-term

- **De novo-augmented FASTA search.** Maria Wahle's pipeline already does this
  (builds extended FASTAs from de novo predictions, re-searches with FragPipe).
  Systematically benchmarking how de novo augmentation improves peptide yield
  per allele would quantify the practical value of each model.
- **HLA-II.** Extend to class II (longer peptides, different binding groove).
  Requires different length filters, different binding predictors (NetMHCIIpan),
  and different reference motifs.
- **Clinical immunopeptidomics.** Apply to patient tumor samples where the HLA
  genotype is known from WES. This is the end goal — de novo models enabling
  personalized neoantigen identification without a patient-specific database.
