# Plasma cohort analysis

## Question

Which DIA-confirmed de novo peptides in 18 plasma donors are absent from the human reference proteome, and which donor immunoglobulin repertoire explains each retained peptide?

## Scheduler CLI

`personal_proteome_pipeline.py` is the only scheduler entry point. Run it from the repository root:

```bash
uv run --frozen python -m experiments.plasma.personal_proteome_pipeline --help
```

| Command | Submitted work |
|---|---|
| `canonical` | 18-donor inference array, DIA preparation and searches, six BCR stages, Figure 4 |
| `airr` | Complete AIRR-to-FASTA cohort build |
| `wgs` | 18-donor VEP array, FASTA build, postprocess dependency chain |
| `null` | Repertoire randomized-peptide control |
| `unassigned` | Optional unassigned-peptide source analysis |

Examples:

```bash
uv run --frozen python -m experiments.plasma.personal_proteome_pipeline canonical --output-root runs/personal_proteome
uv run --frozen python -m experiments.plasma.personal_proteome_pipeline airr --sequence-field sequence_aa
uv run --frozen python -m experiments.plasma.personal_proteome_pipeline wgs --output-root runs/personal_proteome
uv run --frozen python -m experiments.plasma.personal_proteome_pipeline null --replicates 10
uv run --frozen python -m experiments.plasma.personal_proteome_pipeline unassigned --database-dir runs/personal_proteome/publications/unassigned_peptides
```

Every path has a CLI option and an environment-variable equivalent shown by the subcommand help. Submitit owns resource requests, arrays, dependencies, and logs beneath `OUT_ROOT/logs`.

## Canonical inputs

| Variable | Default input |
|---|---|
| `CKPT` | `/fs/pool/pool-mann-projects/Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt` |
| `PLASMA_HDF` | `/fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA/hdf` |
| `PREDICTIONS` | `/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_joint_bidirectional_epoch08/plasma` |
| `IG_FASTA` | `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/ig_fasta_fulldepth/sequence_aa/current` |
| `CONTAMINANT_FASTA` | `${OUT_ROOT}/publications/unassigned_peptides/thisp_contaminant.fasta` |

`IG_FASTA` must contain one complete 18-donor AIRR generation: `ig_fasta_manifest.tsv`, `Ind<N>.ig.fasta`, `Ind<N>.ig.records.parquet`, and `Ind<N>.ig.selection.json`.

## Canonical stages

| Stage | Primary output |
|---|---|
| `01_aggregate_predictions.py` | `peptides_all.parquet` |
| `02_classify_reference.py` | `peptide_categories.parquet` |
| `03_select_candidates.py` | `dia_confirmed_candidates.parquet` |
| `04_match_repertoires.py` | `donor_specific_peptides.tsv`, `04_match_repertoires/peptide_matches.tsv` |
| `05_place_regions.py` | `05_place_regions/peptide_regions.tsv` |
| `06_compare_germline.py` | `06_compare_germline/peptide_strata.tsv` |

After stage 06, `experiments.plasma.panels.figure4` writes `fig4.pdf` and `fig4.png` to `RUN_ROOT`. The default is `runs/personal_proteome/publications/figures`.
