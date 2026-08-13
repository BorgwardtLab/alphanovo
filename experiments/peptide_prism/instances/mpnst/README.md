# MPNST Peptide-PRISM workflow

`instances/mpnst/` analyzes AlphaNovo HLA-I predictions from NF90-8, S462,
ST88-14, D1, and D2. The scripts convert predictions to PEAKS-formatted CSVs,
map peptides to GRCh38/Ensembl 110 with Peptide-PRISM, filter matches at 1% FDR,
aggregate genomic annotations, and measure fragment-spectrum agreement. Shared
code lives in `alphanovo/peptide_prism/` and `scripts/peptide_prism/`; files
under `instances/mpnst/` set the MPNST paths, analysis options, and SLURM
resources.

## Fixed MPNST settings

- **Input cohort:** AlphaNovo predictions for NF90-8, S462, and ST88-14 tumour
  cell lines plus the unattributed D1/D2 acquisitions.
- **Checkpoint:** `no_pxd006939_ptm_holdout`. Outputs from `mleb_05396` are not
  interchangeable: 32% of confident MPNST calls differ.
- **Score calibration:** the 0.5th and 99.5th percentiles across the complete
  cohort map to integer PEAKS `ALC (%)` values 0 and 100.
- **Peptide lengths:** 8–15 residues.
- **Genome:** GRCh38 with Ensembl release 110, registered as `h.ens110`.
- **Annotation priority:** `CDS`, `UTR5`, `OffFrame`, `UTR3`, `Substitution`,
  `Frameshift`, `ncRNA`, `CDSintoIntron`, `OtherIntoIntron`, `Intronic`, and
  `Intergenic`.
- **Excluded search axes:** no personalized VCF, extra protein database, or
  in-search NetMHCpan filter.
- **Decoys:** deterministic reverse decoys; `-rnd` is not used.

`config.sh` sets the MPNST values listed above and the default Hyde paths for
predictions, outputs, GEDI, R libraries, and the genome index. Environment
variables can override the paths. Shared package and script files contain no
MPNST defaults.

## Run the MPNST analysis

Run from the repository root. Generated data stays below the ignored output
location configured by `PRISM_OUTPUT_DIR`.

### 1. Build the reference index once

```bash
PRISM_GENOME_DIR=/path/to/scratch/genome \
  bash experiments/peptide_prism/instances/mpnst/index_genome.sh
```

### 2. Convert AlphaNovo predictions

```bash
PRISM_PREDICTIONS_DIR=/path/to/mpnst/predictions \
PRISM_OUTPUT_DIR=/path/to/ignored/output \
  bash experiments/peptide_prism/instances/mpnst/convert_predictions.sh
```

`convert_predictions.sh` writes one PEAKS-formatted CSV per acquisition, a
two-column `manifest.tsv`, and one shared `calibration.json` below
`peaks_csv/mpnst_holdout/`. The `*.peaks.csv` files contain converted AlphaNovo
results; they are not outputs from the PEAKS software.

### 3. Run Peptide-PRISM

The MPNST conversion produces eight manifest data rows:

```bash
sbatch --array=0-7 experiments/peptide_prism/instances/mpnst/run_prism.sbatch
```

Set `PRISM_TEST=1` and `PRISM_OUT_TAG=_smoke` for GEDI's smoke mode. The array
requests 16 CPUs, 72 GiB, and eight hours per acquisition. Each task calls the
generic `scripts/peptide_prism/run_prism.sh` with values exported by
`config.sh`.

### 4. Aggregate genomic annotations

```bash
bash experiments/peptide_prism/instances/mpnst/aggregate_results.sh
```

`aggregate_results.sh` filters Peptide-PRISM rows at the 1% q-value configured
in `config.sh`, assigns genomic annotations in the configured priority order,
and writes `mpnst_peptides_by_category.tsv`.

### 5. Check fragment-spectrum support

The fragment control scores non-CDS calls and a length-and-charge-matched CDS
control against the spectra that produced the AlphaNovo calls. PeptDeep runs in
the isolated Python 3.11 environment created by `spectral_agreement.py`;
`run_spectral_agreement.sbatch` reads MPNST paths and SLURM resources from
`config.sh`.

```bash
PRISM_HDF_DIR=/path/to/spectrum/hdf \
  sbatch experiments/peptide_prism/instances/mpnst/run_spectral_agreement.sbatch
```

`run_spectral_agreement.sbatch` writes `spectral_agreement.tsv` and logs
per-group cosine quartiles.
