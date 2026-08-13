# MPNST Peptide-PRISM instance

This instance reproduces the Peptide-PRISM proteogenomic search for the MPNST
HLA-I immunopeptidome. Reusable conversion, parsing, aggregation, GEDI, and
plotting code lives outside this directory; this directory contains only the
MPNST contract, filesystem bindings, and SLURM launchers.

## Analysis contract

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

`config.sh` is the single MPNST binding. It contains the values above plus the
current Hyde dataset, output, GEDI, R-library, and genome-index paths. Override
any path in the environment when running elsewhere. No reusable Python or shell
module contains those defaults.

## Reproduce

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

This writes one PEAKS CSV per acquisition, a two-column `manifest.tsv`, and the
shared `calibration.json` below `peaks_csv/mpnst_holdout/`.

### 3. Run Peptide-PRISM

The current cohort produces eight manifest rows:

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

The wrapper applies the instance's 1% q-value and annotation priority, then
writes `mpnst_peptides_by_category.tsv`. Render the category panel separately:

```bash
source experiments/peptide_prism/instances/mpnst/config.sh
uv run --frozen python scripts/peptide_prism/plot_dark_proteome.py \
  --breakdown-tsv "$PRISM_PEPTIDES_TSV" \
  --output-prefix "$PRISM_OUTPUT_DIR/mpnst_dark_proteome" \
  --title "MPNST dark-proteome HLA ligands"
```

### 5. Check fragment-spectrum support

The fragment control scores non-CDS calls and a length-and-charge-matched CDS
control against the spectra that produced the AlphaNovo calls. PeptDeep runs in
its isolated Python 3.11 script environment; only the MPNST launcher knows the
cohort paths and SLURM resources.

```bash
PRISM_HDF_DIR=/path/to/spectrum/hdf \
  sbatch experiments/peptide_prism/instances/mpnst/run_spectral_agreement.sbatch
```

After the job completes:

```bash
source experiments/peptide_prism/instances/mpnst/config.sh
uv run --frozen python scripts/peptide_prism/plot_spectral_agreement.py \
  "$PRISM_SPECTRAL_OUTPUT_DIR" --min-matched "$PRISM_SPECTRAL_MIN_MATCHED"
```
