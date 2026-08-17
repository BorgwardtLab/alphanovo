# MPNST Peptide-PRISM workflow

The MPNST workflow analyzes AlphaNovo HLA-I predictions from NF90-8, S462,
ST88-14, D1, and D2. The scripts convert predictions to PEAKS-formatted CSVs,
map peptides to GRCh38/Ensembl 110 with Peptide-PRISM, filter matches at 1% FDR,
and aggregate genomic annotations. Shared code lives in
`alphanovo/peptide_prism/` and `scripts/peptide_prism/`. MPNST paths, analysis
options, and SLURM resources live under `experiments/peptide_prism/mpnst/`.

## Fixed MPNST settings

- **Input cohort:** AlphaNovo predictions for NF90-8, S462, and ST88-14 tumour
  cell lines plus the unattributed D1/D2 acquisitions.
- **Checkpoint:** `no_pxd006939_ptm_holdout`. Outputs from `mleb_05396` are not
  interchangeable: 32% of confident MPNST calls differ.
- **Score calibration:** within each acquisition, the 0.5th and 99.5th score
  percentiles map to integer PEAKS `ALC (%)` values 0 and 100.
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
  bash experiments/peptide_prism/mpnst/index_genome.sh
```

### 2. Convert AlphaNovo predictions

```bash
PRISM_PREDICTIONS_DIR=/path/to/mpnst/predictions \
PRISM_OUTPUT_DIR=/path/to/ignored/output \
  bash experiments/peptide_prism/mpnst/convert_predictions.sh
```

`convert_predictions.sh` writes one PEAKS-formatted CSV per acquisition, a
two-column `manifest.tsv`, and `calibration.json` with score anchors keyed by
source prediction filename below `peaks_csv/mpnst_holdout/`. The
`*.peaks.csv` files contain converted AlphaNovo results; they are not outputs
from the PEAKS software.

### 3. Submit Peptide-PRISM searches and aggregation

```bash
experiments/peptide_prism/mpnst/submit_prism.sh
```

`submit_prism.sh` counts the data rows in `manifest.tsv`, submits one
Peptide-PRISM array task per acquisition, and limits the array to four
concurrent tasks. Each search task requests 16 CPUs, 72 GiB, and eight hours.
The submitter then schedules the same file in aggregation mode with an
`afterok` dependency on the complete array. The aggregation job requests one
CPU, 4 GiB, and 15 minutes and cannot start if any search task fails. The
submitter prints both SLURM job IDs.

The aggregation mode filters Peptide-PRISM rows at the 1% q-value from
`config.sh`, assigns genomic annotations in the configured priority order, and
writes `mpnst_peptides_by_category.tsv`.

For GEDI's smoke mode, set `PRISM_TEST=1` and `PRISM_OUT_TAG=_smoke` before
running the submitter. Search results go to `prism_out_smoke/`, and
aggregation writes `mpnst_peptides_by_category_smoke.tsv` instead of replacing
the complete result.
