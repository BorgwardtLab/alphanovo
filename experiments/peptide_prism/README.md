# MPNST Peptide-PRISM search

This directory reproduces the Peptide-PRISM proteogenomic search for the MPNST
HLA-I immunopeptidome. It does not contain the A375, plasma, personalized-genome,
or immunoglobulin-repertoire analyses.

## Analysis contract

- **Input cohort:** AlphaNovo predictions for the NF90-8, S462, and ST88-14
  tumour cell lines plus the unattributed D1/D2 acquisitions.
- **Checkpoint:** `no_pxd006939_ptm_holdout`. Do not reuse outputs from
  `mleb_05396`: 32% of confident MPNST calls differ between the checkpoints.
- **Peptide lengths:** 8–15 residues, matching the MPNST HLA-I length
  distribution.
- **Genome:** GRCh38 with Ensembl release 110, indexed by GEDI as `h.ens110`.
- **PRISM categories:** `CDS`, `UTR5`, `OffFrame`, `UTR3`, `Substitution`,
  `Frameshift`, `ncRNA`, `CDSintoIntron`, `OtherIntoIntron`, `Intronic`, and
  `Intergenic`, in that priority order.
- **Excluded search axes:** no `-var` personalized genome, no `-extra` protein
  database, and no in-search NetMHCpan filter.
- **Decoys:** deterministic reverse decoys; `-rnd` is not used.

`alphanovo_to_peaks.py convert-cohort` calibrates AlphaNovo scores once across
the complete MPNST cohort. The 0.5th and 99.5th score percentiles map to integer
PEAKS `ALC (%)` values 0 and 100. It writes:

- one `*.peaks.csv` per acquisition with `Fraction`, `Scan`, `Peptide`,
  `ALC (%)`, and `length` columns;
- `manifest.tsv` with `cohort` and `peaks_csv` columns;
- `calibration.json` with `lo`, `hi`, `min_len`, and `max_len`.

Peptide-PRISM writes `*.pep.csv.gz` as its FDR-filtered per-PSM contract.
`parse_prism_output.py` retains targets with `Q <= 0.01`, excludes `Unknown`,
and normalizes the PRISM stratum field to `category`. `dark_proteome.py`
partitions distinct peptide sequences by PRISM priority and writes a TSV with
`annotation` and `n_peptides`.

## FDR patch

GEDI 1.0.6f's `resources/nonparametric_fit.R` enters the mixture fit even when
a peptide length has fewer than ten decoys and therefore has no fitted decoy or
reference model. The first sparse length aborts with `object 'pFitted' not
found`; a later sparse length can silently reuse the previous length's model.

`prism_fdr_patch/resources/nonparametric_fit.R` resets the model state for each
length and skips lengths without a fitted model. Skipped lengths are explicitly
**not FDR-controlled** and must not enter reported peptide sets. `run_prism.sh`
prepends the patched resource on GEDI's classpath without modifying the shared
jar. The patched file marks every changed block and quotes the stock behavior
immediately beside it.

## Reproduce

Run commands from the repository root.

### 1. Build the genome index

```bash
PRISM_GENOME_DIR=/path/to/scratch/genome \
  bash experiments/peptide_prism/index_genome.sh
```

This downloads GRCh38 and Ensembl 110 through GEDI and registers `h.ens110`
under `~/.gedi/genomic/`.

### 2. Convert AlphaNovo predictions

```bash
PRISM_MPNST_HOLDOUT=/path/to/mpnst/predictions \
PRISM_OUTPUT=/path/to/ignored/output \
  uv run python experiments/peptide_prism/alphanovo_to_peaks.py convert-cohort
```

Without overrides, the script uses the project MPNST holdout-prediction and
`figure_data/peptide_prism` locations declared in `prism_data.py`.

### 3. Run Peptide-PRISM

The MPNST cohort currently produces eight acquisition rows, so the full run
uses array indices 0–7. Adjust the upper bound if a regenerated manifest has a
different row count.

```bash
export MANIFEST=/path/to/ignored/output/peaks_csv/mpnst_holdout/manifest.tsv
sbatch --array=0-7 experiments/peptide_prism/run_prism.sbatch
```

Set `PRISM_TEST=1` and `PRISM_OUT_TAG=_smoke` for GEDI's smoke mode. The runner
requests 16 CPUs, 72 GiB, and eight hours per acquisition and writes logs below
the ignored `figure_data/peptide_prism/logs` directory.

### 4. Aggregate the genomic categories

```bash
uv run python experiments/peptide_prism/dark_proteome.py aggregate \
  --prism-out /path/to/prism_out \
  --out-tsv /path/to/mpnst_peptides_by_category.tsv
```

Render the standalone category panel from that table when needed:

```bash
uv run python experiments/peptide_prism/dark_proteome.py render \
  --breakdown-tsv /path/to/mpnst_peptides_by_category.tsv \
  --out-prefix /path/to/mpnst_dark_proteome
```

### 5. Check fragment-spectrum support

`scripts/dia_search/spectral_agreement.py` predicts fragment intensities for
the MPNST non-CDS calls and a length-and-charge-matched CDS control, then scores
each prediction against the spectrum that produced the AlphaNovo call. Submit
`scripts/dia_search/run_spectral_agreement.sbatch` with the paths documented in
its header. `plot_spectral_agreement.py` renders the resulting TSV in the
repository environment.
