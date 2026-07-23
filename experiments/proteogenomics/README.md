# Kaleidoscope: personalized-genome proteogenomic mapping

Maps AlphaNovo peptide predictions from any sample type—including HLA immunopeptidomics, plasma, and
tissue proteomics—to their exact per-sample genomic origin. It searches a personalized genome and
splice-aware transcriptome with a target-decoy FDR ported from Peptide-PRISM (`ecdf_fdr.R`).

Package: `kaleidoscope/`. CLI: `kaleidoscope run`.

## Run

Run one sample:

```bash
kaleidoscope run \
  --sample sample-a \
  --predictions /path/to/predictions.csv \
  --ref-fasta /path/to/reference.fasta \
  --gtf /path/to/annotation.gtf \
  --mutect2-vcf /path/to/variants.vcf \
  --ig-airr /path/to/sample/airr.tsv \
  --out-dir /path/to/results/sample
```

For a SLURM cohort, create a tab-separated manifest with `sample`, `predictions`, `mutect2_vcf`, and
optional `ig_airr` columns. Use `-` for a missing VCF or AIRR, then submit one array task per data row:

```bash
sbatch --array=1-N%4 \
  --export=ALL,MANIFEST=/path/to/samples.tsv,REF_FASTA=/path/to/reference.fasta,GTF=/path/to/annotation.gtf,OUT_ROOT=/path/to/results \
  experiments/proteogenomics/run.sbatch

kaleidoscope cohort-sankey \
  --runs /path/to/results \
  --out-html /path/to/results/cohort_sankey.html
```

## Per-sample outputs

| file | contents |
| `provenance.parquet` | one row per distinct target realization: genomic coordinates for genome/transcript hits; assignment-only AIRR rows use `locus_type=airr`, `chrom=AIRR`, and sentinel coordinates; includes `pattern`, `resolved_seq`, `Q_realization`, `accepted`, `category`, and variant support |
| `peptide_candidates.csv` | every length-valid normalized peptide with `n_spectra`, `max_score`, `mapped`, `accepted`, `min_q_realization`, and assigned `origin` |
| `category_summary.csv` | accepted realizations per locus × category × `variant_supported` |
| `ig_peptides.csv` | accepted AIRR-assigned peptides with per-peptide `n_spectra`; consumed by `cohort-sankey` |
| `category_split.csv` | accepted spectra+peptides per category split public vs personal, with the personal count under **both** definitions: `category, n_spectra, n_peptides, personal_strict_spectra, personal_strict_peptides, personal_inclusive_spectra, personal_inclusive_peptides` (summed across samples into `cohort_category_split.csv`) |
| `funnel.csv` | spectrum-funnel edges `(source, target, count)` — the input to `cohort-sankey` |
| `sankey.html` | the sample's funnel figure |

## The one Sankey: what maps where

A single figure follows every **acquired spectrum** through the pipeline gates to its genomic origin
(link width = number of spectra):

```text
acquired ─▶ length ─▶ score ─▶ map ─▶ FDR ─▶ origin
            gate      gate     gate    gate    CDS / 5'UTR / 3'UTR / ncRNA /
                                                intronic / intergenic / antisense /
                                                off-frame-CDS / IG
```

The Sankey is a read-only view of mapping and acceptance results; it never filters or feeds back into
pipeline outputs.

- **length gate** — retains predictions inside the `[min_len, max_len]` peptide-length window.
- **score gate** — retains predictions with `Score >= min_score` (`--min-score`, default **0.9**).
  The gate restricts accepted results, not the full-null FDR calibration.
- **map gate** — separates patterns with a genome, transcriptome, or optional AIRR target match.
- **FDR gate** — separates mapped spectra at `Q_realization <= q_cutoff`.
- **origin** — assigns each peptide once using `CDS → IG → dark-category` priority. `IG` is available
  only when `--ig-airr` is supplied and the peptide matches a productive IGH/IGK/IGL AIRR record.
  Other origins split into **public** (canonical mapping) and **personal** (variant-dependent mapping)
  where both occur.

Counts are **spectra (PSMs)**. A PSM belongs to one sample, so summing per-sample funnels does not
double-count spectra. Applying the same `q_cutoff` to every sample keeps each component controlled.

## FDR / decoy model (PRISM-matched)

Genomic decoys are the **reverse** (not reverse-complement) of each personalized genomic window,
six-frame translated. When `--ig-airr` is supplied, productive IGH/IGK/IGL amino-acid records are
targets and their reversed amino-acid sequences are decoys. Both tracks enter the same competitive
PSM-level FDR. FDR is `ecdf_fdr.R` grouped by `(UniqueGenome, length)` with the
≥100-target/≥100-decoy rule and nearest-length fallback. **`min_len` defaults to 8** so short-length
decoy bins populate. Isobaric matching collapses I/L and applies every mass-equivalent 1↔2 and 2↔2
amino-acid substitution generated from standard residue masses.

## Optional AIRR assignment

Pass a sample AIRR repertoire directly to the normal run:

```bash
kaleidoscope run \
  --sample sample-a \
  --predictions /path/to/predictions.csv \
  --ref-fasta /path/to/reference.fasta \
  --gtf /path/to/annotation.gtf \
  --mutect2-vcf /path/to/variants.vcf \
  --ig-airr /path/to/sample/airr.tsv \
  --out-dir /path/to/results/sample
```

Kaleidoscope searches productive IGH/IGK/IGL `sequence_alignment_aa` records with the same complete
isobaric matcher used for genomic sequences. Reversed AIRR sequences supply decoys to the existing
realization FDR. No control individuals or target-specific-clone model is used. Without `--ig-airr`,
the AIRR track is absent and assignment reduces to `CDS → dark category`.
