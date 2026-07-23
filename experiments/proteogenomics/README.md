# Kaleidoscope: personalized-genome proteogenomic mapping

Maps AlphaNovo peptide predictions from any sample type—including HLA immunopeptidomics, plasma, and
tissue proteomics—to exact per-sample genomic origins. It searches both reference and all-ALT
pseudohaplotype paths in the genome and splice-aware transcriptome, with a target-decoy FDR ported
from Peptide-PRISM (`ecdf_fdr.R`).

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
mkdir -p logs
sbatch --array=1-N%4 \
  --export=ALL,MANIFEST=/path/to/samples.tsv,REF_FASTA=/path/to/reference.fasta,GTF=/path/to/annotation.gtf,OUT_ROOT=/path/to/results \
  experiments/proteogenomics/run.sbatch

kaleidoscope cohort-sankey \
  --runs /path/to/results \
  --out-html /path/to/results/cohort_sankey.html
```

## Per-sample outputs

| file | contents |
|---|---|
| `provenance.parquet` | one row per distinct target realization; `allele_path` distinguishes local reference vs variant-overlapping matches, and `segments` stores exact 0-based half-open genomic intervals (including splice junctions and zero-width insertion events); assignment-only AIRR rows use `locus_type=airr`, `allele_path=not_applicable`, `chrom=AIRR`, `segments=[]`, and sentinel coordinates; also includes `pattern`, `resolved_seq`, `Q_realization`, `accepted`, `category`, and variant support |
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

## Allele paths and coordinates

Kaleidoscope searches the unchanged reference and one sample all-ALT pseudohaplotype. This preserves
reference-allele peptides and identifies ALT-supported peptides without claiming that unphased nearby
variants occur on the same chromosome copy. `allele_path=alternate` means the matched codons overlap
a called variant; unchanged regions on the all-ALT source deduplicate with the reference path.

`segments` is the authoritative locus representation: a compact JSON list of
`{"chrom": ..., "start": ..., "end": ...}` intervals using 0-based, half-open coordinates. Spliced
hits retain one segment per exon, and inserted sequence is represented by a zero-width interval at
its reference event position. The scalar `chrom`, `start`, and `end` columns are a bounding summary
for simple consumers and must not be interpreted as one contiguous interval when `segments` has
multiple entries.

## FDR / decoy model (PRISM-matched)

Genomic decoys reverse (not reverse-complement) each complete reference or all-ALT chromosome path;
windowed workers search consistent slices of that full decoy, so results do not depend on window
size. Spliced transcript targets have separate reversed-transcript decoys. When `--ig-airr` is
supplied, productive IGH/IGK/IGL amino-acid records and their reversed sequences join the same
competitive PSM-level FDR. FDR is `ecdf_fdr.R` grouped by `(UniqueGenome, length)` with the
≥100-target/≥100-decoy rule and nearest-length fallback. **`min_len` defaults to 8** for prediction
filtering; translation and window overlap expand to the shortest and longest realizations permitted
by mass-equivalent substitutions. Isobaric matching collapses I/L and applies every generated
mass-equivalent 1↔2 and 2↔2 amino-acid substitution from standard residue masses.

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
