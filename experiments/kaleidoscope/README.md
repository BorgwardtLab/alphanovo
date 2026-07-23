# Kaleidoscope: personalized-genome proteogenomic mapping

Maps AlphaNovo peptide predictions from any sample type—including HLA immunopeptidomics, plasma, and
tissue proteomics—to exact per-sample genomic origins. It searches both reference and all-ALT
pseudohaplotype paths in the genome and splice-aware transcriptome, with a target-decoy FDR ported
from Peptide-PRISM (`ecdf_fdr.R`).

Package: `kaleidoscope/`. CLI: `kaleidoscope run`.

## Relationship to Peptide-PRISM

Kaleidoscope is a reimplementation of the Peptide-PRISM workflow, not a wrapper or drop-in CLI
replacement. It retains the scientific core, i.e. personalized-genome peptide search, mass-equivalent
matching, and the CDS-anchored `ecdf_fdr.R` model, but makes the search and provenance explicit.

| aspect | Peptide-PRISM workflow | Kaleidoscope |
|---|---|---|
| Execution | GEDI/Java Prism with a prebuilt Ensembl `.oml` genome index and `-var` overlay | Python package reading FASTA, GTF, and VCF inputs directly |
| Search space | Reference genome plus ALT branches in GEDI's indexed six-frame search | Reference genome plus one deterministic all-ALT six-frame path and explicit spliced-transcript targets |
| Variant scope | Legacy production runs included small-variant and Manta VCF inputs | Prepared, sequence-resolved small variants only; Manta and symbolic/breakend SVs are out of scope |
| Genotype model | The variant DAG retains the reference path and branches through ALT alleles | Genotype is ignored; one reference path and one all-ALT pseudohaplotype are searched without haplotype enumeration |
| FDR | CDS-anchored ECDF mixture model from `ecdf_fdr.R` | Python port of the same model; optional AIRR targets and reversed AIRR decoys join the shared null |
| AIRR | No integrated AIRR track in the tracked workflow | Optional productive IGH/IGK/IGL assignment searched with the genomic peptide patterns |
| Outputs | GEDI/Prism search outputs consumed by downstream workflow scripts | Full pre-FDR provenance, acceptance flags, candidate/category tables, and raw before/after counts |
| Plotting | Tracked workflow includes downstream figure generation | Mapping and counts only; downstream analysis owns plots |

Both systems therefore continue searching the unchanged reference when variants are supplied. The
difference is variant-path representation: PRISM branches through its variant DAG, whereas
Kaleidoscope searches one reference path and one deterministic all-ALT path.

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

## Small-variant input contract

Kaleidoscope maps sequence-resolved small variants: single-base substitutions (SNVs), adjacent
multi-base substitutions of equal length (MNVs), inserted or deleted bases, and delins that replace
bases with a different-length sequence.
It does not ingest Manta or other structural-variant callsets. Symbolic SV alleles such as `<DEL>`,
`<DUP>`, and `<INS>`, plus breakend records, are out of scope and must not be supplied through
`--mutect2-vcf`.

Prepare the VCF upstream so that:

- it is an uncompressed `.vcf` file; Kaleidoscope rejects `.vcf.gz` and gzip payloads;
- every desired germline or somatic call has the literal `FILTER` value `PASS`;
- each record has exactly one `ALT` allele; sample loci with two different ALT alleles, such as
  genotype `1/2`, are not supported;
- variants have been normalized;
- contig names and `REF` alleles match the supplied reference FASTA.

This does not require both chromosome copies to carry the variant. Kaleidoscope ignores VCF genotype
and searches both the unchanged reference and one all-ALT pseudohaplotype, so heterozygous (`0/1`) and
homozygous-alternate (`1/1`) calls are accepted but not distinguished.

For a SLURM cohort, create a tab-separated manifest with `sample`, `predictions`, `mutect2_vcf`, and
optional `ig_airr` columns. Use `-` for a missing VCF or AIRR, then submit one array task per data row:

```bash
mkdir -p logs
sbatch --array=1-N%4 \
  --export=ALL,MANIFEST=/path/to/samples.tsv,REF_FASTA=/path/to/reference.fasta,GTF=/path/to/annotation.gtf,OUT_ROOT=/path/to/results \
  experiments/kaleidoscope/run.sbatch
```


## Per-sample outputs

| file | contents |
|---|---|
| `provenance.parquet` | every target mapping before FDR filtering, one row per distinct realization; `Q_realization` records the calibrated value and `accepted` identifies the post-FDR/score subset. `allele_path` distinguishes local reference vs variant-overlapping matches, and `segments` stores exact 0-based half-open genomic intervals (including splice junctions and zero-width insertion events). Assignment-only AIRR rows use `locus_type=airr`, `allele_path=not_applicable`, `chrom=AIRR`, `segments=[]`, and sentinel coordinates |
| `peptide_candidates.csv` | every length-valid normalized peptide with `n_spectra`, `max_score`, `mapped`, `accepted`, `min_q_realization`, and assigned `origin` |
| `mapping_summary.csv` | raw PSM, peptide, and realization counts before and after FDR control, with the applied `q_cutoff` and `min_score` |
| `category_summary.csv` | accepted realizations per locus × category × `variant_supported` |
| `category_split.csv` | accepted spectra and peptides per category, including strict and inclusive variant-supported counts |

## Raw counts before and after FDR

Kaleidoscope emits mapping data and counts only; plotting belongs in downstream analysis code.
`provenance.parquet` is the authoritative mapping table. It retains every target realization and marks
the post-control subset with `Q_realization` and `accepted`.

`mapping_summary.csv` reports the raw counts used to compare stages:

- input, length-valid, and score-passing PSMs;
- mapped PSMs and unique peptides before FDR;
- accepted PSMs and unique peptides after FDR;
- target-realization rows before and after FDR.

Counts are per sample. `q_cutoff` and `min_score` are included in every summary row so the controlled
subset remains interpretable without a figure.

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
