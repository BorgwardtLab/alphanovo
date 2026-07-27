# Kaleidoscope: personalized-genome proteogenomic mapping

Maps AlphaNovo peptide predictions from any sample type—including HLA immunopeptidomics, plasma, and
tissue proteomics—to exact per-sample genomic origins. It searches unchanged reference sequence,
local REF/ALT combinations, and splice-aware transcripts, with a target-decoy FDR ported from
Peptide-PRISM (`ecdf_fdr.R`).

Package: `kaleidoscope/`. CLI: `kaleidoscope run`.

## Relationship to Peptide-PRISM

Kaleidoscope is a reimplementation of the Peptide-PRISM workflow, not a wrapper or drop-in CLI
replacement. It retains the scientific core—personalized-genome peptide search, mass-equivalent
matching, local variant-DAG branching, and the CDS-anchored `ecdf_fdr.R` model—but makes every search
path and its provenance explicit.

| aspect | Peptide-PRISM workflow | Kaleidoscope |
|---|---|---|
| Execution | GEDI/Java Prism with a prebuilt Ensembl `.oml` genome index and `-var` overlay | Python package reading FASTA, GTF, and Mutect2 VCF inputs directly |
| Search space | Reference genome plus local REF/ALT branches in GEDI's indexed six-frame search | Reference genome plus bounded local REF/ALT branches in six-frame genome and splice-aware transcript searches |
| Variant scope | Small-variant VCF overlay | Sequence-resolved SNVs, MNVs, indels, and delins |
| Genotype model | Every record branches independently to REF and ALT | The same local REF/ALT branching; genotype and phase are intentionally ignored |
| FDR | CDS-anchored ECDF mixture model from `ecdf_fdr.R` | Python port of the same model; optional AIRR targets and reversed AIRR decoys join the shared null |
| AIRR | No integrated AIRR track in the tracked workflow | Optional productive IGH/IGK/IGL assignment searched with the genomic peptide patterns |
| Outputs | GEDI/Prism search outputs consumed by downstream workflow scripts | Full pre-FDR provenance, acceptance flags, candidate/category tables, and raw before/after counts |
| Plotting | Tracked workflow includes downstream figure generation | Mapping and counts only; downstream analysis owns plots |

Both systems preserve the unchanged reference and enumerate nearby REF/ALT combinations independently.
Kaleidoscope bounds each branch to the nucleotide span capable of producing one queried peptide,
then merges identical full peptide realizations with their exact variant and genomic provenance.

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
  --bag-min-seed 6 \
  --out-dir /path/to/results/sample
```

### Bag-search tuning

`--bag-min-seed` controls only the additional genome-order search for anchor-bag patterns. Every
length-valid de novo `Sequence` is always searched exactly, together with its generated
single-substitution mass-equivalent variants, even when its bag pattern has no anchor long enough
for genome-order expansion. Values below 3 are rejected. Use 3 for the broadest supported bag search;
the default 6 is the production setting.

When one `Pattern` is associated with multiple de novo sequences, Kaleidoscope searches all of them
and retains scores by `(Pattern, Sequence)`. `provenance.parquet` records both `query_sequence` and
`match_mode`: `resolved_sequence` for the always-on sequence path, `bag_resolved` for genome-order
bag verification, or `both` when both paths establish the same biological row.

Each run records the effective threshold and matcher counts in `mapping_summary.csv`. The versioned
`run_manifest.json` binds the input file identities, peptide-length bounds, and full search contract.

## Small-variant input contract

Kaleidoscope maps sequence-resolved small variants: single-base substitutions (SNVs), adjacent
multi-base substitutions of equal length (MNVs), inserted or deleted bases, and delins that replace
bases with a different-length sequence. Supply these through optional `--mutect2-vcf`; omitting the
option selects reference-only mapping. Symbolic alleles are not supported.

Prepare the VCF upstream so that:

- it is an uncompressed `.vcf` file; Kaleidoscope rejects `.vcf.gz` and gzip payloads;
- every desired germline or somatic call has the literal `FILTER` value `PASS`;
- each record has exactly one `ALT` allele; sample loci with two different ALT alleles, such as
  genotype `1/2`, are not supported;
- variants have been normalized;
- contig names and `REF` alleles match the supplied reference FASTA.

This does not require both chromosome copies to carry the variant. Kaleidoscope ignores VCF genotype
and phase: every nearby record branches independently to REF and ALT. Heterozygous (`0/1`) and
homozygous-alternate (`1/1`) calls are accepted but not distinguished.

## Cohort execution

For a SLURM cohort, create a tab-separated manifest with `sample`, `predictions`, `mutect2_vcf`,
and optional `ig_airr` columns, in that order. Use `-` for an omitted VCF or AIRR track, then submit
one array task per data row:

```bash
mkdir -p logs
sbatch --array=1-N%4 \
  --export=ALL,MANIFEST=/path/to/samples.tsv,REF_FASTA=/path/to/reference.fasta,GTF=/path/to/annotation.gtf,OUT_ROOT=/path/to/results \
  experiments/kaleidoscope/run.sbatch
```


## Per-sample outputs

| file | contents |
|---|---|
| `provenance.parquet` | every target mapping before FDR filtering, one row per distinct pattern × query sequence × realization × locus; `query_sequence` retains the source prediction and `match_mode` distinguishes `resolved_sequence`, `bag_resolved`, and `both`. `Q_realization` records the calibrated value and `accepted` identifies the post-FDR/score subset. `allele_path` distinguishes local reference vs variant-overlapping matches, and `segments` stores exact 0-based half-open genomic intervals (including splice junctions and zero-width insertion events). Assignment-only AIRR rows use `locus_type=airr`, `allele_path=not_applicable`, `chrom=AIRR`, `segments=[]`, and sentinel coordinates |
| `peptide_candidates.csv` | every length-valid normalized peptide with `n_spectra`, `max_score`, `mapped`, `accepted`, `min_q_realization`, and assigned `origin` |
| `mapping_summary.csv` | raw PSM, peptide, and realization counts before and after FDR control; applied `q_cutoff`, `min_score`, and `bag_min_seed`; and bag-search eligibility/result counts |
| `run_manifest.json` | versioned input file identities, peptide-length bounds, search semantics, effective `bag_min_seed`, and matcher summary counts |
| `category_summary.csv` | accepted realizations per locus × category × `variant_supported` |
| `category_split.csv` | accepted spectra and peptides per category, including strict and inclusive variant-supported counts |

## Cohort origin attribution

`cohort_attribution.py` reconstructs accepted, pattern-aware PSM attribution from each sample's
`provenance.parquet` and writes cohort-level tables without plotting:

```bash
uv run python experiments/kaleidoscope/cohort_attribution.py \
  --results-root /path/to/current_kaleidoscope_results \
  --manifest experiments/kaleidoscope/plasma_wgs_airr_manifest.tsv \
  --out-dir results/kaleidoscope_paired_attribution \
  --exclude-sample Ind4
```

The results root must come from the current schema-v2 CLI. Pre-cutover schema-v1 runs do not bind
their source inputs or peptide-length bounds and must be rerun before cohort attribution.

Attribution validates every manifest input against its completed run, requires identical reference,
annotation, length, bag-search, score, and FDR contracts, and rejects mixed AIRR coverage. Genomic
privacy calls require a Mutect2 input for every included sample; exclude reference-only samples.

`donor_origin_status.csv` contains accepted-spectrum counts by sample, selected origin, and status.
Genomic origins are public when no selected realization carries a variant, mixed when only some do,
and private when every selected realization carries a variant. IG privacy is cohort-relative:
an accepted IG peptide is private in exactly one included donor and shared in at least two.
`ig_peptide_prevalence.csv` records the donor count behind that classification, while
`attribution_manifest.json` records inputs, thresholds, included samples, definitions, and totals.
The tracked plasma and MPNST input manifests are `plasma_wgs_airr_manifest.tsv` and
`mpnst_manifest.tsv`, respectively.
The MPNST cohort requires `--exclude-sample D1 --exclude-sample D2` because those wells have no WGS.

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

Kaleidoscope searches unchanged reference sequence plus every locally reachable REF/ALT combination.
Variants branch only within the nucleotide span capable of producing one queried peptide; this
retains mixed paths such as REF/ALT and ALT/REF without constructing exponential whole-genome
haplotypes. `allele_path=alternate` means the matched codons overlap at least one called variant.
Unchanged local branches deduplicate with the full reference path.

`segments` is the authoritative locus representation: a compact JSON list of
`{"chrom": ..., "start": ..., "end": ...}` intervals using 0-based, half-open coordinates. Spliced
hits retain one segment per exon; inserted small-variant sequence is represented by a zero-width
interval at its reference event position. The scalar `chrom`, `start`, and `end` columns are a
bounding summary for simple consumers and must not be interpreted as one contiguous interval when
`segments` has multiple entries.

## FDR / decoy model (PRISM-matched)

Genomic decoys reverse (not reverse-complement) each complete reference path and each bounded local
small-variant path. Windowed workers search consistent slices of the full reference decoy, so
results do not depend on window size. Spliced transcript targets have separate
reversed-transcript decoys. When `--ig-airr` is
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
