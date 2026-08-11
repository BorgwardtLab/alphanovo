# Build inputs for the Peptide-PRISM comparison

This directory records how the Peptide-PRISM reference index and personalized variant files were
built. It is a reproducibility record for the legacy comparison. The current proteogenomic mapper
is [Kaleidoscope](../kaleidoscope/README.md), which reads FASTA, GTF, and VCF files directly.

Peptide-PRISM searches a genome in all six reading frames rather than searching a fixed peptide
database. Each run needs:

1. one shared reference genome and annotation index, named `h.ens110`; and
2. optionally, one personalized VCF file whose variants are applied to that reference.

VCF is the standard text format for sequence variants. WES means whole-exome sequencing and WGS
means whole-genome sequencing.

## Outputs

| Output | Why it exists | Script | Location |
|---|---|---|---|
| `h.ens110` GEDI index | Shared GRCh38 sequence and Ensembl annotation | `index_genome.sh` | `$PRISM_GENOME_DIR` and `~/.gedi/genomic/h.ens110.oml` |
| A375 WES variants | Coding-focused A375 personalization | `normalize_vcf.sh` | Caller-chosen `*.vcf` under `figure_data` |
| A375 WGS variants | Genome-wide A375 personalization | `normalize_wgs_vcf.sh` | Caller-chosen `*.vcf` under `figure_data` |
| Plasma P1044 WGS variants | One personalized file per donor | `normalize_plasma_wgs.sbatch` | `…/figure_data/peptide_prism/plasma_lab_wgs/sNN.normalized.vcf` |

The generated index and VCF files are large. They live in shared scratch or ignored `figure_data`
directories, not in Git. The normalization scripts never write into the read-only source-data
directories.

## Required software

- GEDI and Peptide-PRISM built at `/fs/pool/pool-hartout/alphanovo/tools/bin`. Both indexing and
  searching use the `gedi` launcher in that directory.
- `bcftools` 1.23 and `samtools` 1.23. The normalization scripts load the matching cluster modules
  when the commands are not already on `PATH`.
- The AWS CLI for the one DepMap download:
  `/fs/pool/pool-hartout/.software/v2/2.18.3/bin/aws`.

Run the one-time Ensembl and DepMap downloads from a login node.

## 1. Build the shared reference index

The index uses Ensembl release 110 and the GRCh38.p14 primary assembly. Ensembl chromosome names,
such as `1` and `MT`, match the names used by PRISM and by this repository's coordinate mapper.
Pinning one release keeps every personalized search on the same coordinates.

`index_genome.sh` passes `-nostar -nobowtie -nokallisto`. PRISM needs the genome sequence and
annotation, but not the read-alignment indexes that GEDI can also build. Skipping those indexes
saves time and disk space.

The default locations are:

- index and reference FASTA: `/fs/pool/pool-hartout/alphanovo/tools/genome/`;
- reference FASTA: `homo_sapiens.110.fasta`; and
- GEDI registry entry: `~/.gedi/genomic/h.ens110.oml`.

The registry entry is what `gedi -e Prism -g h.ens110` resolves.

Build the index once on a login node:

```bash
./index_genome.sh
```

To use another output directory:

```bash
PRISM_GENOME_DIR=/path/to/genome ./index_genome.sh
```

## 2. Normalize every personalized VCF the same way

The following rules make each variant file compatible with the reference index:

- Keep the `.vcf` extension. PRISM chooses its parser from the extension; naming this file `.var`
  sends valid VCF records to the wrong parser.
- Split records that contain several alternate alleles with `bcftools norm -m-`.
- Left-align insertions and deletions against `homo_sapiens.110.fasta`. Left alignment gives the
  same repeated sequence change one consistent coordinate.
- Exclude records whose reference allele disagrees with the Ensembl FASTA. The scripts use
  `bcftools norm -c x` so one incompatible scaffold does not stop the entire build.
- Use Ensembl chromosome names such as `1` and `MT`. A source that uses UCSC names such as `chr1`
  and `chrM` must be renamed first.
- Reject malformed body rows with fewer than the eight required VCF columns. This guards against a
  rare `bcftools norm` output observed on chromosome X that crashes PRISM's parser.

At search time, check PRISM's `Read N variants!` log line. It confirms how many records PRISM
actually accepted.

## 3. A375 WES variants

Source, read only:

```text
/fs/pool/pool-mann-projects/MaxZ/WES/A375/results/Mutect2/A375.Tumor.Mutect2.vcf
```

This file already uses Ensembl chromosome names. `normalize_vcf.sh` keeps only records marked
`PASS`, then applies the shared normalization rules above. Use it for the conservative,
coding-focused A375 comparison.

```bash
module load bcftools/1.23  # Only when bcftools is not already on PATH.
./normalize_vcf.sh /path/under/figure_data/a375_wes.normalized.vcf
```

## 4. A375 WGS variants

A375 is Cellosaurus `CVCL_0132`, DepMap `ACH-000219`, and DepMap WGS sample `CDS-mnXp3k`. The
DepMap-Omics CCLE call set was chosen because it is an openly downloadable genome-wide A375 Mutect2
VCF. COSMIC requires registration and is exome-focused; Cell Model Passports provides WES rather
than WGS. Genome-wide calls are required to personalize intronic, intergenic, and UTR sequence.

Download the source once on a login node:

```bash
AWS_REGION=us-east-1 /fs/pool/pool-hartout/.software/v2/2.18.3/bin/aws s3 cp \
  --no-sign-request \
  s3://depmap-omics-ccle/data/wgs/vcf/CDS-mnXp3k.vcf.gz \
  /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/a375_depmap_wgs.vcf.gz
```

The compressed VCF is about 187 MB and contains 4,062,957 raw records. The matching raw WGS BAM is
also public but is about 102 GiB and is not needed for this build.

`normalize_wgs_vcf.sh` makes four source-specific changes:

1. Keep records marked `PASS` or `germline`. This is a tumour-only call set, so inherited variants
   are part of the cell line being personalized rather than contamination to remove.
2. Rename UCSC chromosomes to Ensembl names: `chr1` to `1`, `chrX` to `X`, and `chrM` to `MT`.
3. Keep the 25 primary chromosomes and drop alternate, random, and decoy scaffolds.
4. Apply the shared split, left-alignment, and reference-match checks.

The recorded normalization run produced 3,893,093 records with no reference-allele mismatch. PRISM
reported `Read 3,879,847 variants!` when it loaded the result.

```bash
./normalize_wgs_vcf.sh \
  /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/a375_depmap.normalized.vcf
```

Unless overridden, the script reads the downloaded DepMap VCF and the Ensembl 110 FASTA from the
locations listed above.

## 5. Plasma P1044 WGS variants

Each source is a tumour-only Mutect2 VCF:

```text
/fs/pool/pool-mann-projects/MaxZ/WGS/WGS_cohort/sNN/results/Mutect2/sNN.Tumor.Mutect2.vcf
```

Plasma donor `IndN` is paired with WGS sample `sNN` from the same person. `s04` is absent, so `Ind4`
uses the reference genome without a personalized VCF. `s19` exists but has no matching plasma
donor.

The source files already use Ensembl chromosome names. The script keeps `PASS` records, including
germline calls, removes chromosomes absent from the Ensembl 110 FASTA, normalizes the remaining
records, and publishes each output atomically. Earlier outputs made before unsupported chromosomes
were filtered are incomplete and must not be reused.

Build the 18 legacy PRISM inputs as a SLURM array:

```bash
sbatch --array=0-17 normalize_plasma_wgs.sbatch
```

These files were built and searched, but PRISM does not reliably distinguish a peptide supported by
a personalized variant from a de novo one-mismatch match. The plasma variant-recovery analysis was
therefore moved to a separate FASTA-based comparison. The normalized files remain useful as a
reproducible negative cross-check.

Kaleidoscope does not use these normalized copies. It reads the complete upstream Mutect2 VCFs and
performs its own reference-bound normalization.

## Artifact locations

- GEDI binaries, reference index, and FASTA:
  `/fs/pool/pool-hartout/alphanovo/tools/` and `~/.gedi/genomic/`.
- Downloaded and normalized VCFs:
  `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/`.
- Read-only WES and WGS inputs: `pool-mann-projects/MaxZ/`.
- Versioned files: the build and normalization scripts in this directory plus this README.
