# Building the genomes for the Peptide-PRISM proteogenomic search

How the reference genome index and the personalized variant call sets used by this
pipeline were built: the choices we made, where every artifact lives, and the exact
commands to reproduce each one. This is the *genome construction* record; the
downstream search, FDR, and figure decisions live in
[`METHODS_DECISIONS.md`](./METHODS_DECISIONS.md).

Peptide-PRISM does not search a peptide database — it searches the **genome** in six
reading frames and projects hits back through the Ensembl annotation. So there are two
kinds of "genome" to build:

1. one **reference genome index** (`h.ens110`), shared by every run, and
2. one **personalized variant set** per sample/cohort, supplied to PRISM via `-var`, which
   overlays that sample's SNVs/indels onto the reference during the search.

## What gets built

| Artifact | Purpose | Script | Output path |
| --- | --- | --- | --- |
| `h.ens110` GEDI index | reference 6-frame genome + Ensembl annotation | `index_genome.sh` | `$PRISM_GENOME_DIR` (default `/fs/pool/pool-hartout/alphanovo/tools/genome/`) + `~/.gedi/genomic/h.ens110.oml` |
| A375 WES variant set | coding-only A375 personalization | `normalize_vcf.sh` | `<out>.vcf` (caller-chosen, under `figure_data`) |
| A375 WGS variant set | genome-wide A375 personalization | `normalize_wgs_vcf.sh` | `<out>.vcf` (caller-chosen, under `figure_data`) |
| Plasma P1044 WGS sets | per-donor personalization (paired cohort) | `normalize_plasma_wgs.sbatch` | `…/figure_data/peptide_prism/plasma_lab_wgs/sNN.normalized.vcf` |

All build outputs are large and live in **scratch / ignored `figure_data`** areas, never
in the repo and never written into the read-only `pool-mann-projects` inputs.

## Prerequisites

- **GEDI / Peptide-PRISM** built from source at `/fs/pool/pool-hartout/alphanovo/tools/bin`
  (`gedi` launcher + `gedi.jar`). The index and search both go through this launcher.
- **bcftools 1.23** and **samtools 1.23** for VCF normalization (login node, or as SLURM
  modules — the normalize scripts `module load` them when not already on `PATH`).
- **aws CLI** for the DepMap download only: `/fs/pool/pool-hartout/.software/v2/2.18.3/bin/aws`,
  with `AWS_REGION=us-east-1`.
- Compute nodes have **no internet**: the index download and the DepMap pull must run on a
  **login node**.

---

## 1. Reference genome index `h.ens110`

**Decision — Ensembl release 110, GRCh38.p14 primary assembly.** Ensembl (not UCSC/GENCODE)
because PRISM's annotation model and the `feat/dna_mapping` mapper both key off Ensembl
contig names (`1`, `MT`), and pinning a single release makes every personalized run and the
parallel mapper directly comparable. The named index is `h.ens110`.

**Decision — genome-only index, no aligner indices.** `index_genome.sh` passes
`-nostar -nobowtie -nokallisto`: PRISM needs the genome sequence + annotation OML, not the
read-aligner indices GEDI can also build, so we skip them (faster, far less disk).

**Paths**
- Index + reference FASTA: `$PRISM_GENOME_DIR` (default `/fs/pool/pool-hartout/alphanovo/tools/genome/`).
  The primary-assembly FASTA GEDI downloads is `homo_sapiens.110.fasta` — this is the
  `-f`/`REF` FASTA every normalize script left-aligns against.
- Index registry entry: `~/.gedi/genomic/h.ens110.oml` (this is what `gedi -e Prism -g h.ens110` resolves).

**Reproduce** (login node, one time; downloads genome + annotation from Ensembl):
```bash
./index_genome.sh
# or with a different output dir:
PRISM_GENOME_DIR=/path/to/genome ./index_genome.sh
```

---

## Shared normalization decisions

Every personalized set is normalized for PRISM `-var` the same way, with these constraints:

- **`.vcf` extension is mandatory.** PRISM's `-var` dispatches on extension; a `.var` file is
  sent to a parser that throws on VCF lines. Keep the output named `*.vcf`.
- **Decompose + left-align:** `bcftools norm -m-` splits multiallelic sites; left-alignment is
  against the Ensembl-110 primary FASTA so indel representation matches the index.
- **Drop REF-mismatch records** with `bcftools norm -c x` (exclude) rather than failing the
  whole file, so patch-scaffold or assembly-discordant records are skipped cleanly. QC the
  `Read N variants!` line in the PRISM log at run time.
- **Contig naming must be Ensembl-style** (`1`, `MT`). Sources already in Ensembl style
  (MoCaSeq WES/WGS) need no renaming; the UCSC-style DepMap WGS does (see §3).
- **Malformed-record guard:** `bcftools norm` can rarely emit a `<8`-column body line
  (observed on chrX) that crashes PRISM's `-var` parser; the plasma script filters with
  `awk -F'\t' '/^#/ || NF >= 8'`.

---

## 2. A375 WES variant set (coding-only personalization)

**Source** — MoCaSeq tumour-only Mutect2 call set already on the cluster:
`/fs/pool/pool-mann-projects/MaxZ/WES/A375/results/Mutect2/A375.Tumor.Mutect2.vcf` (read-only).

**Decision — `PASS`-only.** This is the conservative coding-only personalization; contigs are
already Ensembl-style so no renaming. Used when genome-wide personalization is not required.

**Reproduce**
```bash
module load bcftools/1.23     # if not already on PATH
./normalize_vcf.sh /path/under/figure_data/a375_wes.normalized.vcf
```

## 3. A375 WGS variant set (genome-wide personalization)

**Decision — DepMap-Omics CCLE, not COSMIC or Cell Model Passports.** A375 = Cellosaurus
`CVCL_0132` / DepMap `ACH-000219` / WGS sample `CDS-mnXp3k`. DepMap's genome-wide hg38
Mutect2 VCF is the **only openly downloadable, genome-wide** A375 call set (anonymous, no
registration); COSMIC is exome-only and gated, Cell Model Passports is WES-only. Genome-wide
calls are what make non-coding (intronic/intergenic/UTR) personalization possible.

**Download** (login node; manual one-off, not scripted):
```bash
AWS_REGION=us-east-1 /fs/pool/pool-hartout/.software/v2/2.18.3/bin/aws s3 cp \
  --no-sign-request \
  s3://depmap-omics-ccle/data/wgs/vcf/CDS-mnXp3k.vcf.gz \
  /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/a375_depmap_wgs.vcf.gz
```
(≈187 MB, 4,062,957 raw variants. The matching raw WGS BAM, ≈102 GiB, is also open if ever needed.)

**Normalization decisions** (`normalize_wgs_vcf.sh`) — the DepMap VCF needs more work than the
MoCaSeq sets because it is UCSC-style and tumour-only:
1. **Keep `FILTER ∈ {PASS, germline}`.** The germline records are the variants the A375 genome
   actually carries (inherited germline + high-confidence acquired somatic); artefact/PoN flags
   are dropped. A tumour-only call set folds germline into the output, and for *personalization*
   that germline is signal, not noise.
2. **Rename UCSC → Ensembl contigs** (`chr1`→`1` … `chrX`→`X`, `chrM`→`MT`).
3. **Restrict to the 25 primary contigs**, dropping alt/random/decoy scaffolds.
4. **Decompose + left-align** against `homo_sapiens.110.fasta`, `-c x` to drop REF-mismatch.

Result on the committed run: **3,893,093** normalized records, **0** REF-mismatch (hg38 REF
agrees with GRCh38/Ensembl-110); PRISM reported `Read 3,879,847 variants!`.

**Reproduce**
```bash
# defaults: SRC=…/figure_data/peptide_prism/a375_depmap_wgs.vcf.gz, REF=…/homo_sapiens.110.fasta
./normalize_wgs_vcf.sh /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/a375_depmap.normalized.vcf
```

## 4. Plasma P1044 WGS sets (paired cohort, per donor)

**Source** — P1044 MoCaSeq tumour-only Mutect2 VCFs, one per sample:
`/fs/pool/pool-mann-projects/MaxZ/WGS/WGS_cohort/sNN/results/Mutect2/sNN.Tumor.Mutect2.vcf`.

**Decision — `Ind_i = s_i`, 1:1 by identity** (cohort-pairing default). Each plasma Lab_cohort
donor `Ind_i` and WGS sample `s_i` are the same individual, so each donor is personalized with
**their own** VCF. `s04` is absent (Ind4 → reference-only); `s19` has no plasma.

**Decision — `PASS`, germline-inclusive.** Contigs are Ensembl-style, including scaffolds absent
from the Ensembl-110 FASTA. The legacy Prism normalizer filters those unsupported contigs before
decomposition and left-alignment, then publishes the output atomically. Outputs from the earlier
unfiltered normalization attempt are incomplete and must not be reused. Kaleidoscope reads the
complete upstream Mutect2 VCFs directly and performs its own reference-bound normalization.

**Reproduce legacy Prism inputs** (SLURM array, one task per sample):
```bash
sbatch --array=0-17 normalize_plasma_wgs.sbatch
```

> Note (see `METHODS_DECISIONS.md` §"Plasma + WGS: PRISM is the wrong tool"): these paired
> sets were built and searched, but PRISM does not separate variant-supported peptides from
> de-novo 1-mismatches, so plasma personalized-variant recovery moved to the FASTA-based E6
> panel. The genome build itself is correct and reusable; the negative cross-check is retained.

---

## Where the artifacts live

- **Reference index / FASTA / GEDI binaries:** `/fs/pool/pool-hartout/alphanovo/tools/`
  (`bin/`, `genome/`, `Rlib/`) + `~/.gedi/genomic/`. User scratch, outside the repo.
- **Downloaded + normalized VCFs:** under
  `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/` (shared, git-ignored).
- **Read-only inputs (never written):** MoCaSeq WES/WGS under `pool-mann-projects/MaxZ/`.
- **In the repo:** only these build scripts + this README + `METHODS_DECISIONS.md`. The genomes
  and VCFs are reproducible from the commands above, so they are not versioned.
