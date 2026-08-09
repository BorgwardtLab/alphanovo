# Building the genomes for the Peptide-PRISM proteogenomic search

How the reference genome index and the personalized variant call sets used by this
pipeline were built: the choices we made, where every artifact lives, and the exact
commands to reproduce each one. This is the *genome construction* record; the
downstream search, FDR, and figure decisions live in
[`METHODS_DECISIONS.md`](./METHODS_DECISIONS.md).

Peptide-PRISM searches the **genome** in six reading frames and projects hits back
through the Ensembl annotation. Two kinds of "genome" therefore have to be built, plus
one thing that is not a genome at all:

1. one **reference genome index** (`h.ens110`), shared by every run;
2. one **personalized variant set** per sample/cohort, supplied via `-var`, which overlays
   that sample's SNVs/indels onto the reference during the search; and
3. for the plasma cohort, one **antibody repertoire** per donor, supplied via `-extra`.
   An antibody is the one protein a genome search cannot reach: V(D)J recombination and
   somatic hypermutation put it in the donor's B cells and nowhere in the reference.
   `-extra` takes a protein FASTA, searches it as a fourth track with its own reverse
   decoys, and labels hits `Extra`, which earns its own (length, Extra) FDR stratum.

## What gets built

| Artifact | Purpose | Script | Output path |
| --- | --- | --- | --- |
| `h.ens110` GEDI index | reference 6-frame genome + Ensembl annotation | `index_genome.sh` | `$PRISM_GENOME_DIR` (default `/fs/pool/pool-hartout/alphanovo/tools/genome/`) + `~/.gedi/genomic/h.ens110.oml` |
| A375 WES variant set | coding-only A375 personalization | `normalize_vcf.sh` | `<out>.vcf` (caller-chosen, under `figure_data`) |
| A375 WGS variant set | genome-wide A375 personalization | `normalize_wgs_vcf.sh` | `<out>.vcf` (caller-chosen, under `figure_data`) |
| Plasma P1044 WGS sets | per-donor personalization (paired cohort) | `normalize_plasma_wgs.sbatch` | `…/figure_data/peptide_prism/plasma_lab_wgs/sNN.normalized.vcf` |
| Plasma IG repertoires | per-donor antibody search track (`-extra`) | `airr_to_fasta.py` | `…/figure_data/peptide_prism/plasma_ig_fasta/Ind<n>.ig.fasta` |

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
from the Ensembl-110 FASTA. The normalizer filters those unsupported contigs before
decomposition and left-alignment, then publishes the output atomically. Outputs from the earlier
unfiltered normalization attempt are incomplete and must not be reused.

**Reproduce legacy Prism inputs** (SLURM array, one task per sample):
```bash
sbatch --array=0-17 normalize_plasma_wgs.sbatch
```

> Note (see `METHODS_DECISIONS.md` §"Plasma + WGS: PRISM is the wrong tool"): these paired
> sets were built and searched, but PRISM does not separate variant-supported peptides from
> de-novo 1-mismatches, so plasma personalized-variant recovery moved to the FASTA-based E6
> panel. The genome build itself is correct and reusable; the negative cross-check is retained.

## 5. Plasma IG repertoires (paired cohort, per donor)

**Source** — full-depth IgBLAST AIRR tables, one per BCR library:
`…/figure_data/plasma_bcr/igblast_fulldepth/sample_SNN/airr.tsv` (2.7–18.5 GB each).

**Decision — `Ind_n = sample_S<n>`, 1:1 by index.** The BCR libraries share one flowcell and
were demultiplexed by barcode, so nothing in the read headers names a donor; the pairing is
the convention inherited from the plasma BCR analysis, matching the WGS rule `Ind_i = s_i`.
All 18 donors have a repertoire, including Ind4, whose WGS `s04` is missing.

**Decision — productive IGH/IGK/IGL protein, stop-free, deduplicated.** A repertoire is mostly
clonal copies of the same protein and PRISM needs each distinct sequence only once; Ind8
collapses 1,047,486 rows to 779,799 kept to 180,493 distinct sequences. `X` is kept rather
than excised: PRISM matches exactly, so an ambiguous residue can only fail to match, whereas
deleting it would splice two unrelated stretches together and invent peptides that were never
sequenced. The per-donor `*.selection.json` records the disposition of every input row, and
the four exclusion counts plus `kept` must add up to `rows`.

**Decision — `Extra` sits between `OtherIntoIntron` and `Intronic`** in `PLASMA_IG_CAT`, which
is where PRISM's own `defaultCategories` puts it. A peptide that is genuinely coding is still
called `CDS`; a repertoire match outranks a coincidental hit in the far larger non-coding
search space. `-cat` is an ordered list and PRISM searches only what it names, so a category
string without `Extra` silently discards every IG hit.

**Reproduce**
```bash
uv run python experiments/peptide_prism/airr_to_fasta.py build-cohort \
  --igblast-dir /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/igblast_fulldepth \
  --out-dir /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/plasma_ig_fasta
uv run python experiments/peptide_prism/airr_to_fasta.py pair \
  --peaks-manifest "$PEAKS_DIR/plasma_lab/manifest.tsv" \
  --fasta-manifest "$IG_FASTA_DIR/ig_fasta_manifest.tsv" \
  --out "$IG_FASTA_DIR/manifest_ig.tsv"
MANIFEST=$IG_FASTA_DIR/manifest_ig.tsv PRISM_CAT="$PLASMA_IG_CAT" \
  sbatch --array=0-17 experiments/peptide_prism/run_prism_ig.sbatch
```

### Cross-checking the Extra FDR

PRISM controls `Extra` with reverse decoys, the same null it uses for the genome. Reversing
an antibody is a weak null: a repertoire is thousands of variations on a few dozen V and J
frameworks, and reversal destroys that shared framework, so a reversed antibody is easier to
tell from a real hit than a wrong repertoire match would be. Expect PRISM's `Extra` Q to be
anti-conservative and measure it:

```bash
uv run python experiments/peptide_prism/ig_permutation_null.py run \
  --pep <prism_out_ig>/<donor>....pep.csv.gz \
  --ig-fasta "$IG_FASTA_DIR/Ind<n>.ig.fasta" \
  --out "$TABLES_DIR/ig_permutation_null/Ind<n>.tsv"
```

Each replicate permutes the residues of every repertoire sequence, preserving that sequence's
length and composition, and counts how many of the same peptides still match. Framework
composition survives, so a peptide that matches only because it is built from the residues
antibodies are built from is counted as a null match. Peptides shorter than nine residues are
dropped: at length eight the plasma repertoire null already matches at around 0.68, so an
eight-mer carries no evidence of antibody origin.

### Cross-donor controls

The permutation null asks whether a sequence could be a chance arrangement of antibody
residues. It cannot ask whether the sequence says anything about *this donor*, because PRISM
found it by searching that donor's own repertoire — presence there is guaranteed by
construction. `ig_cohort.py` supplies the two controls that can:

```bash
uv run python experiments/peptide_prism/ig_cohort.py run \
  --manifest "$IG_FASTA_DIR/manifest_ig_mleb.tsv" --out-dir "$TABLES_DIR/ig_cohort_mleb"
```

- **Entrapment / prevalence.** Every donor's IG sequences are scanned against all eighteen
  repertoires. A sequence in many repertoires is shared germline framework and carries no
  donor information; one in a single repertoire is where a donor-specific claim can live.
- **Donor specificity.** Every donor's *whole de novo peptide list* — the PEAKS input, before
  any repertoire was consulted — is matched against all eighteen repertoires. If plasma
  carried donor-specific antibody, a donor's own repertoire would explain more of their
  peptides than a stranger's.

### What the 18-donor run produced (canonical `plasma_mleb` input, 2026-08-08)

| quantity | value |
|---|---|
| `Extra` target PSMs | 2,981 (127–224 per donor) |
| `Extra` decoy PSMs | 0 |
| distinct IG sequences, length ≥ 9 | 1,151 |
| peptides at PRISM `Q` ≤ 0.01, any category | **0** |
| accepted by the permutation null, `q` ≤ 0.01 | 1,151 |
| repertoire-private sequences | 19 (1.7%) |
| cohort foreign rate | 99.3% |
| own/foreign enrichment, median | 1.017 |
| singly-called private sequences matching their owner | 13/13 |

**PRISM's own FDR yields nothing here, and no threshold fixes it.** Cohort-wide the genome
search returns 22,361 target and 216 decoy PSMs, and only 2 of 324 donor-length strata reach
the ten decoys `nonparametric_fit.R` needs. The cause is combinatorial, not procedural: a
six-frame human genome offers about 6.2e9 amino-acid positions, so the chance occurrences of
a random k-mer, 6.2e9 x 20^-k, are 0.24 at length 8, 6e-4 at length 10 and 3e-5 at length 11.
Observed decoys track that prediction (119, 1 and 0). At length ten and above a genome match
is essentially never coincidental, so target-decoy competition has no null to estimate and
reports nothing — the same wall a from-scratch reimplementation hit from the other side.
**The relevant error at these lengths is de novo sequencing error, not database chance.**

**The `Extra` stratum draws zero reverse decoys in all 18 donors**, because reversing an
antibody destroys the shared V/J framework. Never quote a PRISM `Q` for an IG peptide.

**The permutation null accepts everything, and that is a weak result, not a strong one.** At
length 11 and above no shuffled repertoire ever reproduces a matched sequence, so `q` sits at
the rule-of-three floor. At length 9 it nearly saturates: 2,213 pooled null matches over
1,000 replicates put the worst `q` at 0.0093, inside a 0.01 cutoff by a hair. It establishes
only that a sequence is not a composition artifact.

**There is no cohort-level donor specificity.** A donor's peptides match their own repertoire
at the same rate as a stranger's (median enrichment 1.017; own beats every foreign in 5 of 18
donors; four donors fall below 1.0). Half the IG sequences (575/1,151) sit in all eighteen
repertoires. The bulk of this set is shared germline framework.

**The one positive result is small and specific.** Of the 19 repertoire-private sequences, 14
carry a de novo call and 13 of those were called only by the donor whose repertoire holds
them, none by a non-owner. Caller and owner are independent — the de novo list does not know
which repertoire was searched — so this is evidence rather than bookkeeping, at roughly
18^-13 under random assignment. The private sequences that *are* called by many donors
(`LVTVSSASTK` by all eighteen) are exactly the contaminants this test is meant to expose.

---

## Where the artifacts live

- **Reference index / FASTA / GEDI binaries:** `/fs/pool/pool-hartout/alphanovo/tools/`
  (`bin/`, `genome/`, `Rlib/`) + `~/.gedi/genomic/`. User scratch, outside the repo.
- **Downloaded + normalized VCFs:** under
  `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/` (shared, git-ignored).
- **Read-only inputs (never written):** MoCaSeq WES/WGS under `pool-mann-projects/MaxZ/`.
- **In the repo:** only these build scripts + this README + `METHODS_DECISIONS.md`. The genomes
  and VCFs are reproducible from the commands above, so they are not versioned.
