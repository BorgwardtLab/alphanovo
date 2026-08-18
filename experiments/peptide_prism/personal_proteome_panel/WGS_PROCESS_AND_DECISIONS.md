# Personal proteome panel for the P1044 WGS cohort — process & decisions

A complete, technically detailed record of how we built variant (mutated‑peptide)
protein FASTA databases for an ~18‑patient tumour whole‑genome cohort, the
problems we hit, and every non‑obvious decision. Written for an ML / mass‑spec
reader, so genomics‑specific terms are explained inline the first time they
appear and again in the **Glossary** at the end.

---

## 0. TL;DR

We took the somatic mutation calls (DNA variants) of an 18‑patient tumour cohort
that had been whole‑genome sequenced, and turned them into **protein FASTA
databases of the mutated peptide sequences** — the kind of database you would
append to a canonical proteome and hand to DIA‑NN / Spectronaut / MaxQuant for a
**proteogenomic** search (looking for peptides that carry the patient's amino‑acid
changes).

The lab had *never* generated these for this cohort because an upstream
annotation step had silently failed. We found the root cause (a stale,
build‑time‑baked interpreter path inside a bioinformatics tool, broken by a
filesystem remount), fixed it, faithfully reproduced the lab's own
mutation→FASTA generator, and added two things the lab pipeline doesn't do
automatically: a **germline filter** (to approximate a "somatic‑only" set) and
**ready‑to‑search concatenated databases** (canonical proteome + variants).

**Final deliverables** live at `/fs/pool/pool-mann-borgwardt/alphanovo/wgs`
(readable only by `hartout` and `lebedev`):

| File / dir | What it is | Count |
|---|---|---|
| `fasta/sNN_mutated_peptide_sequences.fasta` (×18) | all variant peptides, per patient | ~1.2–1.4k seqs each |
| `fasta/sNN_mutated_peptide_sequences.somatic.fasta` (×18) | germline‑filtered ("somatic") per patient | ~100–200 seqs each |
| `cohort_mutated_peptide_sequences.fasta` | all variants, merged + deduplicated | **3,976** |
| `cohort_mutated_peptide_sequences.somatic.fasta` | germline‑filtered, merged | **633** |
| `search_db/sNN_search_db.fasta` (×18) | canonical UniProt proteome + that patient's variants | ~206k each |
| `cohort_search_db.fasta` | canonical proteome + all cohort variants | **208,970** |
| `maf/sNN.Tumor.Mutect2.vep.maf` (×18) | the annotated variant tables (intermediate) | ~509k rows each |

Scripts live in the git worktree at
`experiments/peptide_prism/personal_proteome_panel/`. The MS (proteomics raw‑data) hunt for these
patients is documented in §8 — **no confident match was found.**

---

## 1. Background: what the cohort is and where it came from

- **Cohort:** sequencing project **P1044**, submitted by **Lukas Henneberg**.
  19 human tumour samples, labelled `s01`…`s19`. `s04` is missing from all
  downstream results (its analysis job hit the cluster wall‑time limit), so we
  worked with the **18 completed samples**.
- **Assay:** **WGS** = whole‑genome sequencing (the entire genome is sequenced,
  vs **WES** = whole‑*exome* sequencing, only the ~2% that codes for protein).
- **Mode:** **tumour‑only.** Normally cancer DNA analysis sequences *two* samples
  per patient — the tumour and a matched normal (e.g. blood) — and calls a
  mutation "somatic" only if it's in the tumour but **not** the normal. Here
  there is no matched normal, so the variant caller cannot subtract the
  patient's inherited (germline) variation. **Consequence:** the raw call set is
  dominated by germline variants, not true somatic mutations. This matters a lot
  later (§6.4).
- **Pipeline that produced the DNA calls:** **MoCaSeq** (Rad lab, TU Munich; *Nat
  Protoc* 2021) — an end‑to‑end cancer‑genome pipeline: read trimming →
  alignment to the reference genome with **BWA‑MEM** → duplicate marking →
  **BQSR** (base‑quality recalibration) → variant calling. It produced, per
  sample, **VCF** files (Variant Call Format — a tab‑delimited text file, one row
  per DNA difference from the reference). The somatic single‑nucleotide / small‑
  indel calls come from **GATK Mutect2**; structural variants from **Manta**;
  microsatellite instability from **msisensor**.
- **Reference genome:** **GRCh38.p14** (the human reference assembly). All
  coordinates and variant positions are relative to this.

> **Why an MS lab cares.** A patient's tumour expresses proteins that differ from
> the canonical human proteome wherever the DNA carries a coding mutation. A
> standard UniProt search will never identify those variant peptides because the
> mutated sequence isn't in the database. **Proteogenomics** appends the
> patient's predicted variant protein sequences to the search database so the
> search engine *can* match them — enabling detection of mutated peptides and
> candidate neoantigens.

---

## 2. The goal and the starting state

**Goal:** produce, for this cohort, the same kind of variant‑peptide FASTA that
the lab already makes for its cell lines and other cohorts — files named
`*_mutated_peptide_sequences.fasta`.

**What existed when we started (all under the read‑only `pool-mann-projects`):**

- The DNA results: `MaxZ/WGS/WGS_cohort/sNN/results/Mutect2/sNN.Tumor.Mutect2.vcf`
  (~509,000 variant rows per sample).
- The lab's generator script, `vcf_to_fasta.py`, bundled in the MoCaSeq
  repository.
- Precedent outputs for *other* projects (cell lines, the "ALPS" cohort) showing
  the exact target header format.

**What did *not* exist:** any FASTA for this cohort. The cohort directory
contained zero `.fasta` files of any kind. So the variant→protein step had
simply never been run here.

---

## 3. The core problem: a silently failed annotation step

The lab's `vcf_to_fasta.py` does **not** read the raw VCF. It reads a **MAF**.

> **MAF — terminology trap.** In genomics "MAF" overloads to three things:
> (1) **Mutation Annotation Format** — a TSV variant table, the output of the
> tool `vcf2maf`; (2) **minor allele frequency**; (3) informally "mutant allele
> fraction". **Here, MAF = Mutation Annotation Format, the file.** It is a VCF
> that has been *annotated* (gene name, the protein consequence of each variant,
> cross‑references to protein databases) and flattened to one chosen transcript
> per variant.

The annotation is done by **VEP** (Ensembl's **Variant Effect Predictor** — it
takes a genomic position + base change and tells you which gene/transcript it
hits and what it does to the protein, e.g. "missense, p.Asp850Glu"). `vcf2maf`
is a wrapper that runs VEP and writes the MAF.

**For this cohort, every sample's MAF was missing** — the VEP step's output file
was 0 bytes. So `vcf_to_fasta.py` had no input and was never run. The same step
*had* succeeded for the lab's cell lines in 2024–2025.

### 3.1 Root cause (a genuinely non‑obvious bug)

`vcf2maf` is a Perl program. To launch VEP it builds a command string starting
with the path to the Perl interpreter, which it reads from
`$Config{perlpath}` — a value **baked into the Perl binary at the time Perl was
compiled**. For this conda‑installed Perl, that baked path pointed at
`/fs/gpfs41/lv03/.../pool-mann-projects/.../bin/perl`.

The catch: `pool-mann-projects` actually lives on mount **lv12**, not **lv03**.
The cluster's GPFS symlinks were **recreated in June 2025**, after which the
lv03 path no longer resolved. The cell lines were processed *before* that change
(so the baked path was valid then and the step worked); this cohort was
processed *after* (so VEP launched with a non‑existent interpreter path and died
instantly, leaving a 0‑byte file). That timing is exactly why the cohort had no
FASTA while older projects did.

**Fix:** a one‑line patched copy, `vcf2maf_fixed.pl`, replacing
`my $perl_bin = $Config{perlpath};` with `my $perl_bin = $^X;` — `$^X` is the
*actually running* interpreter, which resolves correctly. We verified
`$Config{perlpath}` (lv03, non‑existent) vs `$^X` (lv12, valid) before patching.

---

## 4. The pipeline we built

Three stages. Read‑only inputs from `pool-mann-projects`; all writes to our own
space.

```
                pool-mann-projects (READ ONLY)
                ┌───────────────────────────────────────────┐
                │ sNN.Tumor.Mutect2.vcf  (509k variant rows) │
                │ VEP 96 offline cache, GRCh38.p14 genome    │
                │ UniProt proteome + fasta_headers.txt       │
                └───────────────────────────────────────────┘
   Stage 1 (SLURM array, 18×)            │ vcf2maf_fixed.pl + VEP (offline)
   VEP annotate → MAF                    ▼
                              sNN.Tumor.Mutect2.vep.maf  (annotated table)
   Stage 2 (SLURM, serial)              │ vcf_to_fasta.py  (+ NCBI fetch, cached)
   MAF → mutated protein FASTA          ▼
                              sNN_mutated_peptide_sequences.fasta  (+ merged cohort)
   Stage 3 (SLURM, serial)              │ germline filter + concatenation
   somatic subset + search DBs          ▼
                              *.somatic.fasta, sNN_search_db.fasta, cohort_search_db.fasta
```

### 4.1 Stage 1 — VEP annotation → MAF  (`run_vep_maf.slurm`)

Per sample, re‑run exactly MoCaSeq's own VEP/vcf2maf command (extracted from its
`SNV_RunVEP.sh`) using the **patched** vcf2maf:

- VEP runs **`--offline`** against a **local cache** (`VEP/homo_sapiens/96_GRCh38`).
  A VEP "cache" is a pre‑downloaded copy of all gene/transcript models for a
  genome build, so annotation needs no internet — safe on compute nodes.
- Cache **version 96** ⇒ Ensembl release 96 transcript definitions. (The original
  SnpEff table in the cohort used Ensembl 86; we standardised on the VEP path
  because that is what the lab generator consumes.)
- The MAF carries the columns the generator needs: `Hugo_Symbol` (gene),
  `Consequence` (e.g. `missense_variant`), `HGVSc` / `HGVSp` / `HGVSp_Short`
  (the change written in **HGVS** notation — the standard variant nomenclature:
  `c.` = change at the coding‑DNA level, e.g. `c.2548G>A`; `p.` = the resulting
  protein change, e.g. `p.Asp850Glu` or short `D850E`), and cross‑references
  `RefSeq`, `SWISSPROT`, `TREMBL`.

**Smoke‑tested first** on a 3,000‑variant subset before fanning out to all 18 —
confirmed the MAF populated correctly and the patched Perl path worked.

Cluster: SLURM **array job** (one task per sample) on partition `p.hpcl94c`
(2 nodes × 384 cores), 16 cores / 64 GB each, `--vep-forks 16`. ~10 min/sample,
all 18 in parallel.

> **A note on scale.** Each VCF has ~509k rows. In tumour‑only mode the *vast
> majority* are germline; only ~1,500 hit a coding region and change an amino
> acid. VEP annotates them all; the generator filters down later.

### 4.2 Stage 2 — MAF → mutated‑protein FASTA  (`vcf_to_fasta.py`)

This is a **faithful** reimplementation of the lab's `vcf_to_fasta.py`, with only
the minimal changes needed to run correctly today. What it does, per gene:

1. **Filter** the MAF to variants that change a protein: drop intronic, UTR,
   synonymous, splice, intergenic, etc. (keeps missense, in‑frame indels,
   frameshift, stop‑gain). (Terms in Glossary.)
2. Take the variant's **RefSeq transcript ID** (e.g. `NM_001318976.1` — a stable
   identifier for a specific messenger‑RNA model in NCBI's RefSeq database).
3. **Fetch that transcript's record from NCBI** (via **Entrez**, NCBI's query
   API) to get its **CDS** — the *coding sequence*, the exact stretch of nucleotides
   that gets translated into protein.
4. **Apply the DNA change** to the CDS at the position given by the `HGVSc`
   string, then **translate** to protein. So an `A>G` at coding position 2548
   becomes the corresponding amino‑acid substitution after translation — this
   reconstructs the mutated protein from first principles, not from a lookup.
5. **Build a UniProt‑style header** by matching the gene/accession against the
   lab's `fasta_headers.txt` (a dump of UniProt FASTA headers). Output header
   looks like: `>sp|A8K2U0_D850E|A2ML1_HUMAN Alpha-2-macroglobulin-like protein 1
   p.Asp850Glu OS=Homo sapiens OX=9606 GN=A2ML1 PE=1 SV=3`. The accession carries
   the mutation tag (`A8K2U0_D850E`) so each variant peptide is uniquely
   identifiable in search results.

> **sp vs tr** in UniProt headers: `sp|` = **Swiss‑Prot** (manually reviewed
> entries); `tr|` = **TrEMBL** (automatically annotated, unreviewed). The
> generator prefers the Swiss‑Prot accession, falling back to TrEMBL.

**The three faithful‑reproduction fixes (and why):**

| Fix | Why |
|---|---|
| Skip the leading `#version` comment line of the MAF | `vcf2maf` writes it; pandas would otherwise misparse the header. |
| Strip the leading `>` when composing the header | The current `fasta_headers.txt` entries include `>`; the original code would emit a malformed `>>`. We match the lab's deployed single‑`>` format byte‑for‑byte. |
| Port `create_mutation()` from Biopython `MutableSeq` ops to plain `str` ops | Same indexing/logic, but independent of Biopython version (we ran under Biopython 1.86; the lab used an older one). |

**Validation:** we confirmed the reconstructed proteins carry the mutation at the
correct residue (e.g. `T680I` → position 680 is `I`; `S92T` → position 92 is `T`).

**Two engineering additions (don't change the output, just make it runnable/fast):**

- **GenBank cache.** The NCBI fetch is the only step needing the internet. We
  cache each transcript record to disk keyed by ID, shared across all 18 samples,
  so each transcript is fetched **once** for the whole cohort (the same genes
  recur across patients). This also makes reruns instant.
- **Polite, batched fetching.** Transcripts are fetched 100 per request with a
  ≤3 requests/sec throttle (NCBI's anonymous‑use limit). Total for the whole
  cohort is only a few dozen requests.

**Environment quirk worth recording:** the genomics conda environment
(`genomeseq`) is **Python 2** with no Biopython, so it can't run this Python‑3
script. We run the FASTA stage in a throwaway **uv** environment
(`uv run --no-project --with biopython --with pandas`), which materialises
Python 3.13 + Biopython on the fly without touching the project's dependencies.

Cluster: this stage *can* run on a login node, but since **compute nodes here
have internet**, we run it as a SLURM job on `p.hpcl94c`
(`run_fasta_stage.slurm`). It is **serial** over the 18 samples on purpose — the
shared cache must be filled race‑free, and the fetch is fast, so parallelism
would add cache‑corruption risk for no real speedup.

### 4.3 Stage 3 — somatic subset + search databases  (`run_postprocess.slurm`)

Two post‑processing products:

**(A) "Somatic‑only" FASTAs via a population‑frequency germline filter.** Because
this is tumour‑only data (§1), the all‑variant FASTA is mostly germline. To
approximate the somatic subset we drop variants that are **common in the general
population** — a variant present in healthy reference populations is inherited,
not a tumour mutation. The MAF carries population **allele frequencies** from
**gnomAD**, **1000 Genomes**, and **ESP** (large reference cohorts of human
variation). We drop any variant whose max population frequency exceeds **0.1 %
(0.001)** — the standard tumour‑only cutoff.

> **Why population‑frequency and not "recurrence across our 18 patients"?** A
> tempting heuristic is "if a variant appears in many of our patients it's
> probably germline." But real cancer **driver hotspots** (e.g. a recurrent TP53
> or KRAS mutation) *also* recur across patients — recurrence filtering would
> delete exactly the mutations you most want to keep. Population frequency
> distinguishes "common in everyone" (germline) from "recurrent in tumours"
> (somatic) and preserves hotspots. This was an explicit decision.

Effect: per sample the FASTA shrinks from ~1,300 to ~130 sequences; cohort‑merged
from 3,976 → **633**. That ~10× drop is consistent with most calls being germline,
as expected for tumour‑only.

**(B) Concatenated search databases.** For direct use in an MS search we
concatenate the **canonical human UniProt proteome** (`uniprotkb_human_…
2025_05_13.fasta`, 204,994 entries — the same one the lab's `fasta_headers.txt`
derives from) with the variant peptides:

- `search_db/sNN_search_db.fasta` — canonical + that patient's variants (for a
  per‑patient search, which keeps the database small and controls false‑discovery
  rate).
- `cohort_search_db.fasta` — canonical + all cohort variants (208,970 entries).

We used the **all‑variant** set (not somatic‑only) for the search DBs, because a
*personalised proteome* legitimately includes the patient's germline variant
peptides too — they are real peptides present in that person and including them
improves identification. (A somatic‑only search DB is trivial to make from the
`.somatic.fasta` files if you want a neoantigen‑focused search instead.)

Merging deduplicates identical (header, sequence) pairs and annotates each with
`n_samples=` — how many of the 18 patients carry it.

---

## 5. Decision log (the "why", condensed)

| Decision | Choice | Rationale |
|---|---|---|
| Reproduce the lab method vs. invent our own | **Reproduce** `vcf_to_fasta.py` faithfully | Output must be drop‑in comparable to the lab's cell‑line/ALPS FASTAs. |
| Re‑run the failed VEP vs. work from the surviving SnpEff table | **Re‑run VEP** | The generator consumes a VEP MAF (with Swiss‑Prot/RefSeq/HGVSp columns); the SnpEff table lacks them. The VEP cache was available locally, so re‑running was clean. |
| Germline removal method | **Population allele frequency ≤ 0.1 %** | Standard; preserves recurrent somatic hotspots (recurrence filtering would not). |
| Search‑DB variant content | **All variants** (germline + somatic) | A personalised proteome includes germline variant peptides; maximises peptide IDs. Somatic‑only variant available separately. |
| Search‑DB granularity | **Per‑sample and cohort‑merged** | Per‑sample controls search space / FDR; merged is convenient for cohort‑wide work. |
| Where the NCBI fetch runs | **Compute node** (then login fallback exists) | Confirmed compute nodes have internet here; a connectivity check fails fast otherwise. |
| Parallelism of the fetch stage | **Serial** over samples | Shared on‑disk cache; serial = race‑free; fetch is fast anyway. |

---

## 6. Caveats & limitations (read before using the data)

1. **Tumour‑only ⇒ germline contamination.** The all‑variant FASTAs are dominated
   by inherited variants. Use the `.somatic.*` files (or the per‑variant
   `n_samples` annotation) if you specifically want somatic peptides.
2. **gnomAD was empty in the VEP 96 cache.** The germline filter therefore relies
   on **1000 Genomes continental frequencies** (well populated, ~80 % of variants)
   plus ESP. gnomAD is larger and more sensitive, so some population variants that
   are under‑represented in 1000 Genomes can slip through the filter. Concrete
   example we found: `A2ML1 p.Asp850Glu` appears in **17 of 18** patients yet
   passes the 0.1 % filter — an implausible somatic pattern, almost certainly a
   germline/alignment artefact missed because gnomAD wasn't consulted. If you want
   a cleaner somatic set, layering a recurrence cap **on top of** the population
   filter (not instead of it) would remove such artefacts — easy to add.
3. **One transcript per variant.** vcf2maf picks a single representative
   transcript per variant (canonical‑preferring). Alternative‑isoform peptides
   are not enumerated.
4. **Frameshift translation is approximate at the tail.** For frameshift/indel
   variants the generator translates the altered reading frame to the next stop;
   a few sequences are not a clean multiple of three and Biopython warns, exactly
   as in the lab's original. This is faithful to the lab method, not a new bug.
5. **Reference/version mix.** DNA calls were made against GRCh38.p14; VEP
   annotation used Ensembl 96; protein sequences are reconstructed from RefSeq
   transcripts fetched from NCBI and headed with UniProt accessions. This is the
   lab's own scheme; just be aware coordinates cross three naming systems
   (RefSeq / Ensembl / UniProt).

---

## 7. How to reproduce

All scripts: `experiments/peptide_prism/personal_proteome_panel/`.

```bash
OUT=/fs/pool/pool-hartout/alphanovo/wgs   # working location during a run
# manifest of the 18 completed samples lives at $OUT/samples.txt

# Stage 1 — VEP → MAF (18-task array, offline, compute nodes)
sbatch run_vep_maf.slurm

# Stage 2 — MAF → FASTA + merged cohort (needs internet for NCBI)
sbatch --dependency=afterany:<stage1_jobid> run_fasta_stage.slurm

# Stage 3 — somatic filter + concatenated search DBs (offline)
sbatch --dependency=afterany:<stage2_jobid> run_postprocess.slurm
```

The pipeline writes to `pool-hartout/alphanovo/wgs`; the **final deliverables
were then relocated** to `pool-mann-borgwardt/alphanovo/wgs` and access‑restricted
(see §9). Re‑running regenerates everything from the read‑only inputs.

Key knobs: germline cutoff `AF=0.001` and the canonical proteome `CANON=…` in
`run_postprocess.slurm`; NCBI email / optional API key via `--email` /
`NCBI_API_KEY` in `vcf_to_fasta.py`.

---

## 8. The matching MS (proteomics) data — search and result

Separately, we searched `pool-mann-projects` for the **mass‑spec data of these
same patients** (to enable an actual proteogenomic search). Method: a read‑only
multi‑agent sweep — parallel searches by project folder, by sample‑sheet content,
by clinical‑project, and by proteogenomic config — followed by a skeptical
verification pass on each candidate.

**Result: no proteomics dataset could be confidently linked to the 18 WGS
patients.** Reasons:

- The WGS samples carry only generic IDs `s01`…`s19`; **no sample sheet** anywhere
  maps those to patient IDs or MS run names.
- The string `P1044` appears **only** in the WGS area; no MS data references it.
- Every candidate is circumstantial (same researcher, similar timeframe, or a
  coincidental sample count). The verifier explicitly rejected all of them — e.g.
  the "18‑sample" timsTOF folders `JF_092`/`JF_096` are from **2024**, predating
  acquisition; and `H341` in filenames is an **instrument/method code**, not a
  patient code (an early agent mislabelled it; verification caught it).

Closest unconfirmed candidates, all Lukas Henneberg's Feb–Mar 2026 runs, listed
in case you have external knowledge to disambiguate:
`Lukas/LTH127` (Thermo .raw, 24 samples, 2026‑02‑24/25), `Lukas/LTH132`,
`LTH133`, `LTH135`, `LTH138`, `LTH139` (Bruker **timsTOF** `.d` + DIA‑NN, 40–56
samples each). To pin it down we'd need the patient/experiment ID or a
sample‑tracking sheet; with either, the DIA‑NN report headers in those folders
can be grepped for the link.

---

## 9. Final location & access control

- **Final deliverables:** `/fs/pool/pool-mann-borgwardt/alphanovo/wgs` (6.3 GB).
- **Permissions:** directory `drwxr-x---+` owned by `hartout`, with a POSIX ACL
  granting `user:lebedev:r-x` and **denying group and other** (`group::---`,
  `other::---`); a matching default ACL so anything added later inherits the same
  restriction. Net: only **`hartout` (rwx)** and **`lebedev` (r‑x)** can read it.
- **Invariants held throughout:** `pool-mann-projects` was **read‑only at all
  times** (never written); intermediate working data lived in the user's own pool
  and the source copy was removed after the verified move.

---

## 10. Glossary (genomics terms, for the MS/ML reader)

- **WGS / WES** — whole‑genome / whole‑exome sequencing (entire genome vs only
  protein‑coding ~2 %).
- **Reference genome (GRCh38.p14)** — the standard human genome assembly all
  positions are measured against.
- **FASTQ** — raw sequencing reads + per‑base quality. **BAM** — reads after
  alignment to the reference (binary). **BWA‑MEM** — the aligner.
- **BQSR** — Base Quality Score Recalibration; corrects systematic errors in the
  per‑base quality scores before variant calling.
- **VCF (Variant Call Format)** — tab‑delimited table, one row per difference
  from the reference (SNV or indel), with position, alleles, filters, annotations.
- **SNV / indel / SV** — single‑nucleotide variant / small insertion‑deletion /
  structural variant (large rearrangement).
- **Somatic vs germline** — somatic = acquired in the tumour; germline = inherited,
  present in every cell. **Tumour‑only** calling can't cleanly separate them
  without a matched‑normal sample.
- **Driver hotspot** — a specific somatic mutation that recurs across many
  tumours because it drives cancer (e.g. KRAS G12D).
- **Mutect2 / Strelka / Manta / msisensor** — GATK's somatic SNV/indel caller /
  another SNV caller / structural‑variant caller / microsatellite‑instability
  caller (all part of MoCaSeq).
- **MSI (microsatellite instability)** — a tumour phenotype (defective DNA
  mismatch repair) measured from short repeated sequences.
- **MoCaSeq** — the end‑to‑end mouse/human cancer‑genome analysis pipeline used
  upstream.
- **Annotation** — adding biological meaning to a raw variant: which gene,
  transcript, and protein change it causes.
- **VEP (Variant Effect Predictor)** — Ensembl's annotation tool. **VEP cache** —
  a pre‑downloaded local copy of all transcript models for offline annotation.
- **SnpEff** — an alternative annotator (the cohort's original `.txt` table used
  it; we standardised on VEP).
- **vcf2maf** — wrapper that runs VEP and writes a **MAF**.
- **MAF (Mutation Annotation Format)** — annotated, one‑transcript‑per‑variant TSV
  (the generator's input). *Not* "minor allele frequency."
- **HGVS** — standard variant nomenclature. `c.` = coding‑DNA change
  (`c.2548G>A`); `p.` = protein change (`p.Asp850Glu` / `D850E`).
- **Transcript / CDS** — a transcript is one mRNA model of a gene; the **CDS**
  (coding sequence) is the part translated to protein.
- **RefSeq vs Ensembl** — two transcript databases. RefSeq IDs look like
  `NM_001318976.1`; Ensembl like `ENST00000…`.
- **UniProt / Swiss‑Prot (`sp|`) / TrEMBL (`tr|`)** — the protein sequence
  database and its reviewed / unreviewed halves; this is the FASTA world MS people
  already know.
- **GenBank / Entrez** — NCBI's sequence record format / its query API (used to
  fetch transcript CDS sequences).
- **Allele frequency; gnomAD / 1000 Genomes / ESP** — how common a variant is in
  reference human populations; the three databases providing those frequencies.
  Used here to flag (common ⇒ germline) variants.
- **Proteogenomics** — appending sample‑specific variant protein sequences to a
  canonical proteome so MS searches can identify mutated peptides / neoantigens.
- **Frameshift / missense / synonymous / stop‑gain** — an indel that shifts the
  reading frame (changes everything downstream) / a single‑residue substitution /
  a DNA change that doesn't change the amino acid / a change creating a premature
  stop codon.
- **DIA‑NN / Spectronaut / timsTOF** — (you know these) DIA search engines / a
  Bruker MS instrument; relevant only to §8.
