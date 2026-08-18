# Personal proteome panel — P1044 WGS cohort mutated-peptide FASTAs

Generates sample-level and merged **mutated-protein FASTA databases** for the
~18-patient human WGS cohort **P1044 ("Lukas")**, processed with MoCaSeq by
`zwiebel` (Max Z). These are the proteogenomic search databases that the lab
already produces for its WES cell lines and the ALPS cohort
(`*_mutated_peptide_sequences.fasta`) but which were **never generated for this
cohort**.

This is a faithful reproduction of the lab generator
`pool-mann-projects/MaxZ/MoCaSeq/repository/vcf_to_fasta.py` plus the upstream
VEP/vcf2maf annotation it depends on.

## Why this exists (what was wrong)

The lab generator consumes a **vcf2maf VEP MAF** (`*.Tumor.Mutect2.vep.maf`).
For this cohort that file is missing — every sample's `*.vep.tmp` is 0 bytes and
no `.vep.maf` exists. Root cause: the conda `vcf2maf.pl` launches VEP using
`$Config{perlpath}`, a path baked into the conda perl at build time that now
points at a **stale `lv03` mount** (the GPFS symlinks were recreated in
Jun 2025, after the cell lines were processed in 2024–2025). The path no longer
resolves, so VEP never runs. The cell lines predate the mount change, which is
why they have FASTAs and this cohort does not.

`vcf2maf_fixed.pl` is a copy of the conda `vcf2maf.pl` with one line changed:
`my $perl_bin = $^X;` (use the running interpreter) instead of
`$Config{perlpath}`.

## Pipeline

```
Mutect2 VCF  --(Stage 1: VEP 96.3 offline + vcf2maf)-->  vep.maf
vep.maf      --(Stage 2: vcf_to_fasta.py, NCBI Entrez)-->  per-sample FASTA
per-sample   --(merge + dedup)-->  cohort FASTA
```

| Stage | Script | Where it runs | Internet |
|-------|--------|---------------|----------|
| 1. VEP → MAF | `run_vep_maf.slurm` (calls `vcf2maf_fixed.pl`) | SLURM array on `p.hpcl94c` | no (offline cache) |
| 2. MAF → FASTA + merge | `run_fasta_stage.sh` (calls `vcf_to_fasta.py`, `merge_cohort_fasta.py`) | **login node** | yes (Entrez) |

Stage 2 must run on a login node because the faithful generator fetches RefSeq
transcript CDSs from NCBI Entrez (compute nodes have no internet). A shared,
resumable GenBank cache means the fetch happens once across all samples.

## Paths (strict separation)

- **Reads only** from `pool-mann-projects` (VCFs, VEP cache, reference FASTA,
  `fasta_headers.txt`, conda env).
- **Writes only** to `pool-hartout/alphanovo/wgs`:
  - `maf/` — per-sample `*.Tumor.Mutect2.vep.maf`
  - `fasta/` — per-sample `*_mutated_peptide_sequences.fasta`
  - `cohort_mutated_peptide_sequences.fasta` — merged, deduplicated
  - `cache/genbank_cache/` — Entrez GenBank cache
  - `logs/`, `tmp/`, `samples.txt` (manifest of the 18 completed samples)

## Run

```bash
OUT=/fs/pool/pool-hartout/alphanovo/wgs

# Stage 1 (compute) — produces OUT/maf/*.vep.maf
sbatch run_vep_maf.slurm
# wait for the array to finish:  squeue -u $USER

# Stage 2 (login node) — produces OUT/fasta/* and the merged cohort FASTA
bash run_fasta_stage.sh
```

## Fidelity notes vs the lab `vcf_to_fasta.py`

Identical: the variant filter (drops UTR/intron/intergenic/synonymous/splice/etc.,
keeps missense + indels + stop_gained), the transcript→CDS→nucleotide-mutation→
translate logic, and the UniProt header construction. Changes are limited to:

1. skip the leading `#version` MAF comment line;
2. strip the leading `>` from `fasta_headers.txt` entries so output headers carry
   a single `>` (the current `fasta_headers.txt` has a `>`; the original code
   would otherwise emit `>>`);
3. `create_mutation` ported to `str` ops (same indexing/branches) for
   Biopython-version independence;
4. a shared on-disk Entrez GenBank cache.

`s04` is excluded — its MoCaSeq run timed out (no Mutect2 calls).
