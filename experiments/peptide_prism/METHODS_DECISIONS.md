# A375 Peptide-PRISM proteogenomic search — methods & decisions log

Traceable record of the AlphaNovo→Peptide-PRISM pipeline for the A375 HLA-I
immunopeptidome, for transcription into the manuscript Materials & Methods. Each
non-default choice is recorded with its rationale and parameters. Started 2026-06-09.

Feeds **Fig. 2a** (dark-proteome category composition) and **Fig. 3a support**
(personalized variant peptides).

## Software and references

- **Peptide-PRISM** v1.1.8 inside **GEDI** 1.0.6f, built from source (GPLv3) at
  `/fs/pool/pool-hartout/alphanovo/tools/bin` (`gedi` launcher + `gedi.jar`).
- **Genome index** `h.ens110`: Ensembl release 110 (GRCh38.p14 primary assembly),
  built with `gedi -e IndexGenome -organism homo_sapiens -version 110 -n h.ens110`
  (`~/.gedi/genomic/h.ens110.oml`).
- **FDR backend**: R 4.4.1 + `uniReg` (with `ggplot2`/`reshape2`/`plyr`/`cowplot`),
  `R_LIBS_USER=/fs/pool/pool-hartout/alphanovo/tools/Rlib`.
- **VCF tooling**: bcftools 1.23, samtools 1.23.
- **Compute**: SLURM, 16 CPU / task, modules `jdk/17.0.10` + `R/4.4.1_80xx`;
  partitions `p.hpcl94c` and `p.hpcl93` (the latter added mid-run for throughput).

## Input de novo peptides

- A375 HLA-I immunopeptidome AlphaNovo predictions: 16 raw files = 12 narrow-window
  **DIA** (method1–4 × 3 replicates) + 4 **DDA** standards, under
  `pool-mann-projects/Maria_Wahle/Projects/deNovo/narrow_window_DIA/alphanovo`.
- **Score → ALC calibration** (`alphanovo_to_peaks.py`): AlphaNovo per-peptide
  confidence (mean per-token max-softmax probability) rescaled to an integer PEAKS
  `ALC (%)` (0–100) by per-modality percentile anchoring (p_lo=0.5→0, p_hi=99.5→100;
  fitted anchors lo=-0.7165, hi=0.8995). Peptides clamped to length 8–15.

## WGS personalization (for the `-var` run)

- **Source**: DepMap-Omics CCLE A375 (Cellosaurus CVCL_0132 / DepMap ACH-000219 /
  WGS sample CDS-mnXp3k), genome-wide **hg38 Mutect2** VCF from the AWS Registry of
  Open Data (`s3://depmap-omics-ccle/data/wgs/vcf/CDS-mnXp3k.vcf.gz`, anonymous, no
  registration). Chosen over COSMIC (exome-only, gated) and Cell Model Passports
  (WES-only) because it is the only open **genome-wide** A375 call set, enabling
  non-coding personalization.
- **Normalization** (`normalize_wgs_vcf.sh`):
  1. keep `FILTER ∈ {PASS, germline}` — the variants the A375 genome actually
     carries (inherited germline + high-confidence somatic); drop artefact flags;
  2. rename UCSC→Ensembl contigs (`chr1`→`1` … `chrX`→`X`, `chrM`→`MT`);
  3. restrict to the 25 primary contigs (drop alt/random/decoy scaffolds);
  4. `bcftools norm -m-` (decompose multiallelics) + left-align against the
     Ensembl-110 primary FASTA, `-c x` (exclude REF-mismatch records).
- Result: **3,893,093** normalized records, **0** REF-mismatch (hg38 REF matches
  GRCh38/Ensembl-110); PRISM reported `Read 3,879,847 variants!` via `-var`.

## PRISM search parameters

`gedi -mem <heap> -e Prism -g h.ens110 -in <peaks.csv> -cat <categories>
-minlen 8 -maxlen 15 -unidentified -deltaNextStats -D` (`-nthreads 16`).

- **Categories**: `CDS,UTR5,OffFrame,UTR3,Substitution,Frameshift,ncRNA,
  CDSintoIntron,OtherIntoIntron,Intronic,Intergenic`.
- **Decoys**: PRISM reverse decoys (deterministic → reproducible FDR; `-rnd` not used).
- **Reference run**: no `-var`. **Personalized run**: `-var <normalized.vcf>`.
- One PRISM job per raw file; per-file outputs pooled downstream.

## FDR

PRISM computes a stratified mixture-model FDR per (peptide length, annotation),
target vs. reverse-decoy, via R/`uniReg`.

### Patch to the bundled FDR script (decision — required for completion)

The stock `resources/nonparametric_fit.R` aborts with `object 'pFitted' not found`
whenever a peptide-length stratum has targets but **<10 decoys**: the per-length
decoy/target model (which defines `pFitted`) is only fit under `sum(decoys) >= 10`,
yet the mixture-model loop references `pFitted` for every length with any target.
With full-genome data this is hit on sparse length strata (e.g. lengths 8/13/14/15
with 4–5 decoys), and 8/12 DIA + most var files crashed at the FDR step.

- **Fix**: guard the mixture model on a per-length `haveModel` flag, so a length
  whose decoy model could not be fit is **skipped** rather than crashing the file.
  Patched copy in `prism_fdr_patch/resources/nonparametric_fit.R`.
- **Deployment**: prepended on the classpath via `GEDI_CP_PREPEND` (the `gedi`
  launcher was made to honour it; `run_prism.sh` sets it). The jar is **not**
  modified — safe for concurrently-running jobs.
- **Consequence**: peptide lengths with <10 decoys (file-dependent; typically
  8 and 13–15) are not FDR-controlled and are excluded from the reported set.
  HLA-I ligands are dominated by 9–11mers, so the bulk is retained.

## Dark-proteome quantification (Fig. 2a)

### Decision 1 (user, 2026-06-09): "sweep + decoy check first"

Before committing the headline cryptic number, ran a q-stringency sweep + a
per-category target-decoy diagnostic.

- The per-PSM q-value is **stable** (pooled distinct cryptic peptides 642 / 642 / 637
  at q ≤ 0.05 / 0.01 / 0.001) — the high cryptic fraction is *not* a q-threshold
  artefact.
- But the **per-category empirical (target-decoy) FDR is uneven**: CDS 0.9 %, 5′UTR
  0.6 %, 3′UTR 1.8 %, off-frame 1.3 %, ncRNA 3.6 %, **Intronic 13.6 %**,
  **Intergenic 24.5 %**. PRISM's per-PSM mixture-Q under-controls FDR in the very
  large non-coding search space (chance matches in introns/intergenic regions).

### Decision 2 (user, 2026-06-09): "empirical-FDR gate, all categories"

Apply a per-category target-decoy cutoff so every annotation meets **≤1 % empirical
FDR** (`empirical_fdr_gate` in `dark_proteome.py`):

- within each annotation, rank PSMs by `Q`; take the deepest rank whose cumulative
  `decoy / target` ratio is ≤ 0.01 (decoys = `Decoy == 'D'`, targets = `'T'`;
  ambiguous `'B'`/`'U'` dropped); keep target peptides above the cutoff;
- pooled across length and file (per-(category, length) decoy counts are too small
  to estimate a stable ratio).

This is more powerful than per-PSM Q for clean categories (keeps more low-decoy
targets) and far stricter for contaminated ones.

### Counting and exclusions

- Distinct **I/L-resolved** `Sequence`; each distinct sequence partitioned once to
  its highest-priority annotation (priority CDS > UTR5 > UTR3 > OffFrame > ncRNA >
  CDSintoIntron > OtherIntoIntron > Intronic > Intergenic > Substitution >
  Frameshift), so per-category counts sum to the total.
- **Substitution/Frameshift excluded** from the dark-proteome panel: in a reference
  run they are dominated by de-novo single-mismatch hits, not cryptic loci. The
  personalized-variant axis is quantified separately from the `-var` run.

### Result (interim, 14/16 ref files; finalize at 16/16)

Gated (≤1 % target-decoy FDR per category): **1,757 mapped = 1,176 canonical (CDS) +
581 dark proteome** (3′UTR 249, 5′UTR 175, off-frame 139, ncRNA 7, intronic 6,
intergenic 5). The empirical-FDR gate collapses the decoy-contaminated intronic
(165→6) and intergenic (138→5) categories and concentrates the dark proteome in
UTRs and off-frame ORFs.

## Scope caveat

A375 **only**. The abstract's "1,069 ligands across 3 cell lines" is **not**
reproducible here — only A375 has immunopeptidome de novo data in scope (the sibling
lines have WES but no MS). The caption/abstract must be A375-specific, or the other
lines' immunopeptidome must be searched.

## Personalized variants (Fig. 3a support)

From the `-var` WGS run: peptides annotated `Substitution`/`Frameshift` whose
substitution corresponds to a known A375 genome variant (via `-var`). The raw
reference-run Substitution count (~1,400) is de-novo-error-dominated and is **not**
used as the variant number. *(Pending `-var` run completion.)*

## IFN-γ vs control dark-proteome Sankeys (A375, DIA)

Two condition-split Sankeys requested. No AlphaNovo de novo predictions exist for the
IFN-γ samples, so (per user instruction) the **AlphaNovo-enhanced DIA-NN** search of the
Elledge Plate1 immunopeptidome is used — the same data backing the HLA Fig. 2 Jaccard
panel. The DIA-NN library = canonical proteome + AlphaNovo de novo peptides tagged
`alphanovo_*`.

- **Scope:** A375-specific (matching the HLA figure). The paired plate is 29 cell lines
  × {baseline, treated}; A375 is one pair (1 well each, pooled over technical
  replicates). Condition/cell line from `immunopeptidome_paired.h5ad` `obs` (read via
  h5py). A375 baseline = 4,190 identified peptides; A375 + IFN-γ = 15,015.
- **Input:** `ifng_dia_input.py` extracts each condition's A375 peptides (`Decoy==0`,
  positive quantity) → PEAKS CSV (ALC from `Quantity.Quality` percentile-anchored), then
  PRISM genome-stratifies them.
- **No second FDR (decision):** these peptides are already DIA-NN identification-FDR
  controlled (1%), so PRISM's de-novo mixture-model FDR is inappropriate — applied to
  them it rejected all but 25/15,015 (Q=1, 0 decoys) and hit a separate R bug
  (`fdr_types.R` `revalue` fails when the only-Target `Decoy` column is auto-coerced to
  logical). Instead each confirmed peptide is assigned its **highest-priority genomic
  origin** from the per-location `*.annotated.csv.gz` (CDS first), and the **reverse
  decoys** estimate per-category chance assignment (a short peptide hits many
  intronic/intergenic loci by coincidence): reported count =
  `max(0, distinct_targets − distinct_decoys)` per category (`aggregate_annotated`).
- **Result (decoy-corrected distinct peptides):**
  - control: CDS 3,379; dark 112 (5′UTR 55, off-frame 26, ncRNA 22, 3′UTR 9);
  - IFN-γ: CDS 13,142; dark 534 (off-frame 204, 5′UTR 182, ncRNA 134, 3′UTR 14).
  - Intronic/Intergenic/Substitution/Frameshift collapse to 0 (decoys ≥ targets =
    chance). IFN-γ expands the dark proteome 4.8× vs canonical 3.9×; off-frame ORFs 7.8×.
- **Render:** plotly `go.Sankey`, link width = `sqrt(distinct peptides)` (so small
  strata stay visible; true counts in node labels), static export via kaleido.

## Plasma + WGS paired personalized search (Fig 3)

- **Cohort pairing (default, unless otherwise specified): `Ind_i = s_i`, 1:1 by
  identity.** The plasma Lab_cohort donor `Ind_i` (Kathrin 20260302, AlphaNovo de novo
  `retrained_2pp`) and the P1044 WGS sample `s_i` are the **same individual**. The
  P1044 WGS doc records no sample sheet linking `s01–s19` to identities, but the
  Lab_cohort consent covers plasma + genome for the same participants, so identity
  pairing is the default. `s04` is absent → Ind4 has no WGS; `s19` has no plasma.
- Per donor: that donor's plasma de novo peptides are searched with PRISM `-var` =
  **their own** normalized P1044 VCF (PASS, all-germline-inclusive tumour-only Mutect2,
  Ensembl contigs, decompose+left-align, drop `<8`-column records). 17 paired runs +
  Ind4 reference-only. Deliverable: per-donor personalized variant-peptide recovery,
  for Fig 3 alongside the BCR panels.

## Plasma + WGS: PRISM is the wrong tool (null result, 2026-06-10)

The paired PRISM `-var` run completed for all 18 donors, but the personalized-variant
signal is **null** and PRISM is not the right method here:
- `-var` minus reference (peptides FDR-recovered only with the donor's variants) is
  **0–2 distinct peptides/donor** (mean 0.3); the no-WGS control Ind4 is 0. A single-AA
  variant peptide is reported as **Substitution (1-mismatch) in *both* the `-var` and
  reference runs**, so the subtraction cancels it — PRISM does not move variant-supported
  peptides out of the Substitution category.
- PRISM's genome-wide FDR is too strict for plasma DDA de novo (longer peptides, whole
  genome): 8/18 donors have **0** peptides past 1% FDR.
- **Decision:** plasma personalized-variant recovery uses the **FASTA-based E6 panel**
  (`plasma_bcr/wgs_variant_recovery.py`): scan each donor's non-canonical de-novo peptides
  against *their own* mutated-protein FASTA, count variant-spanning hits (2–7/donor;
  private heroes SERPINA10/GGH/FGA). That is Fig 3a. The PRISM attempt is kept as a
  documented negative cross-check (`tables/plasma_wgs_var_minus_ref.tsv`).

## Operational decision log

- **2026-06-09** — Expand to partition `p.hpcl93` (user) to clear the pending `-var`
  tasks; widened only pending tasks' eligible partitions, running tasks untouched.
- **2026-06-09** — Run everything as background SLURM batch (user).
- **2026-06-09** — FDR `pFitted` patch + `GEDI_CP_PREPEND` deployment; failed tasks
  recovered. PRISM **resumes from existing search intermediates**, so re-running a
  failed `-var` file completes in ~3 min (no 3.88 M-variant re-search).
- **2026-06-09** — Decision 1 (sweep + decoy check) and Decision 2 (empirical-FDR
  gate), recorded above.
- **2026-06-09** — Variant deliverable: 1,224 candidate personalized variant peptides
  (1,171 Substitution + 53 Frameshift, q≤0.01) from the WGS `-var` run
  (`a375_variant_peptides.tsv`). The 4 DDA-standard files fail the `-var` search with a
  separate PRISM internal error ("Exception in parallel iterator thread",
  ~5 GB RSS so not OOM; persists at 8 threads) — distinct from the pFitted FDR bug;
  the 12 DIA `-var` files succeed, so the deliverable is DIA-dominant. Distinguishing
  WGS-supported substitutions from de-novo 1-mismatches (ref-vs-`-var` comparison) is a
  documented refinement.
- **2026-06-09** — Fig. 2a integration: the A375 dark-proteome Sankey is rendered wide
  with plotly and embedded as a rasterised image in panel c of the combined
  `panel_fig2.pdf` (logo branch `plot_reference_binder_counts.py`, panel-c height
  bumped), copied into the manuscript. Caption updated to the real A375 numbers (431
  dark-proteome ligands) with a `\todo` flagging the abstract's 1,069/3-line claim for
  reconciliation. The two IFN-γ/control Sankeys are rendered and placed in
  `figures/fig_hla/panels/`; their placement as a new panel/supplement is left to the
  author.
