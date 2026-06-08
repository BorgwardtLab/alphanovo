# Plasma-BCR claim-strengthening experiments (run on hyde)

Goal: decide how strong the plasma-BCR claims in Fig. 3 / Supp. Fig. S1 can be, by
running cluster experiments that are impossible offline. Each experiment below states
**which claim it strengthens** and a **decision rule** (what result lets us say more vs.
what forces us to soften). Run them with `sbatch`, parallel where noted, conservative
memory (bump only on OOM). Build DBs / install deps on a **login node** (compute nodes
have no internet).

---

## 0. Where we are (context for whoever runs this)

The figure bundle was regenerated 2026-06-08. The matching **null test** changed: it now
runs on the **294 retained antibody-variable peptides** (not the old 340 owner-only set).
Current numbers (peptdeep_2pp; consistent across all 4 model variants, 282–294):

| null | observed | null mean | enrichment | empirical FDR | p |
|------|----------|-----------|------------|---------------|---|
| shuffled **peptide** (sequence scrambled) | 294 | 0.72 | **408×** | 0.002 | <0.005 |
| shuffled **repertoire** (donor labels permuted) | 294 | 96.3 | **3.0×** | 0.33 | <0.005 |

`empirical_fdr = null_mean / observed`; `p<0.005` means observed exceeded **all** 200
permutations (repertoire null max = 118).

Current claims (manuscript, "Moderate→Strong" framing):
1. **Antibody origin** — essentially every retained peptide is a genuine antibody
   variable-region sequence (408×; scrambling abolishes matching). Near-categorical.
2. **Donor-level specificity** — each donor's peptides match their *own* repertoire more
   than any permuted assignment (3×, p<0.005). Significant, but **~1/3 (96/294) are
   public/germline-shareable**, and the strictly owner-only count is **depth-dependent**
   (rarefaction: 493 peak → 340 at ~2.8 M reads). So: "donor-specific", **not**
   "donor-private".

**Two hard ceilings these experiments address:** (a) the specificity p<0.005 is computed
on a **50 k-read subsample** of each donor's repertoire — a reviewer will ask whether it
survives at full depth; (b) "donor-private/unique" is blocked by the public fraction +
depth-dependence. No amount of compute reaches "private" (deeper data → *more* public),
but compute can make the donor-*specific* claim bulletproof and sharpen what survives.

---

## 1. Claim-strength map (what each experiment buys)

| # | Experiment | Strengthens | Stronger or safer? | Status |
|---|-----------|-------------|--------------------|--------|
| **E1** | Full-depth BCR matching + null | donor-specificity (decisive) | bulletproofs **or** forces softening | knob exists; needs full-depth IgBLAST first |
| **E2** | IMGT/germline partition of the 294 | sharper specificity (SHM vs public) | stronger | **build** (refs present) |
| **E3** | MS fragment-ion evidence for the 294 | origin: "sequence" → "observed peptide" | stronger (qualitative) | **build** (needs raw spectra) |
| **E4** | Clonal-lineage check | "same antibody" license | stronger | **build** |
| **E5** | Contaminant human+cRAP BLAST | removes contaminant objection | safer | **build** (DBs/env present) |
| **E6** | WGS personalized-proteome panel (Fig 3a) | NEW headline: variant-spanning peptides | strongest (orthogonal) | **build**; confirm VCFs + multi-fluid preds exist |

Suggested order: **E1 first** (cheap, tells you whether specificity is even safe to lean
on), then **E2** (sharpens what survives) and **E5** (defensive) in parallel, then **E3 /
E4**. **E6** is a separate, larger track that can run in parallel from day one.

---

## 2. Verified paths & environment

From `figures/bundles/plasma_bcr/code/plasma_bcr_data.py` (authoritative — these are the
real env-var names and defaults; everything is overridable):

```bash
# Read-only collaborator inputs
PLASMA_BCR_SOURCE=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR      # SOURCE_DIR
#   $SOURCE/alphanovo/                         AlphaNovo de novo predictions
#   $SOURCE/P1045_BCR_TCR/igblast/             IgBLAST AIRR (DEFAULT = 50k-read SUBSAMPLE)
#       sample_S{01..18}/airr.tsv              (productive=='T'; sequence_alignment_aa, v_call, j_call, cdr3_aa, fwrN_aa, cdrN_aa)
#   $SOURCE/P1045_BCR_TCR/conc.fastq/          concatenated FASTQs (input to full-depth IgBLAST)
#   $SOURCE/analysis/refs/                     REFS_DIR
#       UP000005640_9606.fasta (+ _additional) UniProt human
#       IMGT_GENE-DB.fasta                     IMGT germline V/D/J  (E2)
#   $SOURCE/analysis/tools/                    TOOLS_DIR

# Writable outputs (override to avoid clobbering the canonical 50k results)
PLASMA_BCR_OUTPUT=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr   # OUTPUT_DIR
PLASMA_BCR_RESULTS_DIR=$PLASMA_BCR_OUTPUT/results        # 05_bcr_matches/ 06_blast/ 04_igblast/ peptides_classified.parquet ...
PLASMA_BCR_POOL_DIR=$PLASMA_BCR_OUTPUT/pools             # per-donor mmap pool artifacts (pipeline_core.py)
#   GERMLINE_DIR = $PLASMA_BCR_OUTPUT/igblast_germline   (IgBLAST germline DBs, built by stage 04 build-db)

# Contaminant BLAST DBs (E5)
PLASMA_BCR_BLASTDB=/fs/pool/pool-mlsb/blastdb
#   HUMAN_BLAST_DB = $PLASMA_BCR_BLASTDB/human/latest/human
#   CRAP_BLAST_DB  = $PLASMA_BCR_BLASTDB/crap/latest/crap

# Matching constants: N_INDIVIDUALS=18, DEFAULT_SCORE_CUTOFF=0.9, DEFAULT_MIN_LEN=7
```

**Pipeline stages.** The compute stages that produced the current bundle are referenced by
name in the `plasma_bcr_data.py` / `pipeline_core.py` docstrings but are **not in the paper
repo** — locate them in the Plasma_BCR analysis pipeline this bundle's `code/` was
snapshotted from (likely under `$SOURCE/analysis/` or the alphanovo repo's plasma-BCR
experiment dir):

- `03_per_individual_report.py` → `peptides_classified.parquet`
- stage **04** IgBLAST driver: `build-db` (germline DBs, login node) / `run-sample` / `run-all`
- stage **05** matcher → `05_bcr_matches/{peptide_matches,peptide_match_summary}.tsv`
- stage **08** region overlap → `cdr_overlap*.tsv`
- stage **12** → `12_depth_rarefaction/rarefaction_by_depth.tsv`
- stage **13** → `13_matching_null/{null_summary,null_draws}.tsv`
- `download_nr_blastdb.sbatch` (BLAST DB build helper)
- Pool build (`pipeline_core.write_pool`) is array-friendly: one artifact per donor, shared by mmap.

> The `sbatch` blocks below are **conservative templates** — set `PARTITION`, account, and
> the env/module activation to hyde's conventions. Keep them as a starting point and scale
> `--mem`/`--time` only if a job OOMs or times out.

---

## 3. Experiments

### E1 — Full-depth BCR matching + null  *(decisive; do first)*

**Claim.** Whether the donor-specificity (3×, p<0.005) survives when each donor's reference
repertoire is sequenced to full depth rather than the 50 k-read subsample. This is the
single most likely reviewer objection ("your specificity is an undersampling artifact").

**Why it can cut either way.** Rarefaction (unchanged) shows public matches *rise* and
owner-only matches *fall* with depth. So at full depth the **repertoire-null mean will
rise** and the 3× enrichment may shrink. The decoy (sequence) null should stay hundreds-fold
regardless.

**Run.**
1. *Precursor (if a full-depth AIRR root doesn't already exist):* run stage-04 IgBLAST on the
   full FASTQs `$SOURCE/P1045_BCR_TCR/conc.fastq` (germline DBs built on a login node via
   `04 build-db`), writing AIRR to a new root, e.g. `$PLASMA_BCR_OUTPUT/igblast_fulldepth/sample_S{01..18}/airr.tsv`.
   Array over the 18 donors.
2. Rebuild pools + re-run matching (05), rarefaction (12), null (13) pointed at full depth,
   writing to a **separate** results dir so the canonical 50 k outputs are untouched:

```bash
#!/bin/bash -l
#SBATCH -J pbcr-fulldepth
#SBATCH -o logs/pbcr_fulldepth_%A_%a.out -e logs/pbcr_fulldepth_%A_%a.err
#SBATCH --array=1-18                 # per-donor pool build / igblast
#SBATCH --cpus-per-task=8 --mem=32G --time=08:00:00
#SBATCH --partition=PARTITION
set -euo pipefail
# activate env (uv/conda) per hyde convention; deps already installed on login node

export PLASMA_BCR_SOURCE=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR
export PLASMA_BCR_IGBLAST_DIR=$PLASMA_BCR_OUTPUT/igblast_fulldepth        # <-- the knob
export PLASMA_BCR_RESULTS_DIR=$PLASMA_BCR_OUTPUT/results_fulldepth        # <-- separate results
export PLASMA_BCR_POOL_DIR=$PLASMA_BCR_RESULTS_DIR/pools

python pipeline_core_build.py --individual $SLURM_ARRAY_TASK_ID          # write_pool(ind); or stage 02
# then, after the array completes (sbatch --dependency=afterok):
#   python 05_*.py   --results-dir $PLASMA_BCR_RESULTS_DIR --score-cutoff 0.9 --min-length 7
#   python 12_*.py   --results-dir $PLASMA_BCR_RESULTS_DIR     # rarefaction to full depth
#   python 13_*.py   --results-dir $PLASMA_BCR_RESULTS_DIR --n-shuffles 200
```

**Outputs to send back.** `results_fulldepth/13_matching_null/null_summary.tsv`,
`12_depth_rarefaction/rarefaction_by_depth.tsv`, and the owner-only count at full depth.

**Decision rule.**
- Repertoire-null enrichment stays **≳2× with p<0.005** at full depth → specificity is
  depth-robust → **bulletproof**; promote rarefaction to main text, state "donor-specific
  even at full repertoire depth".
- Enrichment **→ ~1× / loses significance** → soften to "donor-specific at the profiled
  depth", lead with antibody-origin only, keep specificity as supplementary.
- Decoy (sequence) null should remain hundreds-fold either way — confirm origin is unmoved.

**Resources.** CPU-only (Aho-Corasick + I/O). Full-depth AIRR is multi-GB/donor; start
`--mem=32G`, raise if pool build OOMs. Null = 200 shuffles → parallelize shuffles if slow.

---

### E2 — IMGT / germline partition of the 294  *(sharper specificity)*

**Claim.** Split the 294 retained (and the ~96 repertoire-null "public" baseline) into
**germline-framework** vs **somatically-mutated (SHM) / CDR3-bearing**. If the public,
permutation-recoverable fraction is mostly germline framework and the SHM/CDR3 subset is
near-zero against random repertoires, we can claim **the somatically-mutated fraction is
donor-specific** — much closer to "private", and honest.

**Status: build.** Refs present (`$REFS_DIR/IMGT_GENE-DB.fasta`). No classifier in repo yet.

**Run (spec).** For each retained peptide: (1) exact/near-exact match vs IMGT germline V/D/J
(I/L-collapsed, like the repertoire pool); (2) label germline-only vs SHM (≥1 mismatch to
nearest germline) and region (FR vs CDR via existing `bcr.region_labels`); (3) re-run the
repertoire null **within each stratum**. Report the 294 split and per-stratum enrichment.

```bash
#SBATCH -J pbcr-imgt --cpus-per-task=4 --mem=16G --time=02:00:00 --partition=PARTITION
# python 03b_classify_vs_imgt.py --results-dir $PLASMA_BCR_RESULTS_DIR \
#     --imgt-fasta $PLASMA_BCR_SOURCE/analysis/refs/IMGT_GENE-DB.fasta
```

**Decision rule.** SHM/CDR3 subset enrichment ≫ germline subset (ideally SHM public-fraction
→ 0) → claim "the affinity-matured fraction is donor-specific". Otherwise report the split
honestly and keep the aggregate "donor-specific" claim.

---

### E3 — MS fragment-ion evidence for the 294  *(origin: sequence → observed peptide)*

**Claim.** Upgrade "authentic antibody **sequence**" to "**experimentally observed**
antibody peptide" — fragment-ion coverage / spectral angle / explained intensity for the
294, plus 1–2 annotated hero spectra (e.g. CDR2 with SHM; light-chain V–J junction). Becomes
a main or supplementary panel and closes the gap in the strongest origin claim.

**Status: build.** Needs the raw spectra + AlphaNovo per-peptide fragment outputs for the
294 (under `$SOURCE/alphanovo/`).

**Decision rule.** High median fragment coverage / spectral angle → state peptides are
experimentally observed, not only sequence-matched. Provide distribution + 2 hero spectra.

**Resources.** `--cpus-per-task=4 --mem=16G`; light if predictions are precomputed.

---

### E4 — Clonal-lineage check  *(license "same antibody")*

**Claim.** Whether each plasma peptide's matched BCR read shares a **clonal lineage** (same
V/J family + similar CDR3) with the donor's repertoire, vs a coincidental window match —
bounds any "same antibody" language.

**Status: build.** `v_call/j_call/cdr3_aa` already in `peptide_matches.tsv` and the AIRR.

**Run (spec).** Per matched peptide: count donor records sharing (V family, J family); among
those, CDR3 similarity (e.g. ≥80% / Levenshtein) to the matched read; report clonal rank /
dominance. `--cpus-per-task=4 --mem=16G --time=02:00:00`.

**Decision rule.** Most matches sit in a coherent clonal lineage → license "same antibody";
else keep "antibody variable-region window".

---

### E5 — Contaminant human + cRAP BLAST invalidation  *(defensive)*

**Claim.** How many of the 294 (or the candidate set) are invalidated by a full-length,
100%-identity match to a **non-Ig** human or cRAP protein — removes the "these are
contaminants" objection.

**Status: build.** Env + DBs present (`HUMAN_BLAST_DB`, `CRAP_BLAST_DB`). Build/refresh DBs on
a **login node** (`download_nr_blastdb.sbatch` helper exists).

```bash
#SBATCH -J pbcr-blast --cpus-per-task=8 --mem=16G --time=01:00:00 --partition=PARTITION
# blastp peptides vs $HUMAN_BLAST_DB and $CRAP_BLAST_DB (short-query params),
# flag full-length non-Ig 100% hits -> 06_blast/invalidated.tsv
```

**Decision rule.** Few invalidations → report the number as a control ("N/294 invalidated").
Many → investigate before claiming antibody origin.

---

### E6 — WGS personalized-proteome panel (Fig 3a)  *(new headline; separate track)*

**Claim.** Deliver the figure's titular "personalized proteome": build each donor's
WGS-personalized proteome (germline VCF → personalized FASTA with SAAVs/indels), map AlphaNovo
de novo peptides per fluid (saliva / urine / plasma), and quantify peptides explained **only**
by the personalized (non-reference) proteome — i.e. peptides spanning the donor's own variants.

**Status: build, and confirm prerequisites first.** Needs per-donor **WGS VCFs** and **de novo
predictions for saliva/urine/plasma** — verify both exist under `$SOURCE` before scoping;
flag if missing.

**Run (spec).**
1. Login node: per-donor VCF → personalized FASTA (apply SAAVs/indels to reference;
   keep a variant→protein-coordinate map). `bcftools consensus` or equivalent.
2. Array over donors × fluids: map de novo peptides to {personalized, reference} FASTAs
   (I/L-collapsed exact match); keep peptides matching personalized-only and spanning a variant.
3. Panel: per-fluid recovery counts + 1–2 worked variant-spanning peptides with the SAAV highlighted.

```bash
#SBATCH -J pbcr-wgs --array=1-18 --cpus-per-task=8 --mem=32G --time=06:00:00 --partition=PARTITION
```

**Decision rule.** Nonzero variant-spanning, personalized-only peptides per fluid → the
literal "personalized proteome" claim is delivered → new headline panel 3a, independent of
the BCR story. Report per-fluid counts + example peptides.

---

## 4. What to send back

For each experiment, return the small result tables (not the multi-GB intermediates) so the
figures + text can be updated:

- **E1:** `results_fulldepth/13_matching_null/null_summary.tsv`, `12_depth_rarefaction/rarefaction_by_depth.tsv`, full-depth owner-only count.
- **E2:** 294 split (germline vs SHM; FR vs CDR) + per-stratum repertoire-null enrichment.
- **E3:** fragment-coverage / spectral-angle distribution for the 294 + 2 hero-spectrum figures.
- **E4:** per-peptide clonal-lineage table (V/J/CDR3 similarity, clonal rank).
- **E5:** count + list of BLAST-invalidated peptides.
- **E6:** per-fluid personalized-only / variant-spanning peptide counts + example peptides.

Headline decisions these unlock: **E1** sets whether "donor-specific" is bulletproof or must
say "at the profiled depth"; **E2** sets whether we can sharpen to "the somatically-mutated
fraction is donor-specific"; **E3** sets whether origin is "observed" vs "sequence-matched";
**E6** sets whether Fig 3a becomes a real personalized-proteome headline.
