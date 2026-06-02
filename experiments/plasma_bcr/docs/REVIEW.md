# Review — Johannes's Plasma_BCR analysis

De novo plasma peptides (AlphaNovo, 18 individuals) matched to each individual's
own BCR-seq repertoire (IgBLAST AIRR), filtered to "individual-specific", then
BLAST-validated as immunoglobulin. Reviewed: `analysis/scripts/01..11`, the result
tables, `REPORT.md`, and `INTERIM_REPORT.md`. All numbers below were independently
recomputed from the data (`review/verify_numbers.py`, `review/check_germline.py`,
`review/check_specificity_il.py`). Source data read read-only from
`/fs/pool/pool-mann-projects/Johannes/Plasma_BCR/`.

## Bottom line

The core idea is sound and there is a real signal: de-novo peptides match the
**own** repertoire ~8× more than an unrelated individual's, which also confirms the
sample pairing. But the **conclusions are over-stated relative to what was tested**,
and the **report's headline funnel numbers are partly hardcoded and internally
inconsistent**. Nothing I found refutes the biology; several things weaken how
strongly it can be claimed, and the funnel numbers need a single-source regeneration
before they are quoted anywhere.

---

## What holds up well (verified)

1. **Self-vs-other enrichment is real.** Mean candidate→own-repertoire match rate is
   26.8%; inferred per-other-repertoire chance rate ≈ 3.3% (from the 43.8% union over
   17 others). ≈ 8× enrichment for self. This is the strongest evidence in the study
   and it simultaneously validates the S{n}↔Ind{n} pairing (random pairing would give
   self ≈ other).
2. **I=L handling in the UniProt categorisation (script 02) is correct and symmetric**
   (`I→L` applied to both peptides and proteome), so "non-canonical" is conservatively
   defined.
3. **The validated 298 are not germline-encoded.** 0/298 appear in their own
   `germline_alignment_aa` pool — all span somatic mutations or junctions. This
   **empirically rules out** the worry that germline alleles missing from UniProt were
   being mis-called "non-canonical": IgBLAST's germline (full IMGT) contains none of
   the 298.
4. **The validated 298 are robustly private**, even under the stricter I=L
   cross-individual test (0/298 found in any other individual's pool under I/L
   collapse). Specificity of the *final* set is cleaner than the 459 funnel suggests.
5. **`sequence_alignment_aa` has no IMGT gap dots** (0% contain `.`; 0.4% contain a `-`
   indel marker), so exact-substring matching and FR/CDR region annotation are not
   corrupted by alignment gaps.

---

## A. Reporting inconsistencies (verified — bookkeeping, fixable)

The report was assembled from several partial re-runs, and **script 07 hardcodes the
funnel numbers as string literals** (`07_final_report.py:46-50`: `79 041`, `19 472`,
`459`, `391`) while the validation outcomes and per-individual table are recomputed.
This is the root cause of most of the mismatches:

| Quantity | REPORT.md headline | Recomputed / origin tree | Note |
|---|---:|---:|---|
| self-BCR hits (ind,pep) | **19,472** | **21,173** | 19,472 is stale/hardcoded; the table right above it sums to 21,173 |
| individual-specific peptides | **459** | **434** (origin tree) | different scripts, different keying (see below) |
| validated as Ig | **298** | **299** (origin tree) | off-by-one from I/L-collapsed keys |
| BLAST ambiguous | **31** | **33** (origin tree) | snapshot mismatch |
| BLAST pending | **21** | **61** (origin tree) | origin tree's "pending" wrongly includes ~40 peptides too short (<9) to ever be submitted |

Additional verified inconsistencies:

- **Ind 18 is genuinely absent from the validated set** (0 validated), but
  `INTERIM_REPORT.md:18` says "distributed across the 18 individuals (median 16, min 7,
  max 51)". It is 17 individuals; min is 0 (Ind 18). The per-individual table in
  `REPORT.md` silently omits Ind 18 because it is built by `groupby` over validated rows
  (`07_final_report.py:29`), which drops empty groups.
- **"459 unique peptides" double-counts I/L variants.** The 459 are only **431 distinct
  under I=L**. The pipeline claims "I/L equivalence is enforced everywhere," but the
  specificity filter (`05_match_peptides_to_bcr.py:219-227`) and the final counts key on
  the **exact** peptide string. Self-hits show the same issue: 21,173 distinct (ind,pep)
  collapse to 16,679 under I=L (−21%).
- **434 vs 459 is a script-11 artifact, not a real reclassification.** I checked all 459
  against the actual BCR pools under I=L: 0 appear in another individual. So the true
  individual-specific count is 459 (431 I=L-distinct); the origin tree's 434 (and its
  299/33/61) come from `11_origin_tree.py` re-deriving membership on I/L-collapsed keys
  from `peptide_matches.tsv`/`cross_individual_hits.tsv`. The figures therefore disagree
  with the tables.
- **"≈870k predictions"** (`07:45`) vs **746,030 actual rows** (`REPORT.md:4`, verified).

**Fix:** make `07_final_report.py` compute every funnel number from the data (it
already reads the files); pick one definition of "peptide identity" (I=L-collapsed,
consistent with the stated MS assumption) and apply it for *counting* as well as
matching; regenerate `REPORT.md`, `INTERIM_REPORT.md`, and all figures in one pass so
tables and figures share a snapshot; show Ind 18 = 0 explicitly.

---

## B. Issues that bear on the conclusions (ranked by impact)

### B1. "Individual-specific" is bounded by a 50k-read subsample — the dominant caveat
Specificity = "absent from the 17 *other* repertoires", but each repertoire is only
50,000 reads (~34k productive records) out of 1–5M-read libraries. My enrichment
numbers quantify the problem: per-other-repertoire chance match ≈ 3.3%, so avoiding 17
such chances leaves ~56% of self-matches looking "specific". **Deeper sequencing will
move many "individual-specific" peptides into "public" and shrink the 459/298.** This is
disclosed in the caveats (`05b:56`, `REPORT.md:130`) but the headline framing ("298
confirmed variable-region peptides", "signature of a unique antibody clonotype") does
not carry the uncertainty. The claim that should be made is narrower: *"specific within
this 18-person, 50k-read panel."*

### B2. The BLAST "validation" is largely circular; its real power is only invalidation
Peptides are selected *because* they match the individual's IgBLAST V..J. BLASTing them
against nr (which holds millions of antibody sequences) with `EXPECT=200000`,
`WORD_SIZE=2`, and an Ig call based on **text-matching `Hit_def`** (`06:35-49`,
`06:191`) almost guarantees an "Ig hit in the top 10." So "298 validated as Ig" mostly
re-confirms "looks like an antibody V-region" (already known from step 05), not "is a
real, novel, individual-specific antibody." The genuinely informative outcome is the
*invalidation* (`non_ig_full_match`, 41 peptides) — a non-Ig 100%/100% hit. Several
"top Ig hits" are even **mouse** antibodies (`REPORT.md:176,179-181`), underlining that
this confirms V-region-likeness, not human individual-specific provenance.
Recommended reframing: report 298 as "**not invalidated** and antibody-like", and lean
on the 41 invalidated + the germline/SHM evidence (A3 above) for the positive claim.

Caveat within the caveat: `HITLIST_SIZE=10` (`06:68`) means a real non-Ig 100% match
ranked #11+ would be missed; for short peptides saturated with antibody hits this is a
small but real risk of *under*-invalidation.

### B3. No empirical FDR / null for the de-novo "non-canonical" layer
At score ≥ 0.9, 57% of peptides are "non-canonical" (79,196 / 138,757) — very high. A
single de-novo error turns a canonical peptide into a "novel" one, and errors that land
in the constrained V-region space create false matches. The 8× self-enrichment shows
real signal dominates, but there is **no peptide-level FDR** for the 0.9 cutoff and **no
decoy/null** for the matching step. Recommend: (a) an entrapment/decoy estimate of the
0.9 FDR on this data; (b) a matching null — e.g. match score≥0.9 peptides to
shuffled/reversed repertoires, or compare to a length-matched low-score peptide set — to
put a background rate on "self-hit" and "individual-specific".

### B4. Heavy-chain CDR3 = 0
The most clonotype-specific region (IGH CDR3) contributes **zero** peptides; the only
CDR3 peptides are 23 kappa/lambda V-J junctions. So the gold-standard individual
signature is essentially absent and the set is dominated by framework + CDR1/CDR2 (SHM)
peptides. Honestly disclosed (`INTERIM_REPORT.md:42-44`), but it limits the "unique
antibody clonotype" narrative.

### B5. Region (FR/CDR) assignment uses one arbitrary representative record
`08_cdr_overlap.py` locates each peptide in **one** matched record (the first
`sequence_id` kept by `drop_duplicates` in step 05). A peptide present in many
clonotypes in different region contexts gets whichever record sorted first, so the
72.5%-hypervariable / framework split has some arbitrariness. Minor, but worth a
sensitivity check (e.g. majority region across all matching records).

---

## C. Minor bugs / code issues

- `08_cdr_overlap.py:87` — `framework_only = all(r.startswith("fwr") for r in seen if r != "?")`
  returns `True` for an all-`"?"` peptide (`all([])`), so a peptide that maps to no
  region is counted as framework-only. Verified: 1 of 298 has `regions == "?"` and is
  in the framework_only bucket.
- `11_origin_tree.py` — "BLAST pending" conflates *never-submitted* (length < 9) with
  *queued*; reports 61 vs the true 21. Also `load_airr_pool` (`11:61-92`) is dead code
  (defined, never called; returns a 3-tuple despite a 2-tuple annotation).
- `06_remote_blast.py` — `parse_xml_batch(xml, pep_lengths)` ignores `pep_lengths`
  (uses `qlen` from XML); `query_cov` is from a single HSP, not summed (fine for short
  peptides). XML parsed by regex rather than an XML parser — brittle but worked here.
- `01_aggregate_alphanovo.py` uses cutoffs `[-1,-0.5,0,0.5,0.9]` while `03` uses
  `[-1,0,0.5,0.9]`; harmless but explains a stray row difference between summaries.
- All scripts hardcode Windows paths (`D:\Plasma_BCR\...`); they will not run as-is on
  the cluster. Data root maps to `/fs/pool/pool-mann-projects/Johannes/Plasma_BCR/`.

---

## Recommendations (in priority order)

1. **Regenerate every number from data in one pass** (remove the hardcoded literals in
   `07`); make tables and figures share one snapshot. This alone resolves §A.
2. **Pick one peptide-identity convention (I=L-collapsed) and apply it to counting**, not
   just matching. Report 431 (not 459) I=L-distinct individual-specific peptides; show
   Ind 18 = 0.
3. **Reframe the claims**: "specific within this 18-person 50k-read panel", and "298
   antibody-like / not-invalidated" rather than "confirmed". Lead the positive story with
   the 8× self-enrichment and the 0/298-germline (SHM) result.
4. **Add the two controls** in §B3 (de-novo FDR at 0.9; a matching null) and, ideally,
   re-run step 04 at higher read depth (≥200k) for a few individuals to show how 459/298
   move — that directly bounds §B1.
5. Fix the small bugs in §C.

## Verification artifacts (in `review/`)

- `verify_numbers.py` — recomputes the funnel from the result tables.
- `check_germline.py` — germline-encoding + I=L specificity of the 298 (`germline_check.tsv`).
- `check_specificity_il.py` — 459-vs-434 reconciliation + self/other enrichment.
