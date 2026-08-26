# Figure 4 — extended caption

**Superseded.** This caption describes the nine-panel figure built on the
`no_PXD006939_ptm_holdout` population with no resolved-residue floor. The figure is now five panels
on the joint-bidirectional population at a nine-resolved-residue floor, and the unexplained-pool
panels it leans on are supplements rather than cells. Every count below belongs to the superseded
run: do not quote it. The current control is in `plasma_repertoire_promiscuity_null.md`, and the
current numbers are in the run's own `personal_origins_summary.json`.

Artwork: `runs/plasma/panels_resolved9/fig4.png`, 183.0 × 124.9 mm at 300 dpi.

---

## The figure in one paragraph

An 18-donor plasma cohort was searched twice: once against the canonical human proteome, and once
against a database extended with AlphaNovo's de novo calls. The extended search confirms **48,995**
unique peptides at 1% FDR against 8,681 for the canonical search alone. Assigning each confirmed
peptide to the first source that contains it leaves **26,830 (54.8%) unassigned** — the largest
single block in the figure, and the one that decides how the whole experiment reads. Panel **b** is
the hinge: its inner ring is what the search assigned, and its outer ring takes that unassigned block
apart. **17,004 of the 26,830 (63%)** turn out to sit within one substitution of a searched source or
to share a ten-residue exact run with one, against **670** of a pseudo-reversed pool built from the
same peptides — a **25-fold** margin. They are not new proteins. They are misreadings of proteins the
search already had, and the panels to the right of the donut show the mechanism that produces them.

The headline the figure supports is therefore **not** "54.8% of the plasma proteome is unexplained".
It is: the search left 54.8% unassigned, second-pass sequence matching accounts for most of that as
de novo error against known sources, and **20.1% of confirmed peptides remain genuinely unresolved**.
Immunoglobulin, counted across both rings, rises from 27.5% to **37.3%** of confirmed peptides.

---

## Extended legend

**a — Search-confirmed plasma peptides.** What the personalised database buys. Left axis, precursor-run
identifications: 197,092 for the canonical search against 326,583 for the extended one. Right axis,
unique peptide sequences: 8,681 against 48,995, of which 40,635 are AlphaNovo-only. Grey is the
fraction a canonical FASTA search also recovers; blue is what only the extended database reaches.
Across the 18 donors, 54.6% of AlphaNovo calls convert to a FASTA-confirmed identification
(range 50.4–57.7%).

**b — Peptide origins, two rings.** *Inner ring*, over all 48,995 confirmed peptides, is the search's
own verdict: coding sequence 8,689 (17.7%), IG public 11,834 (24.2%), IG private 1,642 (3.4%),
unassigned by the search 26,830 (54.8%). Assignment is by priority — canonical reference first, then a
donor's germline-variant proteome, then any donor's antibody repertoire — so each peptide sits in
exactly one wedge. *Outer ring* spans only the unassigned arc, bracketed, and subdivides it:
reference proteome 12,202 (24.9% of all confirmed peptides), antibody repertoires 4,802 (9.8%),
unresolved 9,826 (20.1%). **The outer ring is hatched because it is inferred after the search by
sequence proximity, not identified by it.** Both rings are drawn on the same angular scale, so a wedge
in one is directly comparable with a wedge in the other. The unassigned wedge faces right, towards the
panels that dissect it; the searched strata face left, towards the panels that measure those.

**c — Top 12 of 6,695 proteins misread.** Where the reassigned peptides land. Each bar is one gene,
counted by the peptides whose longest exact run points at it, on a **logarithmic** axis over 17,582
named near misses: ALB 2,059, TF 671, FGA 588, IGHG1 366, SERPINA1 270, A2M 268, FGB 253, HP 241,
C3 231, APOA1 200, FGG 182, IGG1 180. This is the plasma abundance ranking, not a list of candidate
discoveries — the most abundant proteins in the sample are the ones a de novo model misreads most
often, because they contribute the most spectra.

**d — Reassignment claims against their null.** The outer ring's control, and the only place in the
figure that prints it. Each bar is a claimed class over the same 26,830-peptide denominator, in that
class's ring colour; the vertical mark across it is what the same rule claims from a pseudo-reversed
pool built from the same peptides. Reference proteome 12,202 against 618 (**20×**); donor repertoires
4,802 against 52 (**92×**). The unresolved class is not drawn: it is what no class reached, so there is
nothing for a scrambled pool to be asked to match.

**e — IG sharing across donors.** The 13,476 IG-assigned peptides by how many of the 18 donor
repertoires carry them. 1,642 are private to a single repertoire (orange); 3,603 are carried by all
eighteen. The distribution is U-shaped — peptides are either donor-specific or near-universal, with
little in between, which is what a germline-plus-junction repertoire produces.

**f — IG peptides per donor.** The same split, per donor, on twinned axes: private in orange (left
axis, 32–190 per donor, median 76), public in teal (right axis, 6,128–8,885). **Every one of the 18
donors carries at least one private IG peptide**, which the cohort-wide histogram in **e** cannot
show — a single donor contributing all 1,642 would give the same bar there.

**g — One misread family, residue by residue.** The mechanism behind **b**'s outer ring, on one
example. 833 unassigned peptides share the ADFVESK anchor of albumin. Each row is one peptide, one
cell per residue, aligned on that shared terminus; grey cells lie inside an exact run shared with
albumin, magenta cells do not. The anchors are identical and the middles are invented. Because the
DIA spectral library was **predicted from the candidate sequences themselves**, each wrong spelling
received a well-formed library entry and its own chance of acceptance, and several members are
identified in 14 of 18 donors with 24 PSMs — reproducibility here is not evidence of correctness.

**h — Antibody-domain coverage.** Where the retained antibody-V peptides fall on the IMGT V-DOMAIN
frame, stacked by locus (IGH purple, IGK green, IGL gold), with the framework and CDR bands drawn
behind. 164 of 226 retained peptides place on the frame; coverage peaks across CDR2 and FR3 rather
than in the framework, which is where donor-distinguishing sequence lives.

**i — Distance to nearest source.** The measurement the outer ring is built on, with the control that
decides which of its rungs may be asserted. Each tier is one distance rung, observed pool in grey over
its pseudo-reversed twin in magenta, counts printed, on a log axis over the 26,830:

| rung | observed | pseudo-reversed null | ratio |
|---|---:|---:|---:|
| identical | 187 | 8 | 23× |
| mass-equivalent | 156 | 95 | 1.6× |
| 1 substitution | 7,908 | 706 | 11× |
| 2 substitutions | 5,804 | 1,694 | 3.4× |
| 3 substitutions | 3,960 | 2,721 | 1.5× |
| > 3 | 8,815 | 21,606 | 0.4× |

Read the ratio column, not the counts: three substitutions from a real protein sounds like an
explanation and is not, because a scrambled peptide achieves it almost as often. That collapse is why
the ring stops at one substitution and otherwise requires a ten-residue exact run.

---

## How the numbers were made

**Identification.** Peptides are DIA identifications at q ≤ 0.01, from a spectral library predicted
from the candidate sequences. Counts throughout are unique, cohort-level, I/L-collapsed sequences.

**Origin assignment (inner ring).** Each confirmed peptide goes to the first source that contains it,
canonical reference first, then a donor's germline-variant proteome, then a donor's antibody
repertoire. Peptides no source contains are `unassigned`.

**Reassignment (outer ring).** The 26,830 unassigned peptides are measured against eight databases:
the SwissProt reference with isoforms, the 18 donor IgBLAST repertoires, UniProt and curated
contaminant sets, OGRDB IG germline (nucleotide, translated in three frames), CHESS isoforms,
nuORFdb non-canonical ORFs, and PeptideAtlas plasma. Three measurements are taken per peptide, each
also over its mass-equivalent variants (880 two-residue swaps; Ile/Leu is handled by normalisation):
presence, substitution distance to an equal-length window capped at 3, and the longest contiguous
exact run. A source **claims** a peptide when it reaches it at **≤ 1 substitution** or shares a
**≥ 10-residue exact run**. Classes are assigned by the same priority the inner ring uses, never by
which source is closest — `nearest` is k-mer seeded and skips over-frequent seeds, so a distance is a
lower bound whose tightness falls as the index grows, and an argmax would let index size choose the
label.

**The null.** Every measurement is repeated on a pseudo-reversed copy of the same pool, which holds
length, residue composition and the cleavage residue fixed. This is a different control from the
search's own target-decoy: that one bounds false peak-group assignment, this one bounds the rate at
which a string lands near a large database by chance. Both are needed, and neither substitutes for the
other.

**Rungs that were measured and refused.** An unanchored mass-equivalent variant (156 against 95) and an
unanchored two- or three-substitution window (the 1.5–3.4× rows of **i**) are not claimed: the null
reaches them nearly as often as the pool does. **Databases that were measured and refused:**
`contaminant_uniprot` and `ncorf_nuorfdb`, whose coincidence rate is only a few fold;
`contaminant_curated`, which beats its null well but whose peptides the reference or a repertoire
reaches first, leaving 151 — caption material, not a wedge; and `observed_plasma`, excluded on
principle rather than on strength, because a peptide list is not a source of protein. That another
laboratory has published the same sequence is independent evidence the peptide is real, not a
statement of where it came from; 715 of the unresolved carry it.

---

## What the figure does not claim

- **The outer ring is not identification.** It is sequence proximity measured after the fact. The hatch
  says so, and no wedge in it should be read as a confirmed assignment.
- **The null bounds coincidence, not correctness.** A pseudo-reversed pool tests whether a string lands
  near a database by chance. It cannot test whether a peptide was read correctly, so the enrichments
  in **d** are floors and must never be quoted as a precision or an FDR.
- **Reproducibility is not correctness for this pool.** The library was predicted from the candidate
  sequences, so an equal-mass misreading reproduces across donors exactly as well as a correct
  sequence. Panel **g** is the demonstration.
- **20.1% unresolved is not 20.1% novel protein.** It is what this second pass could not account for
  with these databases under this rule. Two known gaps sit inside it: IG constant-region allotypes,
  which the V(D)J-only repertoires structurally cannot see, and the digestion enzymes.
- **c is a head, not an accounting.** Twelve genes of 6,695, and the log axis compresses albumin's
  three-fold lead over the next protein.

---

## Provenance

| Input | Path |
|---|---|
| Ladder measurements and null | `runs/plasma/unknown/mass_equiv/unknown_ladder{,_decoy}.parquet` |
| Run parameters | `runs/plasma/unknown/mass_equiv/unknown_ladder_summary.json` |
| Database releases and URLs | `runs/plasma/unknown/fetch_databases.sh` |
| Cohort origin division | `cohort_division.tsv` in the cohort figure-data root |
| Rendered panels | `runs/plasma/panels_gated/` |

Parameters in force: `MAX_MISMATCH = 3`, `ANCHOR_RUN_MIN = 10`, 880 mass-equivalent swaps,
modification tolerance 0.006 Da against 22 curated modifications.

Regenerate the artwork with:

```bash
uv run --frozen python -m experiments.plasma.panels.plasma_composite --panel-dir runs/plasma/panels_gated
```

Per-panel notes, including the supplement panels this figure does not carry, are in
`experiments/plasma/panels/plasma_figure_narrative.py` and are rendered as a browsable report by
`experiments/plasma/panels/unknown_pool_report.py`.
