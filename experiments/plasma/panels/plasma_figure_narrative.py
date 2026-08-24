"""Explain the plasma personal-proteome figure as sections of the one plasma report.

The narrative lives beside the panels it explains so a number cannot drift out of the
prose without the panel it came from being re-rendered in the same command. Panel
rasters are embedded as data URIs: the document has to survive being copied out of the
run directory, and a broken image is worse than a large file.

Nothing here writes a file. ``unknown_pool_report`` owns the one HTML document covering both
plasma analyses and calls :func:`narrative_sections` for the standard half of it, exactly as it
calls ``unknown_pool_layout.layout_sections`` for the composite proposal.

Every hand-written number in the prose below is a measured scientific result. The two provenance
lines that describe the *files* -- when the panels were rendered, and how large the composite is --
are derived from the panels actually read, because a timestamp and a size typed into a constant stop
being true the moment anything re-renders.

The panels keep the manuscript's own white styling, because a figure that is recoloured for a review
page is no longer the figure under review; the page chrome around them belongs to the report.
"""

import base64
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape
from pathlib import Path

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.full_composite import OUTPUT_STEM as CONTACT_SHEET_STEM
from experiments.plasma.panels.plasma_composite import LEGEND_STEMS, PANEL_LETTERS
from experiments.plasma.panels.plasma_composite import OUTPUT_STEM as COMPOSITE_STEM

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# Rendered PNGs that are not data panels and therefore need no note: the two assembled images, which
# are the panels below rearranged, and the two colour keys, which carry no measurement. Every other
# raster in a panel directory is a panel a reader will try to read, so the report refuses to build
# without a note for it.
NON_DATA_STEMS: frozenset[str] = frozenset({COMPOSITE_STEM, CONTACT_SHEET_STEM, *LEGEND_STEMS})

CLAIM = (
    "Plasma carries a person-specific proteome that a reference database cannot see. The "
    "identifiable part of it is antibody variable regions: peptides that DIA-NN or "
    "AlphaNovo identified at 1% FDR, matched against the donor's own BCR repertoire, and "
    "confirmed absent from every other donor's — 226 peptides survive and localize to the "
    "complementarity-determining regions."
)

EVIDENCE_CHAIN: tuple[tuple[str, str], ...] = (
    ("72,903", "non-reference candidate pairs"),
    ("23,347", "in donor's own repertoire"),
    ("238", "donor-specific"),
    ("226", "retained"),
)

# The data provenance of the panels: which result trees they were computed from. Every one of these
# is a fact about an analysis run, not about a file on disk, so none of them can be derived here.
# The two rows that *are* facts about files -- render time and composite size -- are built by
# :func:`_provenance` from the panels themselves.
DATA_PROVENANCE: tuple[tuple[str, str], ...] = (
    (
        "BCR panels",
        "plasma_bcr/results_dia_confirmed_no_pxd006939_ptm_holdout_mass_equiv — AlphaNovo candidates "
        "gated on paired-DIA confirmation at 1% FDR, keyed on the (donor, peptide) pair, matched "
        "against the repertoire under mass-equivalent residue collapse.",
    ),
    (
        "Origin and IG panels",
        "dia_search/lab_cohort_holdout_per_run_mass_equiv — the same mass-equivalent population, "
        "resolved into five origin strata with no genome-search sub-strata.",
    ),
    (
        "Origin donut outer ring, reassignment null and pool panels",
        "runs/plasma/unknown/mass_equiv — the same population's unassigned block, measured against "
        "every searched database and against a pseudo-reversed copy of itself, at ANCHOR_RUN_MIN = "
        "10 and MAX_MISMATCH = 3. The ring, the protein census, the misread family, the distance "
        "ladder and the reassignment null all read these tables, so the ring and the panels that "
        "defend it cannot come from different runs.",
    ),
)


@dataclass(frozen=True, slots=True)
class PanelNote:
    """One panel and the reading it supports.

    Attributes
    ----------
    stem : str
        Panel filename stem, without suffix.
    title : str
        Heading shown above the panel.
    encoding : str
        What the axes, colours and widths mean.
    numbers : tuple[str, ...]
        The counts printed in the panel, spelled out.
    support : str
        The claim the panel carries.
    caveat : str
        What the panel does not show, or where it misleads.
    """

    stem: str
    title: str
    encoding: str
    numbers: tuple[str, ...]
    support: str
    caveat: str


# One note per data panel, keyed by stem. The order a reader meets them in is not this tuple's order:
# it is :data:`ORDER`, which takes the nine lettered panels from `plasma_composite.BLOCKS` and then
# walks :data:`SUPPLEMENT_GROUPS`, so promoting a panel into the figure moves it to the front of the
# document by editing the composite alone. This tuple is listed lettered-first for reading.
PANELS: tuple[PanelNote, ...] = (
    PanelNote(
        stem="plasma_search_yield",
        title="Search yield — what a personalized database buys",
        encoding=(
            "Paired bars. Left axis counts accepted precursor-run identifications, right axis "
            "counts unique peptides. Grey is reference-compatible, blue is AlphaNovo-only. "
            "'No AN' searches the reference FASTA alone; 'With AN' appends donor-specific "
            "AlphaNovo sequences."
        ),
        numbers=(
            "197,092 → 326,583 accepted precursor-run IDs",
            "8,681 → 48,995 unique peptides, of which 40,635 are AlphaNovo-only",
            "Confirmed AlphaNovo peptides per novel FASTA entry: 54.6% median, 50.4-57.7% across 18 donors",
        ),
        support=(
            "Everything downstream is invisible to a reference-only search. Appending predicted "
            "donor sequences multiplies unique peptides by 5.6x, and the added identifications are "
            "not reference-compatible by construction."
        ),
        caveat=(
            "The conversion rate is a per-donor median with novel FASTA entries as the denominator, "
            "so it measures how often a predicted sequence is worth searching for, not precision."
        ),
    ),
    PanelNote(
        stem="plasma_origin_strata_pie",
        title="Peptide origins — what the search assigned, and what its leftovers turn out to be",
        encoding=(
            "Two concentric rings over all 48,995 peptides a paired DIA run confirmed at 1% FDR, "
            "the total in the centre. The inner ring is the search's own verdict: coding sequence, "
            "IG public, IG private, and the block it left unassigned. The outer ring subdivides "
            "that one wedge and nothing else, and is hatched, because it is inferred from sequence "
            "proximity after the search rather than identified by it. Wedge angle and area are the "
            "share of the same 48,995 in both rings, so an outer wedge reads directly against any "
            "inner one; an external connector callout names every wedge and prints its exact count "
            "and percentage, so the sub-percent wedges are readable rather than lost. Inner strata "
            "are assigned by priority -- canonical reference first, then a donor's germline-variant "
            "proteome, then any donor's antibody repertoire -- and the two variant strata (18 "
            "public, 2 private) are folded into coding sequence, so each peptide sits in exactly "
            "one wedge of each ring."
        ),
        numbers=(
            "Inner ring, what the search assigned: coding sequence 8,689 (17.7%); IG public 11,834 "
            "(24.2%); IG private 1,642 (3.4%)",
            "Inner ring, what it left: unassigned by the search 26,830 (54.8%)",
            "Outer ring, that block by proximity: reference proteome 12,202 (24.9% of 48,995, "
            "45.5% of the block); antibody repertoires 4,802 (9.8%, 17.9%); unresolved 9,826 "
            "(20.1%, 36.6%)",
            "Reassigned 17,004 of the 26,830, against 670 of the pseudo-reversed pool: 25x",
            "Total immunoglobulin 18,278 (37.3%), against the 13,476 (27.6%) the search assigned",
        ),
        support=(
            "The outer ring changes what the figure's largest stratum is. What the search could not "
            "place is not one block of unknown protein: 17,004 of those 26,830 peptides sit within "
            "reach of the reference proteome or of a donor's own antibody repertoire, at rates the "
            "pseudo-reversed pool reaches 25 times less often. The largest single stratum left is "
            "unresolved, at 20.1%, and the largest identified block is antibody — 37.3% of every "
            "confirmed peptide against 17.7% coding sequence. The personal fraction is not a "
            "rounding error on a reference-dominated search; it is the larger part of the figure."
        ),
        caveat=(
            "The outer ring is inference, which is what the hatching says: a peptide is claimed by "
            "a source class when some member database reaches it at no more than one substitution, "
            "or shares a contiguous exact run of ten residues with it. Neither is an "
            "identification, and the class is assigned by priority -- reference proteome, then "
            "donor antibody repertoire -- never by which source is closest, because the distance is "
            "k-mer seeded and is therefore a lower bound whose tightness falls as the index grows. "
            "The ring claims 17,004 and not more because two measured rungs are refused, the "
            "pseudo-reversed pool reaching them nearly as often as the pool does: an unanchored "
            "mass-equivalent variant, and an unanchored two- or three-substitution window. Four "
            "databases are refused as well. `contaminant_uniprot` and `ncorf_nuorfdb` coincide with "
            "the null at only a few fold. `contaminant_curated` beats its null well, but the "
            "reference or a repertoire reaches almost everything it would claim first, leaving 151 "
            "peptides — caption material, not a wedge. `observed_plasma` is excluded on principle "
            "rather than on strength: it is a list of peptides, not a source of protein, so another "
            "lab having published the sequence is independent evidence that the peptide is real, "
            "not a statement of where it came from (715 of the unresolved carry it). 'Unassigned by "
            "the search' stays a statement about the databases searched, not a claim that a peptide "
            "is absent from the genome."
        ),
    ),
    PanelNote(
        stem="unknown_protein_census",
        title="Whose protein the near misses are — the plasma abundance ranking",
        encoding=(
            "Twelve horizontal bars, one per gene, largest at the top. Y is the gene of the "
            "reference entry carrying that peptide's longest exact run; X is 'Peptides misreading "
            "the protein, of 17,582 named near misses (log scale)', and every bar prints its raw "
            "count as text and no percentage, so the magnitude a log axis gives up stays on the row "
            "that lost it. The axis is logarithmic because albumin holds 2,059 of these peptides "
            "and the twelfth row 180: bounded by albumin, a linear axis draws everything below the "
            "third row as a stub. Twelve rows is what the cell holds rather than a depth the data "
            "chose -- the one-line header and two-line x label leave 89.2 pt of axes, a 7.43 pt "
            "pitch against 5 pt gene symbols, which is where a label still keeps half its own "
            "height clear of its neighbours; thirteen rows start closing that gap and sixteen "
            "render as one block. Bars carry the reference proteome's slate rather than the pool "
            "grey, because a bar here is a protein and not a share of the pool."
        ),
        numbers=(
            "17,672 peptides sit one to three substitutions from a searched source",
            "17,582 of them name a reference entry and enter the census; they resolve to 6,695 genes",
            "Header: 'Top 12 of 6,695 proteins misread'",
            "The twelve drawn: ALB 2,059; TF 671; FGA 588; IGHG1 366; SERPINA1 270; A2M 268; FGB "
            "253; HP 241; C3 231; APOA1 200; FGG 182; IGG1 180",
            "Albumin leads with 2,059 of the 17,582, which is 11.7% — derived here, not printed on the panel",
        ),
        support=(
            "This is the fingerprint of the mechanism the donut's outer ring names. Novel protein "
            "would scatter over the proteome; these peptides queue up in the abundance ranking of "
            "plasma instead — albumin, transferrin, the three fibrinogen chains, the "
            "immunoglobulin constant regions — the species with the most spectra and the hardest "
            "sequences to read. A discovery list does not look like the plasma abundance ranking."
        ),
        caveat=(
            "A gene here is where the longest exact run points, not a protein identification: a run "
            "is a sequence argument, and a peptide can share one with an abundant protein without "
            "having come from it. Peptides whose run was seeded by a capped window name no entry, "
            "and they leave the census and its denominator together, which is why the panel counts "
            "against 17,582 rather than all 17,672 near misses. Two properties of the drawing: the "
            "logarithmic axis compresses the ranking it shows -- albumin carries eleven times the "
            "twelfth row's peptides and its bar is under twice as long, which is why each count is "
            "printed -- and twelve of 6,695 genes is the head of a long tail, so the panel ranks "
            "the mechanism's biggest contributors rather than accounting for the 17,582."
        ),
    ),
    PanelNote(
        stem="unknown_reassignment_null",
        title="The outer ring against its null — how often a scrambled pool would claim the same",
        encoding=(
            "One bar per source class the donut's outer ring claims, on a logarithmic count axis "
            "over the same 26,830 peptides the ring divides, each bar in that class's own ring "
            "colour so a wedge and the bar defending it read as one thing. The pseudo-reversed "
            "pool's count is a mark drawn across each bar in the text colour rather than a second "
            "bar: the magenta that means 'unsupported by the evidence' is already spent in this "
            "figure on the invented residues of the misread family, and a 27.45 mm cell has no "
            "band for a paired bar and its label. The trailing text gives the claimed count and "
            "the enrichment, the caption under each mark gives the null's count, and only the top "
            "row names the null in full. Unresolved is not drawn: it is what no class reached, so "
            "it asserts nothing a scrambled pool could be asked to match."
        ),
        numbers=(
            "Reference proteome: 12,202 claimed, against 618 of the pseudo-reversed pool — 20x",
            "Donor repertoires: 4,802 claimed, against 52 — 92x",
            "Both classes together: 17,004 of the 26,830 unassigned peptides, against 670 — 25x",
        ),
        support=(
            "The outer ring is inference, and this is the only printed control it has anywhere in "
            "the figure. Under a pool that holds every peptide's length, composition and cleavage "
            "residue fixed, the same rule against the same databases claims 618 peptides for the "
            "reference proteome and 52 for the repertoires, so the ring's 12,202 and 4,802 are not "
            "an arithmetic property of how large those databases are."
        ),
        caveat=(
            "This panel bounds coincidence, not correctness. A pseudo-reversed pool answers one "
            "question — how often a string of this length and composition lands within the claim "
            "rule's reach of some database by chance — and it cannot answer whether the peptide was "
            "read correctly, because reversing a sequence does not produce a spectrum. So the "
            "enrichment is a floor on how much of the ring is not coincidence, and it must never be "
            "quoted as a precision, a false-discovery rate, or a per-peptide confidence. Two "
            "further limits: reversal keeps the C-terminal residue, which keeps the cleavage "
            "specificity every searched database shares and makes this a conservative null rather "
            "than a random one, and the distances behind both bars are k-mer seeded lower bounds, "
            "which the pool and its null are subject to alike."
        ),
    ),
    PanelNote(
        stem="ig_donor_spread",
        title="IG donor spread — the antibody signal has two populations",
        encoding=(
            "Histogram. X is the number of donor repertoires carrying the peptide, 1 to 18. Y "
            "counts IG-origin peptides. The pink bar at x = 1 is the private component."
        ),
        numbers=(
            "13,476 IG-origin peptides",
            "1,642 occur in exactly one donor repertoire",
            "3,603 occur in all 18; 11,834 are public",
        ),
        support=(
            "The distribution is bimodal, not a gradient: a large germline-shared mass at 18 "
            "donors and a private tail at one. Only the tail can carry personal identity."
        ),
        caveat=(
            "'Private' means absent from the other 17 sequenced repertoires, not absent from the "
            "population. The count is a property of this 18-donor panel. The denominator is what "
            "the search assigned to a repertoire; the 4,802 peptides the donut's outer ring "
            "reassigns to the repertoires are not in this histogram, because the search never "
            "matched them and they have no donor spread to plot."
        ),
    ),
    PanelNote(
        stem="plasma_ig_by_donor",
        title="IG per donor — every donor contributes, and every donor has private hits",
        encoding=(
            "Pink bars on the left axis count the private IG peptides that donor's repertoire "
            "alone carries; the teal line on the right axis counts the public ones it shares "
            "with at least one other donor. Two axes because public outnumbers private by "
            "roughly fifty to one per donor -- stacked or grouped on one scale, every private "
            "bar would be a hairline. Donor ticks are every third donor; the bars are all 18. A "
            "public peptide is counted once per donor carrying it, so the teal series sums to "
            "donor incidences rather than to the 11,834 distinct public peptides."
        ),
        numbers=(
            "Private per donor: 32 (Ind8) to 190 (Ind2), median 76 -- no donor at zero",
            "Public per donor: 6,128 to 8,885",
            "Private is 0.5% to 2.1% of a donor's own IG total",
            "1,642 private and 11,834 distinct public peptides cohort-wide",
        ),
        support=(
            "Every one of the 18 donors carries at least one private IG peptide that a DIA run "
            "confirmed — 32 to 190 per donor, median 76, against 6,128 to 8,885 public — so the "
            "personal antibody signal is a property of the whole cohort rather than of a few "
            "unusually well-sequenced people. This is the panel that says the private tail the "
            "donor-spread histogram draws is not carried by two or three donors, which is a claim "
            "a cohort-wide histogram cannot make."
        ),
        caveat=(
            "The near-flat public line is the germline framework everyone shares; it carries no "
            "personal information. Per-donor private counts track repertoire sequencing depth, "
            "so their ranking is not a biological ordering of donors. The panel says a private "
            "peptide exists in each donor's repertoire, not that it was detected in that donor's "
            "own plasma: owner concordance is a separate measurement, drawn by the private-IG "
            "owner-detector matrix."
        ),
    ),
    PanelNote(
        stem="unknown_misread_family",
        title="The mechanism on one anchor — a family of misspellings",
        encoding=(
            "One row per pool peptide in a single anchor family, residues aligned on the shared "
            "terminus. Grey cells lie inside an exact run of at least five residues that one "
            "reference protein spells; the pale magenta cells are where the de novo call diverges. "
            "The trailing text gives the donors and PSMs behind each peptide, and rows are ordered "
            "by donor breadth. The family is selected by size, not curated."
        ),
        numbers=(
            "Albumin's five anchors alone carry 2,470 pool peptides",
            "The largest single family is 833 peptides on the albumin anchor ADFVESK",
            "Eight peptides in 18/18 donors are all misreads of one lambda junction peptide, LTVLGQPK",
            "Pool peptides nest at an internal K/R 66-fold less often than reference-matching ones",
        ),
        support=(
            "This is the donut's outer ring at single-peptide resolution, and it is why the pool is "
            "large without being novel. One abundant, hard-to-sequence precursor manufactures a "
            "whole family of wrong spellings, and because the spectral library is predicted from "
            "the candidate sequences themselves, each wrong spelling gets a well-formed library "
            "entry and its own independent chance of acceptance. Reproducibility does not rescue "
            "them: the eight misreads of one lambda peptide are each identified in all 18 donors."
        ),
        caveat=(
            "A shared run is a sequence argument, not a spectral one: it shows the family shares a "
            "run with one protein, not that a given spectrum was mis-sequenced. Deciding an "
            "individual case needs site-determining fragment ions. The five-residue run shaded here "
            "is this panel's drawing unit, chosen so the anchor reads as one block; the ten-residue "
            "run the donut's ring claims on is a different and much stricter threshold."
        ),
    ),
    PanelNote(
        stem="plasma_bcr_imgt_coverage",
        title="Antibody-domain coverage — the peptides sit in the hypervariable regions",
        encoding=(
            "Stacked coverage over IMGT V-DOMAIN positions 1 to 128, coloured by antibody locus. "
            "The strip above marks the framework and CDR boundaries and the V, junction and J "
            "segments. D is drawn nested inside the junction: it is a gene rather than a domain "
            "region, so it has no coordinates in this frame, and its span here is measured from "
            "the reads instead of defined."
        ),
        numbers=(
            "164 of 226 retained peptides carry a fully annotated donor read and place on the frame",
            "Coverage peaks across CDR2 and the CDR3 junction, not framework",
            "Consensus region assignment: 128 CDR, 42 framework, 56 uncertain",
        ),
        support=(
            "Personal sequence has to come from somatic mutation and junctional diversity. The "
            "retained peptides concentrate exactly there, which is what separates them from a "
            "germline artefact."
        ),
        caveat=(
            "Placement needs a read with every framework and CDR boundary annotated; 62 peptides "
            "have no such read and are absent from this panel. The junction bracket is the IMGT "
            "window 105-117 rather than a measurement: D is a gene with no coordinates in this "
            "frame, and the AIRR records the pools were built from cannot place it. It is "
            "heavy-chain only -- 137 of the 226 peptides are IGK or IGL, which recombine V to J "
            "and have no D at all."
        ),
    ),
    PanelNote(
        stem="unknown_explanation_ladder",
        title="The distance ladder the ring's claim rule was chosen from",
        encoding=(
            "One row per distance category, closest first, over the 26,830 peptides the search left "
            "unassigned. X is peptides on a logarithmic axis, because the extremes differ by three "
            "orders of magnitude. Grey is the observed pool and magenta the same measurement on a "
            "pseudo-reversed copy of it -- every peptide reversed except its C-terminal residue, "
            "which holds length, composition and the cleavage residue, and therefore holds the "
            "opportunity for the coincidence being measured. Both bars carry their exact count. "
            "Zero distance is split into a verbatim hit and a mass-equivalent rewrite, because the "
            "two are not equal evidence. Distance is searched over each peptide and every string one "
            "mass-equivalent substitution away, so a category is reachable by a rewrite as well as "
            "by an exact window."
        ),
        numbers=(
            "26,830 peptides, the block the search left unassigned, enter the measurement",
            "187 occur verbatim in a source never searched, against 8 of the null: 23x",
            "156 need a mass-equivalent rewrite, against 95 of the null: 1.6x",
            "7,908 sit one substitution out against 706 (11x); 5,804 two against 1,694 (3.4x); "
            "3,960 three against 2,721 (1.5x)",
            "8,815 (32.9%) are further than three from every source, against 21,606 (80.5%) of the null",
        ),
        support=(
            "This is the measurement the donut's outer ring is built on, and the measurement that "
            "decides which rungs the ring may use. Enrichment collapses as the distance grows -- "
            "23x, 11x, 3.4x, 1.5x -- so a two- or three-substitution window is a rung the null "
            "nearly matches, and the ring refuses it. The rungs it keeps are the ones the null "
            "cannot follow. The ring states a conclusion; this panel is where the reader can see "
            "the distance the conclusion was cut at, and why it was cut there rather than one rung "
            "further out."
        ),
        caveat=(
            "Every rung is drawn, including the two the ring refuses, so a count here is not a "
            "claim the figure makes: the 5,804 peptides at two substitutions and the 3,960 at "
            "three are on the panel to show why they are not in the ring. Two properties of the "
            "measurement itself: a distance is k-mer seeded, so it is a lower bound rather than a "
            "certified minimum, and a category is a distance rather than a mechanism -- a peptide "
            "reachable two ways appears only in the closer row."
        ),
    ),
    PanelNote(
        stem="plasma_bcr_retained_by_donor",
        title="Supplement — retained peptides by donor, the effect is cohort-wide",
        encoding=(
            "Stacked bars, one per donor, split by antibody locus. The number above each bar is "
            "that donor's count of unique I/L-collapsed retained peptides."
        ),
        numbers=(
            "226 total across 18 donors: IGH 89, IGK 69, IGL 68",
            "Range 2 (Ind13) to 38 (Ind10); Ind11 contributes 26",
            "Every donor contributes at least one peptide",
        ),
        support=(
            "No single donor drives the result. A per-donor spread this wide with no zeros is what "
            "you expect from a real repertoire depth gradient rather than one contaminated sample."
        ),
        caveat=(
            "Per-donor counts track how deeply each repertoire was sequenced, so the ranking is "
            "not a biological ordering of donors. What is counted here is the 226-peptide retained "
            "set the main figure's antibody-domain track places on the IMGT frame, not the private "
            "IG peptides the main figure's per-donor panel draws: that set is larger by an order "
            "of magnitude and passes no cross-donor evidence filter."
        ),
    ),
    PanelNote(
        stem="unknown_anchor_threshold",
        title="Supplement — why the claim rule is keyed on run length, and whose protein it finds",
        encoding=(
            "Left: the whole pool cut by the longest contiguous run of residues any searched source "
            "spells exactly, banded around the ten-residue threshold the claim rule uses, drawn "
            "against the same measurement on the pseudo-reversed null. Bars are shares of their own "
            "pool so the two are comparable; counts are printed. Right: for the peptides carrying a "
            "run of at least ten, the reference protein that run belongs to, as a share of that "
            "subset."
        ),
        numbers=(
            "15,043 of 26,830 (56.1%) carry an exact run of >= 10; the null manages 201 (0.7%)",
            "6,197 carry a run of >= 13, which the null reaches for 1 of 26,830 peptides",
            "Below the threshold the null dominates: 49.7% at <= 7 and 49.6% at 8-9, against 13.9% "
            "and 30.0% of the pool",
            "Albumin carries 19.1% of the anchored set, serotransferrin 6.8%, IGHG1 4.4%",
        ),
        support=(
            "This is the evidence for the run length the claim rule uses. Coverage fractions are "
            "awarded for runs of five and the null's own longest run is routinely seven, so a "
            "fraction built on short seeds cannot separate a misread from a coincidence. Run length "
            "can, and past ten residues it separates almost completely: 15,043 peptides against 201 "
            "of the null. It also puts the anchored set on exactly the proteins the rest of the "
            "analysis names -- albumin, transferrin and the immunoglobulin constant regions, the "
            "most abundant and hardest-to-sequence species in plasma."
        ),
        caveat=(
            "The claim rule has two halves and the main figure draws one of them: the distance "
            "ladder is there, this run-length threshold is here, because two main-figure cells "
            "arguing for one rule asked the reader to certify the same decision twice. Its "
            "right-hand ranking is the protein census's claim on a different denominator, which is "
            "the other reason it is the half that moved. A shared run is also a sequence argument, "
            "not a spectral one: it identifies the protein a family sits on, not which spectrum "
            "was mis-sequenced."
        ),
    ),
    PanelNote(
        stem="plasma_bcr_validation_funnel",
        title="Supplement — BCR evidence filter, where the candidates go",
        encoding=(
            "Each bar is the share of donor-peptide pairs kept from the row above; grey is the "
            "share discarded. The bold number on the right is the count remaining, the muted "
            "number is the count removed at that step. Bars are conditional retention, so they "
            "carry no absolute scale."
        ),
        numbers=(
            "72,903 non-reference candidate (donor, peptide) pairs",
            "23,347 found in the donor's own repertoire (-49,556, 68.0%)",
            "238 absent from the 17 other repertoires (-23,109, 99.0%)",
            "226 after the length >= 9 aa and cRAP contaminant screens (-12, 5.0%)",
        ),
        support=(
            "Cross-donor uniqueness is the step that does the work, discarding 99.0% of "
            "repertoire matches: framework sequence is germline and therefore shared, so almost "
            "nothing that matches one repertoire fails to match the others."
        ),
        caveat=(
            "72,903 is the DIA-confirmed candidate population: every (donor, peptide) pair a "
            "paired DIA run independently identified at 1% FDR in the same donor. Row 1 shows a "
            "full bar because it is the denominator; row 4 keeps all but the 12 peptides shorter "
            "than the 9-aa screening floor, and cRAP itself removes none."
        ),
    ),
    PanelNote(
        stem="plasma_all_peptide_sample_distance_matrix",
        title="Supplement — Neat/SPEC grid, the donor not the preparation separates samples",
        encoding=(
            "36 x 36 square: both axes are the plasma samples in donor order with each donor's "
            "two preparations adjacent, so every donor occupies a 2 x 2 block that the white grid "
            "separates. Colour is the all-peptide Jaccard distance, stretched to this cohort's "
            "observed range (25-70%) rather than the full 0-1 range, so the paired-preparation "
            "cells read as visibly lighter than the rest of their row instead of blending into a "
            "narrow band of dark blue. The colorbar line marks the empirical midpoint between the "
            "worst paired-preparation distance and the best different-donor distance. Pink cells "
            "are the paired preparations. Individual samples carry no tick label: 36 of them "
            "across a 45.7 mm cell cannot be labelled inside the 5-7 pt band, and the claim here "
            "is the diagonal pattern rather than a per-sample lookup."
        ),
        numbers=(
            "All 36 samples have their own other preparation as their nearest neighbour, with no exception",
            "Paired preparations: median 27.9%, range 24.8-39.5%",
            "Different donors: median 62.6%, range 53.8-70.1%",
            "The ranges do not overlap: 39.5% at worst within a donor against 53.8% at closest between donors",
        ),
        support=(
            "Preparation is not what makes two plasma samples differ — the donor is. Neat and SPEC "
            "of one person are closer to each other than either is to any of the other 34 samples, "
            "so the peptide sets are person-specific at the whole-proteome level before any "
            "antibody analysis is applied."
        ),
        caveat=(
            "Jaccard is presence/absence, so a peptide seen once counts like one seen in every "
            "run, and every distance shrinks as identification depth grows. It measures set "
            "overlap, not quantitative agreement."
        ),
    ),
    PanelNote(
        stem="plasma_bcr_depth_specificity",
        title="Supplement — deeper sequencing removes apparent specificity",
        encoding=(
            "Log x axis is the mean realized number of productive repertoire records per donor. "
            "The teal left axis counts own-repertoire hits, the pink right axis counts candidates "
            "found only in the matched donor's repertoire. The dashed line marks the 50,000-record "
            "analysis."
        ),
        numbers=(
            "Own-repertoire hits rise from 4,832 at 2,000 records to 20,214 at full depth (mean 2.82M records)",
            "Own-repertoire-only candidates peak at 371 near 100,000 records",
            "They fall to 226 at full depth",
        ),
        support=(
            "Donor specificity decreases as the repertoire is sequenced more deeply, which is the "
            "direction that argues against a shallow-sampling artefact. 226 is a floor, not a peak."
        ),
        caveat=(
            "The number is depth-dependent, so it only means something quoted with its depth. A "
            "shallower cohort would report a larger, weaker set."
        ),
    ),
    PanelNote(
        stem="plasma_private_ig_owner_heatmap",
        title="Supplement — the private IG signal tracks the person",
        encoding=(
            "Matrix. X is the plasma donor in which the peptide was detected, Y is the donor whose "
            "repertoire contains it, colour is the number of peptides. Red outlines mark the "
            "diagonal, where detector and repertoire owner are the same person."
        ),
        numbers=(
            "1,925 owner-detector events across the private IG peptides",
            "250 on the diagonal (13.0%) against 110.3 expected from the row and column totals: 2.27-fold",
            "The diagonal is the row maximum for 11 of 18 donors",
        ),
        support=(
            "A private antibody peptide is enriched in the plasma of the person whose repertoire "
            "encodes it. Batch structure or a shared contaminant would not concentrate on the "
            "diagonal. This is the measurement the main figure's per-donor panel does not make: "
            "that panel counts a donor's private peptides, this one asks in whose plasma they land."
        ),
        caveat=(
            "87% of events are off-diagonal. This is an enrichment, not identification of an "
            "individual from their plasma."
        ),
    ),
    PanelNote(
        stem="plasma_private_ig_by_donor",
        title="Supplement — every donor carries private IG, across a six-fold range",
        encoding=(
            "Stacked bars, one per donor, of the private IG peptides that donor's repertoire "
            "uniquely carries. The pink base is the subset detected in that donor's own plasma; "
            "the grey remainder was detected only in other donors' plasma. The number above each "
            "bar is the donor's total. Counts, not rates -- the per-donor own-detection rate is "
            "the subject of the owner-concordance panel, computed on the singleton-detected "
            "subset, and a second rate on this wider denominator would read as contradicting it."
        ),
        numbers=(
            "1,642 private IG peptides across all 18 donors, with no donor at zero",
            "Range 32 (Ind8) to 190 (Ind2), median 76 -- a 5.9-fold spread",
            "250 (15.2%) were detected in their own owner's plasma",
            "Ind10 carries the largest own-plasma share: 42 of its 137",
        ),
        support=(
            "The private antibody signal is not carried by a handful of donors. Every one of the "
            "18 contributes, and every one has at least some of its private peptides show up in "
            "its own plasma, so the cohort-level enrichment is not an artefact of one or two "
            "unusually well-sequenced people."
        ),
        caveat=(
            "The per-donor total tracks how deeply that donor's repertoire was sequenced, so the "
            "ranking is not a biological ordering. 'Private' also means absent from the other 17 "
            "sequenced repertoires, not absent from the population. These are the same per-donor "
            "private counts the main figure's per-donor panel draws against each donor's public "
            "total; the split here is by whose plasma the peptide turned up in, which is the "
            "question a public series cannot address."
        ),
    ),
    PanelNote(
        stem="plasma_prep_replication",
        title="Supplement — paired-preparation replication, the ceiling on every detection rate",
        encoding=(
            "One point per donor. Y is the donor, X is the Jaccard similarity between that donor's "
            "Neat and SPEC peptide sets, drawn on [0, 1] and read as a percentage. The dashed "
            "vertical line is the median across the 18 donors."
        ),
        numbers=(
            "Median 71.8% of a donor's own Neat/SPEC peptide union is shared by both preparations",
            "Range 61.5% to 75.2% across the 18 donors",
        ),
        support=(
            "This is the detection ceiling every concordance rate in the document is measured "
            "against. Two preparations of one person's plasma agree on about seven peptides in ten, "
            "so a single plasma sample misses roughly a quarter of what its own replicate finds, and "
            "an owner-detection rate cannot approach 100% however specific the underlying signal is."
        ),
        caveat=(
            "Jaccard is presence/absence, so a peptide identified once counts like one identified in "
            "every run and the similarity rises with identification depth: this is a property of this "
            "search, not of plasma. It is also a within-donor number and says nothing about how far "
            "apart two donors are -- that is the sample-distance matrix. And with one Neat/SPEC pair "
            "per donor the disagreement cannot be split into preparation chemistry and run-to-run "
            "sampling, so the panel bounds replication without explaining it."
        ),
    ),
    PanelNote(
        stem="plasma_alphanovo_confirmation_curve",
        title="Supplement — does the de novo score rank candidates a DIA run will confirm",
        encoding=(
            "X is the fraction of appended candidates retained after ranking within each donor by "
            "prediction_score_max, so the left edge is the top-scoring few and the right edge is "
            "every candidate. Y is the donor-macro mean fraction independently confirmed at 1% "
            "DIA-NN FDR in either preparation. The green band is a pointwise 95% donor-bootstrap "
            "interval from 10,000 draws; the dashed line is the all-candidate rate. Candidates and "
            "DIA peptides are matched by I/L-collapsed identity, not by mass equivalence."
        ),
        numbers=(
            "156,891 donor-candidate pairs were appended to a search FASTA and enter the curve",
            "Confirmation rate 83.1% for the top-scoring 25%, 70.7% at 50% coverage, 47.5% at full coverage",
        ),
        support=(
            "The de novo score carries real information about whether a paired DIA run will confirm "
            "a candidate: the rate falls monotonically from 83.1% to 47.5% as the cut is relaxed. "
            "Coverage is therefore a lever, and the searches this figure rests on were run at full "
            "coverage, which is the least favourable point on the curve."
        ),
        caveat=(
            "DIA confirmation is orthogonal support, not truth. Both searches read the same spectra, "
            "so a systematically mis-sequenced peptide confirms itself -- which is exactly the "
            "failure mode the unexplained-pool panels measure -- and no rate here is a false "
            "discovery rate. The denominator is appended candidates, so the curve says nothing about "
            "the sequences the canonical-FASTA screen refused to append. Rates are donor-macro "
            "means, so a donor with few appended candidates weighs as much as one with many, and the "
            "bootstrap band resamples those 18 donors rather than testing a null."
        ),
    ),
    PanelNote(
        stem="plasma_origin_rarefaction",
        title="Supplement — no origin stratum is saturated at 18 donors",
        encoding=(
            "X is donors accumulated in random order. Y is the cumulative number of distinct "
            "I/L-collapsed peptides on a logarithmic axis, one line per primary origin. Lines are "
            "medians over 10,000 random donor orders and the bands are the 2.5th to 97.5th "
            "percentiles of those orders; the key gives each stratum's fixed 18-donor richness."
        ),
        numbers=(
            "Union at 18 donors: 8,527 reference-CDS, 9,339 public-IG, 1,622 private-IG, 15 "
            "CDS-variant, 30,838 initially unassigned",
            "Median peptides the eighteenth donor still adds: 85, 293, 75, 0 and 1,441 respectively",
        ),
        support=(
            "Every stratum is still growing at the last donor, and the two still growing fastest are "
            "private IG and the unassigned block. The personal fraction of this cohort is bounded by "
            "how many people were sequenced, not by how deeply they were searched, so 18 donors is a "
            "floor on it rather than an estimate of it."
        ),
        caveat=(
            "The bands are sampling-order intervals: they describe how much the curve moves when the "
            "same 18 donors are permuted, so they are neither confidence intervals nor a null, and "
            "nothing here extrapolates to a nineteenth donor. The strata are the search's own "
            "pre-reassignment verdict on donor-peptide unions, so the 30,838 unassigned here is not "
            "the 26,830 cohort-unique peptides the pool analysis froze on and the two must not be "
            "quoted as one number. A median increment of 0 is what a 15-peptide stratum looks like, "
            "not evidence that CDS variants are exhausted."
        ),
    ),
    PanelNote(
        stem="plasma_origin_prep_complementarity",
        title="Supplement — the two preparations are complementary differently in each origin",
        encoding=(
            "X is molecular origin. Each bar is a 100% stack partitioning the donor-macro mean "
            "within-donor Neat/SPEC union into Neat-only, both, and SPEC-only. Labels above the bars "
            "are the exact I/L-collapsed donor-peptide union counts over all 18 donors; identity "
            "here is not mass-equivalent."
        ),
        numbers=(
            "Both preparations recover the same peptide in 90.7% of public-IG and 90.2% of private-IG unions",
            "SPEC alone contributes 22.0% of reference-CDS pairs; Neat alone contributes 27.3% of unassigned pairs",
            "The CDS-variant bar stands on 96 donor-peptide pairs from only 15 distinct peptides",
        ),
        support=(
            "Which preparation adds a peptide depends on where the peptide came from: the two agree "
            "on nine antibody peptides in ten but diverge on coding sequence and on the unassigned "
            "block, in opposite directions. Dropping either preparation would therefore shift the "
            "origin composition of the cohort, not merely shrink it."
        ),
        caveat=(
            "Every bar is 100% wide, so the panel carries no absolute scale: the unassigned bar and "
            "the CDS-variant bar look equally substantial while standing on tens of thousands of "
            "pairs and on 96. The shares are donor-macro means, so a shallow donor weighs like a "
            "deep one. Identity is I/L-collapsed but not mass-equivalent, a stricter match than the "
            "pool analysis uses, so 'both' is a lower bound. And a preparation-only pair says the "
            "other preparation did not identify that peptide, which mixes abundance, interference "
            "and chance -- the panel separates none of them."
        ),
    ),
    PanelNote(
        stem="plasma_dia_confirmed_origins",
        title="Supplement — the origin strata as counts, before any reassignment",
        encoding=(
            "One horizontal bar per origin stratum over all 48,995 peptides confirmed at 1% DIA-NN "
            "FDR, largest at the top. X is the peptide count on a linear axis and the label beside "
            "each bar repeats it with its share of 48,995. Strata are assigned by priority -- "
            "reference proteome, then germline-variant proteome, then any donor's antibody "
            "repertoire -- so each peptide appears in exactly one bar."
        ),
        numbers=(
            "Immunoglobulin 13,476 (11,834 public + 1,642 private) against 8,669 reference CDS",
            "The largest single bar is what the search left unassigned: 26,830 (54.8%)",
            "20 peptides fall in the germline-variant strata (18 public, 2 private)",
        ),
        support=(
            "The origin donut's inner ring on a linear count axis, where the strata can be compared "
            "without reading angles: antibody repertoires explain more DIA-confirmed peptides than "
            "the reference proteome does, and the single largest block is the one the search could "
            "not place at all."
        ),
        caveat=(
            "These are the search's own verdicts before any reassignment, so the 26,830 bar is not a "
            "claim about novel protein -- the pool panels are what take it apart, and they conclude "
            "the opposite. Priority assignment means a peptide a repertoire and the reference both "
            "spell is counted as reference only, so the IG count is a floor and the CDS count a "
            "ceiling. This is the same population as the donut, drawn differently, so it is not "
            "independent corroboration of it."
        ),
    ),
    PanelNote(
        stem="plasma_alphanovo_origin_flow",
        title="Supplement — the de novo funnel, from predicted sequence to confirmed origin",
        encoding=(
            "No numeric axes. Columns are processing stages, left to right: cohort-unique AlphaNovo "
            "sequence, appended or refused by the canonical-FASTA screen, confirmed or not confirmed "
            "in paired DIA, and the origin of the confirmed ones. Ribbon width is linear in peptide "
            "count and every node prints its exact count."
        ),
        numbers=(
            "102,598 cohort-unique I/L-collapsed AlphaNovo sequences enter the flow",
            "87,559 (85.3%) were appended to at least one donor FASTA",
            "40,537 (39.5%) were confirmed by a paired DIA run",
            "Confirmed origins run unassigned, then IG public, canonical reference, IG private; the "
            "13 CDS-variant peptides are a footnote rather than a ribbon",
        ),
        support=(
            "This is the arm the bridging section reconciles. Only 40,537 of 102,598 predicted "
            "sequences were independently confirmed, which is why this flow's terminal unassigned "
            "block is smaller than the 26,830 the pool analysis was frozen on: the flow draws the "
            "confirmed part of that block and the pool panels draw all of it."
        ),
        caveat=(
            "Ribbon width is linear, so a stratum of 13 peptides is thinner than a hairline and only "
            "the footnote carries it. Neither negative branch is evidence against a sequence: 'not "
            "appended' is a decision of the canonical-FASTA screen, and 'not confirmed' means no "
            "paired DIA run identified it, which is absent orthogonal support rather than a "
            "refutation. Confirmation is two searches agreeing on the same spectra, so it cannot "
            "detect a misread both searches share."
        ),
    ),
    PanelNote(
        stem="unknown_source_reach",
        title="Supplement — how far each searched database reaches into the pool, against its own coincidence rate",
        encoding=(
            "One row per searched database, widest reach at the top. X is the share of the 26,830 "
            "unassigned peptides within three substitutions of that database; grey is the observed "
            "pool and magenta the pseudo-reversed null, and the trailing text prints both "
            "percentages and their ratio. The reference and repertoire rows start at one "
            "substitution rather than zero, because an exact hit in either would have kept the "
            "peptide out of this pool in the first place."
        ),
        numbers=(
            "Public plasma data 57.2% against 4.0% of the null (14x); reference proteome 46.3% "
            "against 14.2% (3x); CHESS isoforms 43.5% against 14.5% (3x)",
            "Donor repertoires 29.7% against 2.5% (12x); contaminant proteomes 19.9% against 13.0% (2x)",
            "Non-canonical ORFs 16.8% against 11.9% (1x); curated contaminants 13.8% against 0.7% "
            "(19x); IG germline 11.5% against 0.2% (63x)",
        ),
        support=(
            "Reach and specificity are different quantities, and this is where they come apart. The "
            "non-canonical ORF set reaches 16.8% of the pool and its own scrambled control reaches "
            "11.9%, so almost all of that reach is coincidence; the IG germline set reaches less "
            "than a tenth of the pool but does so 63 times more often than chance. A database that "
            "explains a large share of the pool is not thereby the database that explains it."
        ),
        caveat=(
            "Every row is a three-substitution window, which is deliberately looser than the rung "
            "the donut's outer ring is allowed to claim on, so a reach here is not a reassignment: "
            "the ring reads only the closest rungs of the ladder. Rows are not exclusive and do not "
            "sum -- a peptide within reach of four databases appears in four rows -- and the ratio "
            "is a count ratio, printed to whole numbers, so a printed 1x can be any weak "
            "enrichment. Distances are k-mer seeded lower bounds, which flatters every row equally. "
            "The public-plasma row is the widest on the panel and is still refused as a wedge of the "
            "ring on principle: a peptide list is evidence a sequence is real, not a source of "
            "protein it could have come from."
        ),
    ),
    PanelNote(
        stem="unknown_distance_profile",
        title="Supplement — enrichment against the null falls with every extra substitution",
        encoding=(
            "X is the number of substitutions to the closest equal-length window, searched over each "
            "peptide and every string one mass-equivalent substitution away. Y is the share of the "
            "26,830 unassigned peptides. Bars are grouped reference proteome, donor repertoires and "
            "nearest of any source, each immediately followed by its pseudo-reversed null in "
            "magenta, and every bar prints its own percentage."
        ),
        numbers=(
            "One substitution: reference 13.4% against 1.7%; repertoires 14.3% against 0.2%; "
            "nearest of any source 29.5% against 2.6%",
            "Two substitutions: reference 16.6% against 4.6%; repertoires 9.0% against 0.9%; "
            "nearest 21.6% against 6.3%",
            "Three substitutions: reference 16.2% against 7.8%; repertoires 6.5% against 1.5%; "
            "nearest 14.8% against 10.1%",
        ),
        support=(
            "Enrichment collapses monotonically with distance in all three series -- a repertoire "
            "hit at one substitution is roughly ninety times what the null produces and at three "
            "only four times -- which is why the measurement stops at three and why the donut's "
            "outer ring claims at one substitution and refuses two and three."
        ),
        caveat=(
            "Bars are per-rung shares, not cumulative, and the three series are measured "
            "independently, so they cannot be added: a peptide near both the reference and a "
            "repertoire is counted in both groups. The missing zero-substitution rung for reference "
            "and repertoires is bookkeeping, not a finding -- an exact hit there would have left the "
            "peptide out of this pool. Distances are k-mer seeded, so each is a lower bound that can "
            "only put a peptide too close, and the pool and its null are equally flattered by that."
        ),
    ),
    PanelNote(
        stem="unknown_public_evidence",
        title="Supplement — has anyone else ever observed these sequences",
        encoding=(
            "X is the substitution distance to the closest of the 288,930 peptides in the "
            "PeptideAtlas human plasma build, which aggregates 158 datasets and 183.7 million PSMs. "
            "Y counts peptides of the 26,830 the search left unassigned. Grey is the observed pool "
            "and magenta the pseudo-reversed null, and every bar carries its count."
        ),
        numbers=(
            "292 of 26,830 (1.1%) occur verbatim in the plasma build, against 5 of the null: 58x",
            "5,436 sit one substitution away, against 86 of the null: 63x",
            "5,795 at two substitutions against 340; 3,835 at three against 639",
        ),
        support=(
            "The pool is not a backlog of sequences the field has been missing: barely one peptide "
            "in a hundred has ever been reported in any human plasma dataset. What the pool is full "
            "of instead is sequences one residue away from one that has -- 5,436 of them, at 63 "
            "times the null rate -- which is the same statement the distance ladder makes, made "
            "against a database of observations rather than of proteins."
        ),
        caveat=(
            "A hit here says a sequence has been seen, not where it came from, which is exactly why "
            "public observation is refused as a wedge of the donut's outer ring however strong its "
            "enrichment. A miss is equally weak in the other direction: the build covers the "
            "datasets it aggregates at the depths they reached, so absence from it is not novelty. "
            "And the near-miss bars share the ladder's construction, so the enrichments bound "
            "coincidence rather than establishing that any individual peptide is a misread of a "
            "published one."
        ),
    ),
    PanelNote(
        stem="unknown_anchor_families",
        title="Supplement — one correctly-read protein region, many wrong completions",
        encoding=(
            "Y is a seven-residue terminal anchor that the reference proteome spells exactly, "
            "labelled with the terminus it occupies and the gene supplying it. X counts the distinct "
            "pool peptides carrying that anchor, and each bar prints its count. Only anchors carried "
            "by at least eight pool peptides are eligible, and the twelve largest are drawn."
        ),
        numbers=(
            "373 anchors clear the eight-peptide floor; the twelve largest are drawn",
            "ADFVESK C-term ALB 833 -- the largest family; SHTVVAR C-term TF 602; VSSASTK C-term IGG1 529",
            "DETYVPK ALB 471; NEETFLK ALB 448; EFNAETF N-term ALB 366; EQLGEYK ALB 352",
            "EGSTVEK IGLC1 241; DYAAPVK IGHV3-15 211; LNNFYPR IGKC 210; STSGGTA IGHG1 182; STSESTA IGHG2 171",
            "The five albumin anchors among the twelve carry 2,470 pool peptides between them",
        ),
        support=(
            "The misread mechanism counted rather than illustrated. One correctly-read seven-residue "
            "terminus of one abundant protein sits at the end of hundreds of distinct accepted "
            "peptides -- 833 of them on a single albumin anchor -- and the anchors are albumin, "
            "transferrin and the immunoglobulin constant regions, the species with the most spectra "
            "in plasma. A list of novel proteins does not concentrate on twelve strings."
        ),
        caveat=(
            "A family is a set of peptides sharing a string, not a set of spectra shown to come from "
            "one precursor: the argument is sequence, and deciding an individual member needs "
            "site-determining fragment ions. Bars count distinct peptides, not PSMs, so a family's "
            "size measures how many wrong spellings were accepted rather than how much signal "
            "supports them. Membership is defined on a peptide's first or last seven residues only, "
            "so a peptide whose correctly-read stretch is internal joins no family and one anchored "
            "at both ends joins two -- the panel therefore undercounts the mechanism it "
            "demonstrates. Twelve of 373 anchors is the head of a long tail."
        ),
    ),
    PanelNote(
        stem="unknown_mass_shift",
        title="Supplement — the substitution masses pile up on chemistry the search did not model",
        encoding=(
            "X is the mass of the observed residue minus the mass of the reference residue it "
            "replaces, binned at 0.02 Da, over the peptides sitting exactly one substitution from "
            "the reference. Upward bars are the observed pool and downward bars the pseudo-reversed "
            "null on the same scale. A label names a modification only where a curated modification "
            "of that mass can occur on that reference residue; a magenta label marks a pile-up where "
            "none can."
        ),
        numbers=(
            "The census covers the 3,596 peptides one substitution from the reference",
            "Deamidated 285 peptides against 0 in the null, median shift 0.984 Da",
            "Methyl 20, Oxidation 16, Formyl 12, Dioxidation 11, Acetyl 2 -- each against 0 in the null",
            "The largest unexplainable pile-up is +57.021 Da, every case G to N or A to Q",
        ),
        support=(
            "Where one substitution separates a pool peptide from the reference, the mass difference "
            "is not spread out: it stacks on chemistry the search did not allow for, and it stacks "
            "there in the pool and never in the null. The +57.021 Da pile-up is exactly a glycine "
            "and falls only on G-to-N and A-to-Q calls, which carbamidomethylation cannot explain "
            "because it is not sanctioned on either residue -- a residue-merge artefact, not a "
            "modified peptide."
        ),
        caveat=(
            "A coincident mass is not an identified modification. The panel names what could account "
            "for a shift on that residue and never what was present, and no spectrum is examined: "
            "these are sequence-level differences, so a labelled bar is a hypothesis about the "
            "search space rather than a localised modification. The census is also a slice of the "
            "pool -- 3,596 of 26,830 peptides, those at exactly one substitution from the reference "
            "-- so nothing here accounts for the peptides further out, and the magenta pile-up is "
            "labelled unexplainable by curated chemistry rather than assigned a cause."
        ),
    ),
    PanelNote(
        stem="unknown_composition",
        title="Supplement — the pool's residue composition is what a filled-in mass gap looks like",
        encoding=(
            "X lists residues with I and L collapsed, ordered by the difference. Y is the "
            "percentage-point difference between the pool's residue composition and that of the "
            "peptides the search matched to coding sequence. Grey marks enrichment in the pool and "
            "magenta depletion; the axis label prints both populations."
        ),
        numbers=(
            "26,830 unexplained peptides against 8,669 reference-matching peptides",
            "I/L is depleted by 5.4 percentage points, the largest shift on the panel",
            "Enriched: serine +1.9, threonine +1.5, histidine +1.1, aspartate +1.1 percentage points",
            "Also depleted: glutamine -0.9, arginine -0.9, asparagine -0.4, lysine -0.3",
        ),
        support=(
            "The composition moves in the direction a de novo filling error predicts. When the mass "
            "of a stretch is known and its order is not, small hydrophilic residues are what fits, "
            "and I/L -- the one residue pair the search cannot tell apart -- is what goes missing. "
            "The depletion of arginine and lysine says the same thing from the other side: a "
            "correctly read tryptic peptide carries its cleavage residues, and these do so less."
        ),
        caveat=(
            "This is a population-level bias in percentage points, so it cannot label any individual "
            "peptide as a misread, and it is the only pool panel here with no null drawn: nothing on "
            "it bounds how much of the shift a scrambled pool would reproduce. The comparison set "
            "differs from the pool in length and abundance as well as in origin, so part of every "
            "bar is composition-of-length rather than mechanism. Residue frequencies are computed "
            "over concatenated sequence, so a long peptide contributes more than a short one."
        ),
    ),
    PanelNote(
        stem="plasma_private_ig_owner_rank",
        title="Supplement — is the repertoire owner the best detector of its own peptides",
        encoding=(
            "Two cells. Left: the share of the 18 repertoire owners whose own plasma sample is among "
            "the top k detectors of their row, k on the x axis, against the k/18 line a random "
            "detector ordering would trace. Right: one bar per donor, the observed diagonal count "
            "over the count expected from that row's and column's totals, pink at or above one and "
            "grey below, with the overall fold and the number of donors below chance printed in the "
            "corner."
        ),
        numbers=(
            "Top-1 hit rate 61.1% -- 11 of 18 owners -- against the 5.6% a random ordering gives",
            "Top-2 77.8% (14 of 18) against 11.1%; the curve is flat from k = 2 to k = 5",
            "Diagonal 250 events against 110.3 expected from the row and column totals: 2.27x overall",
            "1 of 18 donors sits below chance; the strongest donor reaches 4.77x",
        ),
        support=(
            "The owner heatmap shows a diagonal; this asks the harder question of whether that "
            "diagonal cell is the best in its own row, which is what an identification would have to "
            "be. It is for 11 of 18 owners and within the top two for 14, and 17 of 18 donors are "
            "enriched at all, so the cohort-level enrichment is carried by nearly every donor rather "
            "than by the few deepest."
        ),
        caveat=(
            "A rank is taken within a row: it holds the repertoire fixed and asks which plasma "
            "sample detected it best, so it never tests the direction that would matter for "
            "identification -- whether a plasma sample's best repertoire is its own. Per-donor "
            "plasma detection totals differ several-fold, so a deeply detected column can take a "
            "weak row's top rank, and the maximum-count matching over the whole matrix, written "
            "beside the panel as plasma_private_ig_owner_assignment.tsv, does prefer a non-identity "
            "pairing: 256 against the identity roster's 250, with 13 of 18 donors paired to "
            "themselves. Expected counts come from row and column independence on this one matrix, "
            "so they inherit its structure instead of providing an external null. Seven of 18 owners "
            "are not their own best detector, which is the number a claim of identification would "
            "have to survive."
        ),
    ),
    PanelNote(
        stem="plasma_bcr_null_model_comparison",
        title="Supplement — the two nulls disagree, and the gap between them is the result",
        encoding=(
            "X is the donor-specific pair count after rerunning the whole matching and filtering "
            "step on scrambled input. Each point is one null draw, the black points are the null "
            "means and the pink line is the observed count. Peptide scrambling preserves each "
            "peptide's length and composition; repertoire scrambling preserves each pool's "
            "composition and record boundaries."
        ),
        numbers=(
            "Observed 226 retained donor-specific pairs",
            "Shuffled peptides: mean 4.66 (range 0-10), estimated false-discovery fraction 2.06%",
            "Shuffled repertoires: mean 119.58 (range 87-150), estimated false-discovery fraction 52.91%",
            "Both permutation p values are 1/201 over 200 draws",
        ),
        support=(
            "The honest bound on the 226 is the weaker control, not the stronger one. A null that "
            "preserves repertoire composition and record boundaries already reaches more than half "
            "the retained set, so '226 donor-specific peptides' has to be quoted with that fraction, "
            "and the distance between 2.06% and 52.91% is the measurement the panel actually makes."
        ),
        caveat=(
            "Neither null is a per-peptide confidence: they bound how often the procedure returns a "
            "count this large, so they cannot say which of the 226 survives. p = 1/201 is the "
            "resolution floor of 200 draws rather than a measured significance, and the observed "
            "count lying outside both null ranges is all the draws can show. Both nulls scramble "
            "sequence and not spectra, so neither addresses whether a peptide was read correctly -- "
            "the failure mode the unexplained pool is made of."
        ),
    ),
    PanelNote(
        stem="plasma_bcr_cdr_localization",
        title="Supplement — which antibody region the retained peptides land in",
        encoding=(
            "Y is antibody locus, IGH, IGK and IGL, with each locus' total. X counts retained "
            "donor-peptide rows, and each bar is stacked by the consensus region call over that "
            "peptide's matched reads."
        ),
        numbers=(
            "128 of 226 retained peptides (56.6%) have a CDR consensus: 27 CDR1, 77 CDR2, 24 CDR3",
            "42 are framework and 56 uncertain",
            "Locus totals: IGH 89, IGK 69, IGL 68",
        ),
        support=(
            "Most retained peptides localise to a complementarity-determining region rather than to "
            "framework, and CDR2 carries the largest share -- the same place the IMGT coverage track "
            "in the main figure peaks. That is where somatic mutation and junctional diversity put "
            "personal sequence, so region class is the aggregate form of the figure's central claim."
        ),
        caveat=(
            "'Uncertain' is not 'outside a CDR': it is a peptide whose matched reads disagree or lack "
            "the annotation, so dropping those 56 would raise the CDR share to 128 of 170 and the "
            "panel deliberately keeps them in the denominator. A region call is a coordinate on a "
            "read's annotation, not evidence that the peptide's divergent residues are the mutated "
            "ones. The split among CDR1, CDR2 and CDR3 is also not a statement about which loop "
            "mutates most: the three are not equally reachable by a tryptic peptide of at least nine "
            "residues, and the panel does not correct for that."
        ),
    ),
    PanelNote(
        stem="plasma_bcr_cdr_tracks",
        title="Supplement — three worked examples of a retained peptide on its own read",
        encoding=(
            "X is the zero-based amino-acid position along each AIRR sequence_alignment_aa, ticked as "
            "residue positions. Y is a categorical stack of three selected donor-matched reads and "
            "carries no quantity. Coloured blocks are the read's own AIRR framework and CDR "
            "annotations; outlined spans are the matched peptide."
        ),
        numbers=("Three donor-matched reads, one carrying a peptide across each of CDR1, CDR2 and CDR3",),
        support=(
            "What a retained peptide looks like before it is aggregated: the peptide span falls "
            "inside an annotated hypervariable region of one real donor read, at a definite "
            "position. The region-class and coverage panels count this object, and this is the object."
        ),
        caveat=(
            "Three examples chosen to cover the three CDRs are an illustration, not a sample, and "
            "they carry no information about the other 191 peptides -- the aggregate panels are "
            "where that question is answered. The blocks are annotations of the read, so a peptide's "
            "overlap is with an annotation rather than with a structure, and the span is a sequence "
            "match: nothing on the panel shows spectral evidence for the residues inside the CDR."
        ),
    ),
    PanelNote(
        stem="plasma_bcr_overlapping_peptides",
        title="Supplement — the one surviving overlap, and why one is not many",
        encoding=(
            "X is amino-acid position along a fully annotated V(D)J alignment. Y separates the read "
            "patterns from the peptide spans and its spacing carries no quantity. Yellow marks the "
            "residues two peptide spans share; coloured outlines identify each peptide."
        ),
        numbers=(
            "One same-donor overlap pattern survives the fully-annotated-read criteria",
            "An Ind3 IGH pair: SKTDDETTDYAAPVK and TDDETTDYAAPVK, nested",
            "37 AIRR records carry the pattern",
        ),
        support=(
            "The strongest single-read evidence in the antibody arm: two separately accepted peptides "
            "from one donor sit on the same antibody read, so the residues they share were reached "
            "twice by the search rather than once."
        ),
        caveat=(
            "This is n = 1 out of 226 retained peptides, so it is an anecdote and not a rate, and "
            "the requirement for fully annotated reads is what makes it rare -- the panel does not "
            "show how many overlaps a looser criterion would admit. The two peptides are nested, the "
            "shorter a substring of the longer, so they are not independent observations: one "
            "mis-sequenced stretch would produce both. And 37 counts AIRR records carrying the span, "
            "which is repertoire sequencing depth, not spectra or PSMs."
        ),
    ),
    PanelNote(
        stem="plasma_bcr_ig_germline_sharing",
        title="Supplement — variable-region peptides are more numerous and less shared than constant-region ones",
        encoding=(
            "X is the number of the 18 donors containing an exact peptide string. Y counts unique "
            "peptide strings at that donor count. Paired bars separate canonical IG constant-region "
            "from variable-region peptides."
        ),
        numbers=(
            "793 variable-region peptides, median 6 donors",
            "357 constant-region peptides, median 11 donors",
            "107 variable and 101 constant peptides occur in all 18 donors",
        ),
        support=(
            "The two halves of an antibody behave the way the biology predicts: the constant region "
            "is germline and its peptides are broadly shared, the variable region is recombined and "
            "mutated and its peptides are narrower even though there are more of them. That gradient "
            "is the background a private peptide has to stand out against."
        ),
        caveat=(
            "These are canonical IG peptides matched by exact string, not the 226 retained "
            "donor-specific peptides, so nothing here is the figure's claim -- and 107 variable-region "
            "peptides in all 18 donors is the reminder that most variable-region sequence is still "
            "shared. Sharing is counted on the exact string, a stricter identity than the "
            "I/L-collapsed and mass-equivalent matching used everywhere else in this document, so "
            "every count here can only understate sharing. A median of 6 donors is a property of an "
            "18-donor cohort at these sequencing depths, not a population frequency."
        ),
    ),
)

# The reading order and the navigation of everything the composite did not letter. Twenty-five
# supplements in one flat list is not navigable, so each group is a second-level heading the report's
# contents picks up, and the groups are ordered the way the argument runs: the cohort and the search
# first, then where the confirmed peptides came from, then the pool that assignment could not place,
# then the antibody arm.
SUPPLEMENT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Supplements: the cohort, the preparations and the search",
        (
            "plasma_all_peptide_sample_distance_matrix",
            "plasma_prep_replication",
            "plasma_origin_prep_complementarity",
            "plasma_alphanovo_confirmation_curve",
            "plasma_origin_rarefaction",
        ),
    ),
    (
        "Supplements: where the confirmed peptides came from",
        ("plasma_dia_confirmed_origins", "plasma_alphanovo_origin_flow"),
    ),
    (
        "Supplements: the pool the assignment could not place",
        (
            "unknown_anchor_threshold",
            "unknown_source_reach",
            "unknown_distance_profile",
            "unknown_public_evidence",
            "unknown_anchor_families",
            "unknown_mass_shift",
            "unknown_composition",
        ),
    ),
    (
        "Supplements: the private antibody signal, donor by donor",
        (
            "plasma_private_ig_by_donor",
            "plasma_private_ig_owner_heatmap",
            "plasma_private_ig_owner_rank",
        ),
    ),
    (
        "Supplements: the antibody evidence filter and its controls",
        (
            "plasma_bcr_validation_funnel",
            "plasma_bcr_null_model_comparison",
            "plasma_bcr_depth_specificity",
            "plasma_bcr_retained_by_donor",
        ),
    ),
    (
        "Supplements: where the retained peptides sit on the antibody",
        (
            "plasma_bcr_cdr_localization",
            "plasma_bcr_cdr_tracks",
            "plasma_bcr_overlapping_peptides",
            "plasma_bcr_ig_germline_sharing",
        ),
    ),
)

NOTES: dict[str, PanelNote] = {note.stem: note for note in PANELS}
# The document's own order: the composite's letters, taken from `plasma_composite.BLOCKS` rather than
# restated, then the supplement groups.
FIGURE_HEADING = "The figure, panel by panel"
ORDER: tuple[tuple[str, tuple[str, ...]], ...] = ((FIGURE_HEADING, tuple(PANEL_LETTERS)), *SUPPLEMENT_GROUPS)
_PLACED = tuple(stem for _, stems in ORDER for stem in stems)
# A note nobody placed is a note nobody reads, and a placed stem with no note is a hole in the
# document, so both directions are checked here rather than discovered by a reader.
if sorted(_PLACED) != sorted(NOTES):
    raise ValueError(
        "every panel note must be placed exactly once: "
        f"unplaced {sorted(set(NOTES) - set(_PLACED))}, placed without a note {sorted(set(_PLACED) - set(NOTES))}, "
        f"placed twice {sorted({stem for stem in _PLACED if _PLACED.count(stem) > 1})}"
    )

SUPPORTING_STATISTICS: tuple[tuple[str, str], ...] = (
    (
        "Peptide-scramble null",
        "Rerun on the DIA-confirmed population this figure shows. Scrambling each candidate "
        "peptide while preserving length and composition, then rerunning the whole match and "
        "filter: mean 4.66 retained peptides (range 0-10), estimated false-discovery fraction "
        "2.06%, permutation p = 1/201 over 200 draws.",
    ),
    (
        "Repertoire-scramble null",
        "Also rerun on the DIA-confirmed population. Scrambling repertoire sequences while "
        "preserving composition and record boundaries: mean 119.58 (range 87-150), estimated "
        "false-discovery fraction 52.91%, permutation p = 1/201. The observed 226 exceeds every "
        "draw under either null, but the composition-preserving control accounts for more than half "
        "the retained set: the gap between the two controls is the result, not either rate alone.",
    ),
    (
        "Mutation status",
        "Recomputed for the population this figure shows, from the DIA-confirmed tree's own "
        "`16_imgt_partition/peptide_strata.tsv`: 173 of 226 peptides differ from their nearest "
        "germline (150 by somatic mutation, 23 junctional); 53 (23.5%) could not be classified "
        "-- no matched read had a usable germline alignment within the record cap. Region class "
        "splits 128 CDR, 42 framework, 56 uncertain.",
    ),
)

OPEN_ITEMS: tuple[str, ...] = (
    "The funnel is 72,903 candidate pairs → 23,347 in the donor's own repertoire → 238 in that "
    "repertoire and no other → 226 after the length and cRAP screen. cRAP removes nothing; the "
    "12 the last row drops are shorter than the 9-aa screening floor.",
    "The per-stratum null is gone rather than restated: every retained peptide is "
    "individual-specific by construction, so each stratum's observed count is the stratum's own "
    "size and the statistic could not separate strata -- it scored framework above CDR, backwards "
    "from the mechanism it was built to test. What stage 16 leaves is the descriptive partition, "
    "and that now exists on the canonical tree: 173 of 226 peptides differ from their nearest "
    "germline (150 somatic, 23 junctional), 53 are unclassifiable, and the region split is 128 "
    "CDR / 42 framework / 56 uncertain. The number that bounds the discovery claim is the "
    "whole-population repertoire-scramble null above -- observed 226 against a null mean of "
    "119.58, false-discovery fraction 52.91%.",
)

# Scoped under `.narrative` with CSS nesting, because these rules live inside the report's own
# stylesheet: a bare `table`, `p` or `h3` rule here would restyle the whole document. Page chrome --
# the palette, the body font, the heading and link rules -- belongs to the report, so all that
# survives of the document-level block is the aliases below, which let every rule beneath keep the
# variable names it was written with.
STYLE = """
.narrative {
  --line: var(--border); --text: var(--body); --head: var(--heading);
  --muted: #9aa5b4;

  .thesis { background: var(--card); border-left: 4px solid var(--accent); border-radius: 6px;
            padding: 1.1rem 1.3rem; font-size: 1.05rem; color: var(--head); }
  .chain { display: flex; flex-wrap: wrap; align-items: stretch; gap: .5rem; margin: 1.5rem 0 0; }
  .step { background: var(--raised); border: 1px solid var(--line); border-radius: 6px;
          padding: .55rem .8rem; min-width: 8.5rem; }
  .step b { display: block; color: var(--accent); font-size: 1.15rem; font-variant-numeric: tabular-nums; }
  .step span { color: var(--muted); font-size: .8rem; }
  .arrow { align-self: center; color: var(--line); font-size: 1.3rem; }
  .plate { background: #ffffff; border-radius: 6px; padding: .6rem; margin: 0 0 1.25rem; }
  .plate img { display: block; width: 100%; height: auto; }
  .panel { background: var(--card); border: 1px solid var(--line); border-radius: 8px;
           padding: 1.25rem; margin: 0 0 1.75rem; }
  .panel h3 { margin: 0 0 .75rem; }
  .panel > .plate { margin-bottom: 1.1rem; }
  h3 .letter { display: inline-block; min-width: 1.4rem; margin-right: .5rem; padding: 0 .35rem;
               border-radius: 4px; background: var(--accent); color: #2e3440; font-weight: 700;
               text-align: center; }
  h3 .letter.supp { background: var(--line); color: var(--head); font-size: .78rem;
                    letter-spacing: .04em; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1.1rem; }
  .block h4 { margin: 0 0 .4rem; font-size: .72rem; letter-spacing: .09em; text-transform: uppercase;
              color: var(--muted); font-weight: 600; }
  .block p { margin: 0; font-size: .93rem; }
  .block ul { margin: 0; padding-left: 1.1rem; font-size: .93rem; }
  .block li { margin: 0 0 .3rem; font-variant-numeric: tabular-nums; }
  .support h4 { color: var(--good); }
  .caveat h4 { color: var(--warn); }
  table { width: 100%; border-collapse: collapse; font-size: .93rem; }
  th, td { text-align: left; padding: .55rem .7rem; border-bottom: 1px solid var(--line);
           vertical-align: top; background: none; position: static; }
  th { color: var(--muted); font-size: .72rem; letter-spacing: .09em; text-transform: uppercase; }
  td:first-child { color: var(--head); white-space: nowrap; }
  ol.items { padding-left: 1.3rem; }
  ol.items li { margin: 0 0 .55rem; }
}
""".strip()


def data_panels(panel_dirs: Iterable[Path]) -> tuple[str, ...]:
    """Return the stems of every data panel rendered into a set of directories.

    Parameters
    ----------
    panel_dirs : collections.abc.Iterable of pathlib.Path
        Directories of rendered panel PNGs. A directory that does not exist contributes nothing.

    Returns
    -------
    tuple of str
        Sorted stems of the PNGs found, less :data:`NON_DATA_STEMS`. Every one of these is a panel a
        reader will try to read, so every one needs a note.
    """
    stems = {path.stem for directory in panel_dirs for path in directory.glob("*.png")}
    return tuple(sorted(stems - NON_DATA_STEMS))


def unexplained(stems: Iterable[str]) -> tuple[str, ...]:
    """Return the stems no :data:`PANELS` note explains.

    Parameters
    ----------
    stems : collections.abc.Iterable of str
        Panel stems, normally from :func:`data_panels`.

    Returns
    -------
    tuple of str
        Sorted stems with no note. A non-empty result is a panel the document would show, or leave
        out, without saying what it means.
    """
    return tuple(sorted(set(stems) - set(NOTES)))


def _read_panel(path: Path) -> tuple[bytes, int]:
    if not path.is_file():
        raise FileNotFoundError(f"missing panel {path}; render it before building the report")
    raster = path.read_bytes()
    if raster[:8] != PNG_MAGIC or raster[12:16] != b"IHDR":
        raise ValueError(f"{path} is not a PNG; the narrative embeds panel rasters directly")
    return raster, int.from_bytes(raster[16:20], "big")


def _plate(stem: str, raster: bytes, width: int) -> str:
    """Embed one raster, capped at its own pixel width.

    Every panel is rendered at the same 300 dpi, so capping each plate at the raster's
    own width keeps the panels at their true size relative to each other and stops a
    third-column panel from being blown up to look like a full-width one.
    """
    source = base64.b64encode(raster).decode("ascii")
    return (
        f'<div class="plate" style="max-width:{width}px">'
        f'<img alt="{escape(stem)}" src="data:image/png;base64,{source}">'
        "</div>"
    )


def _chain() -> str:
    arrow = '<div class="arrow">&rarr;</div>'
    steps = [
        f'<div class="step"><b>{escape(count)}</b><span>{escape(label)}</span></div>' for count, label in EVIDENCE_CHAIN
    ]
    return f'<div class="chain">{arrow.join(steps)}</div>'


def _rows(pairs: tuple[tuple[str, str], ...], header: tuple[str, str]) -> str:
    body = "\n".join(f"<tr><td>{escape(key)}</td><td>{escape(value)}</td></tr>" for key, value in pairs)
    return (
        f"<table><thead><tr><th>{escape(header[0])}</th><th>{escape(header[1])}</th></tr></thead>"
        f"<tbody>\n{body}\n</tbody></table>"
    )


def _letter_chip(stem: str) -> str:
    letter = PANEL_LETTERS.get(stem)
    if letter is None:
        return '<span class="letter supp">supp</span>'
    return f'<span class="letter">{escape(letter)}</span>'


def _panel_section(panel_dir: Path, note: PanelNote) -> str:
    numbers = "\n".join(f"<li>{escape(item)}</li>" for item in note.numbers)
    return (
        f'<section class="panel"><h3>{_letter_chip(note.stem)}{escape(note.title)}</h3>'
        f"{_plate(note.stem, *_read_panel(panel_dir / f'{note.stem}.png'))}"
        f'<div class="grid">'
        f'<div class="block"><h4>Encoding</h4><p>{escape(note.encoding)}</p></div>'
        f'<div class="block"><h4>Printed numbers</h4><ul>{numbers}</ul></div>'
        f'<div class="block support"><h4>What it supports</h4><p>{escape(note.support)}</p></div>'
        f'<div class="block caveat"><h4>What it does not show</h4><p>{escape(note.caveat)}</p></div>'
        f"</div></section>"
    )


def _render_span(paths: Iterable[Path]) -> str:
    """Return the wall-clock span in which a set of files was last written.

    Parameters
    ----------
    paths : collections.abc.Iterable of pathlib.Path
        Files to date. Each must exist.

    Returns
    -------
    str
        ``YYYY-MM-DD HH:MM UTC`` when every file lands in the same minute,
        ``YYYY-MM-DD HH:MM-HH:MM UTC`` when the span stays inside one day, and both dates in full
        when it does not. The zone is stated because the span is derived from mtimes at build time,
        and a bare wall clock would read differently for whoever re-derives it.
    """
    stamps = sorted(datetime.fromtimestamp(path.stat().st_mtime, tz=UTC) for path in paths)
    first, last = stamps[0], stamps[-1]
    if first.date() != last.date():
        return f"{first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M} UTC"
    if first.strftime("%H:%M") == last.strftime("%H:%M"):
        return f"{first:%Y-%m-%d %H:%M} UTC"
    return f"{first:%Y-%m-%d %H:%M}-{last:%H:%M} UTC"


def _provenance(panel_dir: Path, composite_size_px: tuple[int, int]) -> tuple[tuple[str, str], ...]:
    """Return the provenance rows, with the file-level ones measured rather than quoted.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory the panels were read from.
    composite_size_px : tuple[int, int]
        Width and height of the composite raster in pixels, from its PNG header.

    Returns
    -------
    tuple[tuple[str, str], ...]
        :data:`DATA_PROVENANCE` followed by the render span of the panels in ``panel_dir`` and the
        composite's printed size, both derived from the files this build actually read.
    """
    dpi = plot_settings.resolution["dpi"]
    span = _render_span(panel_dir / f"{note.stem}.png" for note in PANELS)
    width_mm, height_mm = (side / dpi * 25.4 for side in composite_size_px)
    return (
        *DATA_PROVENANCE,
        ("Panels rendered", f"{span} into {panel_dir} at {dpi} dpi."),
        (
            "Composite",
            f"{width_mm:.1f} \u00d7 {height_mm:.1f} mm ({composite_size_px[0]} \u00d7 "
            f"{composite_size_px[1]} px), panels pasted at native pixel size by "
            "experiments/plasma/panels/plasma_composite.py.",
        ),
    )


def narrative_sections(panel_dir: Path) -> str:
    """Render the standard plasma analysis as report sections.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory holding the composite and every panel PNG named in :data:`PANELS`.

    Returns
    -------
    str
        HTML fragment opening at ``<h2>``, with every raster inlined as a ``data:`` URI, wrapped in
        the ``narrative`` class :data:`STYLE` is scoped to. Headings stay at second level so the
        report's contents list picks them up.

    Raises
    ------
    FileNotFoundError
        A panel or the composite has not been rendered into ``panel_dir``.
    ValueError
        A panel file is not a PNG.
    """
    # The composite itself is not shown here. Every composite the panels assemble into is placed
    # together further down the report, under the one main-paper figure, so a reader meets the
    # standard cut beside its alternatives instead of ahead of them.
    composite, composite_width = _read_panel(panel_dir / f"{COMPOSITE_STEM}.png")
    composite_height = int.from_bytes(composite[20:24], "big")
    sections = "\n".join(
        f"<h2>{escape(heading)}</h2>\n" + "\n".join(_panel_section(panel_dir, NOTES[stem]) for stem in stems)
        for heading, stems in ORDER
    )
    items = "\n".join(f"<li>{escape(item)}</li>" for item in OPEN_ITEMS)
    return (
        '<section class="narrative">\n'
        "<h2>The plasma personal proteome</h2>\n"
        f'<p class="thesis">{escape(CLAIM)}</p>\n'
        f"{_chain()}\n"
        f"{sections}\n"
        "<h2>Statistics behind the figure</h2>\n"
        f"{_rows(SUPPORTING_STATISTICS, ('Test', 'Result'))}\n"
        "<h2>Provenance</h2>\n"
        f"{_rows(_provenance(panel_dir, (composite_width, composite_height)), ('Source', 'Detail'))}\n"
        "<h2>Open items</h2>\n"
        f'<ol class="items">\n{items}\n</ol>\n'
        "</section>\n"
    )
