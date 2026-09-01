"""Explain the plasma personal-proteome figure as sections of the one plasma report.

The narrative lives beside the panels it explains so a number cannot drift out of the
prose without the panel it came from being re-rendered in the same command. Panel
rasters are embedded as data URIs: the document has to survive being copied out of the
run directory, and a broken image is worse than a large file.

Nothing here writes a file. ``unassigned_peptide_report`` owns the one HTML document covering both
plasma analyses and calls :func:`narrative_sections` for the standard half of it, exactly as it
calls ``unassigned_peptide_layout.layout_sections`` for the composite proposal.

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
from experiments.plasma.panels.panel_style import FIGURE_STEM
from experiments.plasma.panels.plasma_composite import LEGEND_STEMS, PANEL_LETTERS

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# Rendered PNGs that are not data panels and therefore need no note: the Figure 4 composite and
# the colour keys. Everything else in the directory is a panel and the document refuses to build
# without a note for it.
NON_DATA_STEMS: frozenset[str] = frozenset({FIGURE_STEM, *LEGEND_STEMS, "plasma_cross_donor_ig_legend"})

CLAIM = (
    "Plasma carries a person-specific proteome that a reference database cannot see. The "
    "identifiable part of it is antibody variable regions: peptides a paired DIA run identified at "
    "1% FDR, matched against the donor's own BCR repertoire, and confirmed absent from every other "
    "donor's — 74 peptides survive, and a composition-preserving scramble of the same peptides "
    "lands in a repertoire 3,300 times less often than they do."
)

EVIDENCE_CHAIN: tuple[tuple[str, str], ...] = (
    ("82,159", "non-reference candidate pairs"),
    ("3,912", "in donor's own repertoire"),
    ("74", "donor-specific"),
    ("74", "retained after the contaminant screen"),
)

# The data provenance of the panels: which result trees they were computed from. Every one of these
# is a fact about an analysis run, not about a file on disk, so none of them can be derived here.
# The two rows that *are* facts about files -- render time and composite size -- are built by
# :func:`_provenance` from the panels themselves.
DATA_PROVENANCE: tuple[tuple[str, str], ...] = (
    (
        "BCR panels",
        "plasma_bcr/results_dia_confirmed_jbd_epoch08_resolved9 — AlphaNovo candidates observed by paired DIA "
        "at 1% FDR in the same donor, matched to the repertoire by exact match, unresolved-region "
        "match, or mass-equivalent match, with a minimum of nine resolved residues.",
    ),
    (
        "Origin and IG panels",
        "dia_search/lab_cohort_jbd_epoch08_per_run/personal_origins_resolved9 supplies the strict "
        "47,438-peptide population. The generation-bound partial-origin table remaps only its "
        "strict-unassigned rows against canonical plus cohort-variant CDS and all 18 complete "
        "repertoire FASTAs with exact, PR #290 anchor-bag, and full generalized mass-equivalent layers.",
    ),
    (
        "V-C mirror spectra",
        "plasma_bcr/results_dia_confirmed_jbd_epoch08/23_vc_junction supplies the boundary calls. "
        "The observed peaks come from the same-donor DDA HDF at the recorded spectrum index; "
        "AlphaPeptDeep predicts bare-peptide b/y intensities with the Lumos key at NCE 30.",
    ),
    (
        "Repertoire background",
        "dia_search/lab_cohort_jbd_epoch08_per_run/ig_promiscuity_null — every observed peptide "
        "redrawn as ten composition-preserving randomized peptides and asked the same question "
        "against the same 18 repertoires, per resolved length.",
    ),
    (
        "Pool panels",
        "runs/plasma/unassigned_peptides/mass_equiv — the unassigned block of the superseded population, kept "
        "as a supplement. The unassigned pool is analysed separately and its panels are not part "
        "of this figure.",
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
        stem="plasma_partial_origins_pie",
        title="Peptide origins — strict assignments and resolved-position partial matches",
        encoding=(
            "Two rings over the 47,438 peptides that enter the resolved-nine analysis. The inner "
            "ring is the strict source assignment: coding sequence, pooled immunoglobulin "
            "repertoires, or unassigned. The outer ring subdivides only the strict-unassigned "
            "wedge. Matching is ordered exactly, then by the composition-preserving fixed-offset "
            "anchor-bag relation, then by full generalized mass-equivalent expansion including "
            "modified spellings. CDS takes precedence if both source classes match."
        ),
        numbers=(
            "Strict: CDS 5,848 (12.3%); IG 8,854 (18.7%); unassigned 32,736 (69.0%)",
            "Expanded evidence in the strict-unassigned block: CDS 0; IG 369; both 0",
            "IG evidence layers: exact 236; anchor-bag 0; mass-equivalent 133",
            "After assignment: CDS 5,848 (12.3%); IG 9,223 (19.4%); unassigned 32,367 (68.2%)",
            "The expanded relation reassigns 369 peptides, 1.13% of the strict-unassigned block",
        ),
        support=(
            "Full expansion moves just over one percent of the strict-unassigned block, entirely "
            "into pooled antibody-repertoire compatibility. Of those 369 peptides, 236 are exact "
            "pooled-repertoire matches and 133 require a mass-equivalent spelling."
        ),
        caveat=(
            "The hatched outer wedge is sequence compatibility, not a new identification or an "
            "owner assignment. The mapping has no plasma-specific shuffled-catalogue control, so "
            "the 369 expanded matches are descriptive rather than a calibrated FDP estimate."
        ),
    ),
    PanelNote(
        stem="plasma_grouped_origins_pie",
        title="Supplement — strict origins grouped into coding, immunoglobulin, and unassigned",
        encoding=(
            "One ring over the 47,438 resolved-nine peptides before any resolved-position partial "
            "matching. Coding sequence combines canonical and cohort-variant assignments; "
            "immunoglobulin combines public and private repertoire assignments."
        ),
        numbers=(
            "Coding sequence 5,848 (12.3%)",
            "Immunoglobulin 8,854 (18.7%)",
            "Strict-unassigned 32,736 (69.0%)",
        ),
        support=("This is the denominator-preserving strict baseline for the main panel's partial outer ring."),
        caveat=(
            "The grouped ring hides public/private repertoire sharing and the rare coding-variant "
            "subclass; use the count panel when those distinctions matter."
        ),
    ),
    PanelNote(
        stem="plasma_origin_strata_pie",
        title="Peptide origins — what the search assigned, and what its leftovers turn out to be",
        encoding=(
            "Two concentric rings over all 49,896 peptides a paired DIA run confirmed at 1% FDR, "
            "the total in the centre. The inner ring is the search's own verdict: coding sequence, "
            "IG public, IG private, and the block it left unassigned. The outer ring subdivides "
            "that one wedge and nothing else, and is hatched, because it is inferred from sequence "
            "proximity after the search rather than identified by it. Wedge angle and area are the "
            "share of the same 49,896 in both rings, so an outer wedge reads directly against any "
            "inner one; an external connector callout names every wedge and prints its exact count "
            "and percentage, so the sub-percent wedges are readable rather than lost. Inner strata "
            "are assigned by priority -- canonical reference first, then a donor's germline-variant "
            "proteome, then any donor's antibody repertoire -- and the two variant strata (18 "
            "public, 2 private) are folded into coding sequence, so each peptide sits in exactly "
            "one wedge of each ring."
        ),
        numbers=(
            "Inner ring, what the search assigned: coding sequence 6,671 (13.4%); IG public 8,397 "
            "(16.8%); IG private 1,395 (2.8%)",
            "Inner ring, what it left: unassigned by the search 33,433 (67.0%)",
            "Outer ring, that block by proximity: reference proteome 15,871 (31.8% of 49,896, "
            "47.5% of the block); antibody repertoires 4,245 (8.5%, 12.7%); unresolved 13,317 "
            "(26.7%, 39.8%)",
            "Reassigned 20,116 of the 33,433, against 544 of the pseudo-reversed pool: 37x",
        ),
        support=(
            "The outer ring changes what the figure's largest stratum is. What the search could not "
            "place is not one block of unknown protein: 20,116 of those 33,433 peptides sit within "
            "reach of the reference proteome or of a donor's own antibody repertoire, at rates the "
            "pseudo-reversed pool reaches 37 times less often. The largest single stratum left is "
            "unresolved, at 26.7%, and the largest identified block is antibody -- 25.3% of every "
            "confirmed peptide once the ring's 4,245 are added, against 13.4% coding sequence. The "
            "personal fraction is not a rounding error on a reference-dominated search."
        ),
        caveat=(
            "The outer ring is inference, which is what the hatching says: a peptide is claimed by "
            "a source class when some member database reaches it at no more than one substitution, "
            "or shares a contiguous exact run of ten residues with it. Neither is an "
            "identification, and the class is assigned by priority -- reference proteome, then "
            "donor antibody repertoire -- never by which source is closest, because the distance is "
            "k-mer seeded and is therefore a lower bound whose tightness falls as the index grows. "
            "The ring claims 20,116 and not more because two measured categories are refused, the "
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
        stem="unassigned_protein_census",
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
        stem="unassigned_reassignment_null",
        title="The outer ring against its null — how often a scrambled pool would claim the same",
        encoding=(
            "One bar per source class the donut's outer ring claims, on a logarithmic count axis "
            "over the same 33,433 peptides the ring divides, each bar in that class's own ring "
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
            "Reference proteome: 15,871 claimed, against 511 of the pseudo-reversed pool -- 31x",
            "Donor repertoires: 4,245 claimed, against 33 -- 129x",
            "Both classes together: 20,116 of the 33,433 unassigned peptides, against 544 -- 37x",
        ),
        support=(
            "The outer ring is inference, and this is the only printed control it has anywhere in "
            "the figure. Under a pool that holds every peptide's length, composition and cleavage "
            "residue fixed, the same rule against the same databases claims 511 peptides for the "
            "reference proteome and 33 for the repertoires, so the ring's 15,871 and 4,245 are not "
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
            "counts strict IG-origin peptides in the resolved-nine population. The pink bar at "
            "x = 1 is the private component."
        ),
        numbers=(
            "8,854 strict IG-origin peptides",
            "1,316 occur in exactly one donor repertoire",
            "1,860 occur in all 18; 7,538 are public",
        ),
        support=(
            "The distribution has a germline-shared mass at 18 donors and a private tail at one. "
            "Only the tail can carry personal identity."
        ),
        caveat=(
            "'Private' means absent from the other 17 sequenced repertoires, not absent from the "
            "population. The count is a property of this 18-donor panel. The 369 strict-unassigned "
            "peptides assigned to IG by pooled exact, anchor-bag, or mass-equivalent matching are "
            "excluded because that relation does not preserve a donor-spread claim."
        ),
    ),
    PanelNote(
        stem="plasma_ig_by_donor",
        title="IG per donor — every donor contributes, and every donor has private hits",
        encoding=(
            "Pink bars on the left axis count private strict-IG peptides that donor's repertoire "
            "alone carries; the teal line on the right axis counts public ones shared with at least "
            "one other donor. Two axes keep the private bars visible. Donor ticks are every third "
            "donor; the bars cover all 18. A public peptide is counted once per donor carrying it, "
            "so the teal series sums to donor incidences rather than distinct peptides."
        ),
        numbers=(
            "Private per donor: 26 (Ind8) to 149 (Ind2), median 60.5; no donor at zero",
            "Public per donor: 3,533 to 5,369",
            "Private is 0.73% to 2.75% of a donor's own IG total",
            "1,316 private and 7,538 distinct public peptides cohort-wide",
        ),
        support=(
            "Every donor carries a private repertoire peptide independently confirmed by DIA, so "
            "the personal antibody signal is distributed across the cohort rather than carried by "
            "a few unusually well-sequenced donors."
        ),
        caveat=(
            "The public line is dominated by shared germline framework and carries no personal "
            "identity. Per-donor private counts track repertoire sequencing depth, so their ranking "
            "is not a biological ordering of donors. Owner specificity is tested separately."
        ),
    ),
    PanelNote(
        stem="plasma_private_pair_counts",
        title="Private peptide-repertoire pairs by donor",
        encoding=(
            "One stacked bar per repertoire donor. Every row in the denominator is one private "
            "peptide paired to the sole donor repertoire that contains it. Pink means DIA detected "
            "the peptide only in that owner, teal means in the owner and at least one other donor, "
            "and grey means only outside the repertoire owner."
        ),
        numbers=(
            "1,316 private peptide-repertoire pairs across all 18 donors",
            "155 detected only in the repertoire owner",
            "172 detected in the owner and at least one other donor",
            "989 detected only outside the repertoire owner",
        ),
        support=(
            "This binds the private claim to an actual repertoire owner instead of showing peptide "
            "sharing without an owner. Every bar asks how the private pairs assigned to one donor's "
            "repertoire behave in the independent paired-DIA cohort."
        ),
        caveat=(
            "Private means absent from the other 17 sequenced repertoires, not absent from the "
            "population. A detection outside the owner can reflect a shared sequence missing from "
            "shallower repertoires, and owner detection supports the pair without proving that the "
            "de novo sequence itself is correct."
        ),
    ),
    PanelNote(
        stem="plasma_private_pair_fractions",
        title="Owner detection of private peptide-repertoire pairs",
        encoding=(
            "The same private pair counts as the panel above, normalized to 100% within each "
            "repertoire donor. The colours retain the same detection partition, so donor depth no "
            "longer determines the bar height."
        ),
        numbers=(
            "327 of 1,316 private pairs are detected in their repertoire owner (24.8%)",
            "155 of 1,316 are detected only in the owner (11.8%)",
            "Per-donor owner detection ranges from 10.0% to 40.5%; median 24.0%",
        ),
        support=(
            "Owner detection is present across the cohort rather than being carried by one deep "
            "repertoire. Showing fractions beside counts separates evidence of owner concordance "
            "from the number of private pairs available for each donor."
        ),
        caveat=(
            "The bars are descriptive and have no binomial or repertoire-depth correction. Donors "
            "with fewer private pairs have noisier fractions, and the 1-in-18 chance model only "
            "applies to peptides detected in exactly one donor."
        ),
    ),
    PanelNote(
        stem="plasma_cross_donor_ig_fractional",
        title="Cross-donor IG sources — each other-only peptide has one vote",
        encoding=(
            "Eighteen small multiples, one per plasma detection donor. X is the repertoire donor. "
            "At the focal donor index, orange counts peptides found only in that donor's repertoire "
            "and teal counts peptides found there and in at least one other repertoire. Grey "
            "subdivides peptides absent from the focal repertoire across the other repertoires that "
            "contain them. Each grey peptide contributes a total weight of one, divided equally "
            "across all of its source repertoires."
        ),
        numbers=(
            "18,754 confirmed plasma-donor and IG-peptide pairs",
            "207 map only to the detecting donor's repertoire",
            "13,450 map to the detecting donor and at least one other repertoire",
            "5,097 map only to other donors' repertoires; fractional grey allocations sum to 5,097",
            "Per-plasma other-only totals range from 136 to 620 peptides",
        ),
        support=(
            "The large other-only component is not concentrated in a single foreign repertoire. "
            "Fractional allocation preserves the distinct detector-peptide denominator while "
            "showing how its compatible repertoire sources are distributed."
        ),
        caveat=(
            "Equal fractional weights are bookkeeping, not posterior probabilities. A peptide "
            "compatible with six repertoires receives one-sixth in each even when repertoire depth "
            "and missing sequences differ across donors."
        ),
    ),
    PanelNote(
        stem="plasma_cross_donor_ig_incidence",
        title="Cross-donor IG sources — every compatible repertoire counts",
        encoding=(
            "The same detector-centric grid and colour partition as the fractional panel. Grey now "
            "counts one peptide-repertoire incidence for every other donor repertoire containing "
            "the peptide. A peptide mapping to six other repertoires therefore contributes six grey "
            "counts rather than one."
        ),
        numbers=(
            "5,097 other-only detector-peptide pairs expand to 27,550 peptide-repertoire incidences",
            "Mean compatible repertoire multiplicity among other-only pairs: 5.41",
            "Per-plasma grey incidence totals range from 680 to 3,785",
            "Orange and teal retain the same 207 and 13,450 distinct detector-peptide counts",
        ),
        support=(
            "The incidence view exposes broad repertoire compatibility that fractional allocation "
            "deliberately compresses. The qualitative donor profile can be compared with the "
            "denominator-preserving and unique-source views."
        ),
        caveat=(
            "Grey totals exceed the number of distinct peptides by design and must not be added to "
            "orange and teal as a peptide count. Highly shared germline-compatible sequences carry "
            "more weight in this view."
        ),
    ),
    PanelNote(
        stem="plasma_cross_donor_ig_unique_source",
        title="Cross-donor IG sources — unambiguous foreign-repertoire mappings only",
        encoding=(
            "The same detector-centric grid and focal orange/teal bar. Grey retains an other-only "
            "peptide only when exactly one of the 18 donor repertoires contains it; multi-repertoire "
            "peptides are omitted rather than split or repeated."
        ),
        numbers=(
            "1,149 of 5,097 other-only detector-peptide pairs have exactly one repertoire source",
            "Unique-source mappings are 22.5% of the other-only component",
            "Per-plasma unique-source totals range from 23 to 124 peptides",
            "Orange and teal retain the same 207 and 13,450 distinct detector-peptide counts",
        ),
        support=(
            "The unique-source view asks whether the cross-donor pattern survives after removing "
            "every ambiguous repertoire assignment. It is the most conservative localization of "
            "the grey component."
        ),
        caveat=(
            "Unique within these 18 sequenced repertoires is cohort-local, not population-private. "
            "The filter preferentially removes shared framework peptides and is sensitive to "
            "unequal repertoire sequencing depth."
        ),
    ),
    PanelNote(
        stem="unassigned_misread_family",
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
        title="Antibody-domain coverage — every retained donor-peptide pair on the IMGT frame",
        encoding=(
            "Stacked donor-peptide-pair coverage over IMGT V-DOMAIN positions 1 to 128, coloured "
            "by antibody locus. Each pair is counted once even when several AIRR records carry it. "
            "The strip above marks framework and CDR boundaries. Its CDR3 band is the rearrangement "
            "region: V-D-J in IGH and V-J in IGK/IGL. The upper brackets therefore label only V "
            "and J, avoiding any implication that light chains contain D."
        ),
        numbers=(
            "All 74 resolved-nine donor-peptide pairs contribute to the frame",
            "Match layers: 37 exact, 33 mass-equivalent and 4 unresolved-region",
            "Consensus region assignment: 33 CDR, 7 framework, 34 uncertain",
        ),
        support=(
            "Personal sequence has to come from somatic mutation and junctional diversity. The "
            "donor-pair coverage concentrates in CDR2, CDR3 and their flanking framework rather "
            "than distributing uniformly across the V-DOMAIN."
        ),
        caveat=(
            "Placement consumes every matching repertoire record and uses the spelling that record "
            "actually held, so an equal-mass rewrite is positioned through its matched spelling, "
            "not through the de novo query. If a peptide crosses into a constant domain and its AIRR "
            "record carries no usable V-DOMAIN frame, the DIA-confirmed V-C junction table places "
            "its variable prefix against the end of the frame; constant-domain residues are outside "
            "this panel. CDR3 is the conventional IMGT window 105-117, not a measurement of D "
            "coordinates."
        ),
    ),
    PanelNote(
        stem="plasma_vc_junction_mirrors",
        title="Variable-to-constant junction spectra — observed fragments support both sides",
        encoding=(
            "Two observed-versus-AlphaPeptDeep mirror spectra. Experimental peaks point up and the "
            "predicted b/y series points down; matched b ions are blue and matched y ions red. The "
            "vertical bar in each peptide title is the IMGT variable-to-constant boundary, not a "
            "fragment peak. The heavy-chain example spans IGHA and the light-chain example spans "
            "the shared IGLC N terminus."
        ),
        numbers=(
            "GTPVTVSS|ASPTSPK: 8 variable + 7 constant residues; IGHA1/IGHA2; spectral angle 0.901",
            "KLTVL|GQPK: 5 variable + 4 constant residues; IGLC1/2/3/6/7; spectral angle 0.788",
            "Both examples are DIA-confirmed and contain at least nine residues",
        ),
        support=(
            "The examples make the boundary claim inspectable residue by residue: the observed DDA "
            "spectra carry matched fragments on peptides whose variable prefix and constant suffix "
            "occur in one repertoire-derived sequence."
        ),
        caveat=(
            "These are selected examples, not a population score. AlphaPeptDeep predictions use the "
            "Lumos key at NCE 30 and 20-ppm fragment matching; DIA confirmation is independent of "
            "the DDA spectrum drawn here. Constant-gene labels fan out where the compatible N "
            "termini are identical, so the spectra identify a boundary sequence, not an isotype."
        ),
    ),
    PanelNote(
        stem="plasma_vc_junction_coverage",
        title="The variable-to-constant boundary — peptides no reference database can return",
        encoding=(
            "Coverage over residue offsets around the first constant-domain residue, which sits at "
            "0, so -1 is the last residue of FR4 and the boundary falls between the two. Blue is "
            "the variable side and purple the constant side, the same two hues the germline-sharing "
            "panel uses. Every peptide drawn contributes ink to both, which is the panel's whole "
            "claim. The strip above names the two domains and the rule marks the boundary."
        ),
        numbers=(
            "218 of 293 boundary-crossing candidate peptides are DIA-confirmed at 1% FDR",
            "Every one of the 218 covers offsets -5 to +3; the profile spans -11 to +6",
            "199 of the 218 are heavy chain and 19 lambda",
            "Median 8 residues on the variable side, 4 on the constant side",
        ),
        support=(
            "A secreted antibody is one polypeptide, so the assembled V(D)J domain runs straight "
            "into a germline constant domain. The reference proteome stores those as separate "
            "entries and never their in-frame concatenation, so a peptide covering both sides "
            "exists in the plasma of every donor and in no searchable database. This is a blind "
            "spot of the method rather than of the database version, and de novo sequencing is "
            "what reaches it."
        ),
        caveat=(
            "The constant side is short because trypsin makes it so: IgG's first constant residues "
            "are ASTK and the cut follows that K, which leaves four residues to identify the "
            "isotype with. IGHG1 to IGHG4 all begin ASTKGPSVFPLAP and the lambda constant genes "
            "agree across their whole N-terminal window, so a peptide stopping inside the shared "
            "prefix names an isotype and not a subclass; the stage emits it once per compatible "
            "gene and the peptide counts here collapse that fan-out. The boundary is reconstructed "
            "from each donor's own FR4 rather than from a germline J allele, so a peptide is only "
            "counted for a donor whose repertoire spells the variable side of it."
        ),
    ),
    PanelNote(
        stem="plasma_vc_junction_sharing",
        title="Boundary peptides per donor — most of the class is one donor's",
        encoding=(
            "How many of the 18 donor repertoires carry each boundary-crossing peptide. Blue is "
            "the one-donor bar; grey is everything shared. Counting is over I/L-collapsed peptides, "
            "so the four IgG subclasses a short constant side cannot separate are one peptide."
        ),
        numbers=(
            "96 of 218 boundary peptides occur in exactly one donor",
            "The germline spelling WGQGTLVTVSS + ASTK is at the other end, in all 18",
        ),
        support=(
            "The boundary itself is germline on both sides, so the class could have been entirely "
            "public. It is not: nearly half of it is one donor's, because FR4 carries somatic "
            "mutation and the J allele differs between donors. The class is personal sequence and "
            "not a fixed constant-region artefact."
        ),
        caveat=(
            "One donor here means absent from the 17 other sequenced repertoires, not absent from "
            "the population, and the repertoires differ in depth by a factor of seven. A peptide "
            "called private in a shallow donor is a weaker statement than the same call in a deep "
            "one."
        ),
    ),
    PanelNote(
        stem="unassigned_sequence_match_categories",
        title="The sequence-match categories the ring's claim rule was chosen from",
        encoding=(
            "One row per distance category, closest first, over the 33,433 peptides the search left "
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
            "33,433 peptides, the block the search left unassigned, enter the measurement",
            "138 occur verbatim in a source never searched, against 4 of the null: 35x",
            "127 need a mass-equivalent rewrite, against 57 of the null: 2.2x",
            "7,645 sit one substitution out against 540 (14x); 6,741 two against 1,446 (4.7x); "
            "4,847 three against 2,530 (1.9x)",
            "13,935 (41.7%) are further than three from every source, against 28,856 (86.3%) of the null",
        ),
        support=(
            "This is the measurement the donut's outer ring is built on, and the measurement that "
            "decides which categories the ring may use. Enrichment collapses as the distance grows -- "
            "35x, 14x, 4.7x, 1.9x -- so a two- or three-substitution window is a category the null "
            "nearly matches, and the ring refuses it. The categories it keeps are the ones the null "
            "cannot follow. The ring states a conclusion; this panel is where the reader can see "
            "the distance the conclusion was cut at, and why it was cut there rather than one category "
            "further out."
        ),
        caveat=(
            "Every category is drawn, including the two the ring refuses, so a count here is not a "
            "claim the figure makes: the 6,741 peptides at two substitutions and the 4,847 at "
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
            "76 total across 18 donors: IGH 35, IGK 22, IGL 19",
            "Range 0 (Ind4) to 12 (Ind11); 17 of 18 donors contribute at least one",
            "Ind4's zero follows from the minimum resolved residues, not a missing donor",
        ),
        support=(
            "No single donor drives the result. A per-donor spread this wide is what you expect "
            "from a real repertoire depth gradient rather than one contaminated sample."
        ),
        caveat=(
            "Per-donor counts track how deeply each repertoire was sequenced, so the ranking is "
            "not a biological ordering of donors. What is counted here is the retained set the "
            "main figure's antibody-domain track places on the IMGT frame, not the private IG "
            "peptides the main figure's per-donor panel draws: that set is larger by orders of "
            "magnitude and passes no cross-donor evidence filter."
        ),
    ),
    PanelNote(
        stem="unassigned_anchor_threshold",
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
            "18,496 of 33,433 (55.3%) carry an exact run of >= 10; the null manages 207 (0.6%)",
            "8,084 carry a run of >= 13, which the null reaches for 1 of 33,433 peptides",
            "Below the threshold the null dominates: 52.3% at <= 7 and 47.1% at 8-9, against 14.9% "
            "and 29.8% of the pool",
            "Albumin carries 18.3% of the anchored set, serotransferrin 5.3%, IGHG1 3.8%",
        ),
        support=(
            "This is the evidence for the run length the claim rule uses. Coverage fractions are "
            "awarded for runs of five and the null's own longest run is routinely seven, so a "
            "fraction built on short seeds cannot separate a misread from a coincidence. Run length "
            "can, and past ten residues it separates almost completely: 18,496 peptides against 207 "
            "of the null. It also puts the anchored set on exactly the proteins the rest of the "
            "analysis names -- albumin, transferrin and the immunoglobulin constant regions, the "
            "most abundant and hardest-to-sequence species in plasma."
        ),
        caveat=(
            "The claim rule has two halves and the main figure draws one of them: the substitution "
            "categories are there and this run-length threshold is here. Putting both in the main "
            "figure would ask the reader to certify the same decision twice. Its "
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
            "87,223 non-reference candidate peptides",
            "4,996 found in the donor's own repertoire (-82,227, 94.3%)",
            "76 absent from the 17 other repertoires (-4,920, 98.5%)",
            "76 after the cRAP contaminant screen, which removes none",
        ),
        support=(
            "Cross-donor uniqueness is the step that does the work, discarding 98.5% of "
            "repertoire matches: framework sequence is germline and therefore shared, so almost "
            "nothing that matches one repertoire fails to match the others."
        ),
        caveat=(
            "Row 1 is the DIA-confirmed candidate population: every peptide was observed by a paired "
            "DIA run at 1% FDR in the same donor and its prediction resolved at least nine residues. "
            "It shows a full bar because it is the denominator. The minimum resolved residues is an "
            "admission rule, so a peptide below it never enters row 1."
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
            "Own-repertoire hits rise from 1,180 at 2,000 records to 4,102 at the deepest rarefied "
            "point (mean 2.82M realized records)",
            "Own-repertoire-only candidates peak at 108 near 100,000 records",
            "They fall to 73 there; the unrarefied analysis retains 76",
        ),
        support=(
            "Donor specificity decreases as the repertoire is sequenced more deeply, which is the "
            "direction that argues against a shallow-sampling artefact. The retained set is a "
            "floor, not a peak."
        ),
        caveat=(
            "The number is depth-dependent, so it only means something quoted with its depth. A "
            "shallower cohort would report a larger, weaker set. The deepest rarefied point is not "
            "full depth either: records are taken in read order to a fixed target, and the largest "
            "repertoires still exceed the largest target, which is why its 73 sits just under the "
            "unrarefied 76 rather than equalling it."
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
            "failure mode the unassigned-pool panels measure -- and no rate here is a false "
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
        stem="unassigned_source_reach",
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
            "Every row is a three-substitution window, which is deliberately looser than the category "
            "the donut's outer ring is allowed to claim on, so a reach here is not a reassignment: "
            "the ring reads only the closest sequence-match categories. Rows are not exclusive and do not "
            "sum -- a peptide within reach of four databases appears in four rows -- and the ratio "
            "is a count ratio, printed to whole numbers, so a printed 1x can be any weak "
            "enrichment. Distances are k-mer seeded lower bounds, which flatters every row equally. "
            "The public-plasma row is the widest on the panel and is still refused as a wedge of the "
            "ring on principle: a peptide list is evidence a sequence is real, not a source of "
            "protein it could have come from."
        ),
    ),
    PanelNote(
        stem="unassigned_distance_profile",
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
            "Bars are per-category shares, not cumulative, and the three series are measured "
            "independently, so they cannot be added: a peptide near both the reference and a "
            "repertoire is counted in both groups. The missing zero-substitution category for reference "
            "and repertoires is bookkeeping, not a finding -- an exact hit there would have left the "
            "peptide out of this pool. Distances are k-mer seeded, so each is a lower bound that can "
            "only put a peptide too close, and the pool and its null are equally flattered by that."
        ),
    ),
    PanelNote(
        stem="unassigned_public_evidence",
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
            "times the null rate -- which is the same statement the sequence-match categories makes, made "
            "against a database of observations rather than of proteins."
        ),
        caveat=(
            "A hit here says a sequence has been seen, not where it came from, which is exactly why "
            "public observation is refused as a wedge of the donut's outer ring however strong its "
            "enrichment. A miss is equally weak in the other direction: the build covers the "
            "datasets it aggregates at the depths they reached, so absence from it is not novelty. "
            "And the near-miss bars share the sequence-match measurements' construction, so the enrichments bound "
            "coincidence rather than establishing that any individual peptide is a misread of a "
            "published one."
        ),
    ),
    PanelNote(
        stem="unassigned_anchor_families",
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
        stem="unassigned_mass_shift",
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
        stem="unassigned_composition",
        title="Supplement — the pool's residue composition is what a filled-in mass gap looks like",
        encoding=(
            "X lists residues with I and L collapsed, ordered by the difference. Y is the "
            "percentage-point difference between the pool's residue composition and that of the "
            "peptides the search matched to coding sequence. Grey marks enrichment in the pool and "
            "magenta depletion; the axis label prints both populations."
        ),
        numbers=(
            "26,830 unassigned peptides against 8,669 reference-matching peptides",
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
        stem="plasma_bcr_cdr_localization",
        title="Supplement — which antibody region the retained peptides land in",
        encoding=(
            "Y is antibody locus, IGH, IGK and IGL, with each locus' total. X counts retained "
            "donor-peptide rows, and each bar is stacked by the consensus region call over that "
            "peptide's matched reads."
        ),
        numbers=(
            "33 of 76 retained peptides (43.4%) have a CDR consensus: 6 CDR1, 18 CDR2, 9 CDR3",
            "7 are framework and 36 uncertain",
            "Locus totals: IGH 35, IGK 22, IGL 19",
        ),
        support=(
            "Most retained peptides localise to a complementarity-determining region rather than to "
            "framework, and CDR2 carries the largest share -- the same place the IMGT coverage track "
            "in the main figure peaks. That is where somatic mutation and junctional diversity put "
            "personal sequence, so region class is the aggregate form of the figure's central claim."
        ),
        caveat=(
            "'Uncertain' is not 'outside a CDR': it is a peptide whose matched reads disagree or lack "
            "the annotation, so dropping those 36 would raise the CDR share to 33 of 40 and the "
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
            "This is n = 1 out of 76 retained peptides, so it is an anecdote and not a rate, and "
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
            "756 variable-region peptides, median 6 donors",
            "420 constant-region peptides, median 10 donors",
            "115 variable and 106 constant peptides occur in all 18 donors",
        ),
        support=(
            "The two halves of an antibody behave the way the biology predicts: the constant region "
            "is germline and its peptides are broadly shared, the variable region is recombined and "
            "mutated and its peptides are narrower even though there are more of them. That gradient "
            "is the background a private peptide has to stand out against."
        ),
        caveat=(
            "These are canonical IG peptides matched by exact string, not the retained "
            "donor-specific peptides, so nothing here is the figure's claim -- and 115 variable-region "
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
        (
            "plasma_grouped_origins_pie",
            "plasma_origin_strata_pie",
            "plasma_dia_confirmed_origins",
            "plasma_alphanovo_origin_flow",
        ),
    ),
    (
        "Supplements: the pool the assignment could not place",
        (
            "unassigned_protein_census",
            "unassigned_reassignment_null",
            "unassigned_misread_family",
            "unassigned_sequence_match_categories",
            "unassigned_anchor_threshold",
            "unassigned_source_reach",
            "unassigned_distance_profile",
            "unassigned_public_evidence",
            "unassigned_anchor_families",
            "unassigned_mass_shift",
            "unassigned_composition",
        ),
    ),
    (
        "Supplements: the private antibody signal, donor by donor",
        (
            "ig_donor_spread",
            "plasma_ig_by_donor",
            "plasma_cross_donor_ig_fractional",
            "plasma_cross_donor_ig_incidence",
            "plasma_cross_donor_ig_unique_source",
            "plasma_private_ig_by_donor",
            "plasma_private_ig_owner_heatmap",
            "plasma_private_ig_owner_rank",
        ),
    ),
    (
        "Supplements: the antibody evidence filter and its controls",
        (
            "plasma_bcr_validation_funnel",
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
    (
        "Supplements: the boundary the reference proteome cannot spell",
        (
            "plasma_vc_junction_coverage",
            "plasma_vc_junction_sharing",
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
        "Repertoire match rate for randomized peptides",
        "Every observed peptide was redrawn as ten randomized peptides with the same composition. "
        "Both groups were tested against the same 18 repertoires by exact match. At the minimum of "
        "nine resolved residues, 7,266 of 47,438 observed peptides land in at least one repertoire "
        "(15.3%), against 22 of 474,376 randomized peptides (0.0046%).",
    ),
    (
        "Promiscuity, and why the minimum is nine",
        "A matched peptide is usually in several repertoires: 83.3% of matched observed peptides are "
        "in more than one donor. The randomized-peptide match rate is 1.69% at seven resolved "
        "residues, 0.39% at eight, 0.060% at nine, and effectively zero above it. Nine is the "
        "shortest length where a randomized peptide essentially stops landing.",
    ),
    (
        "Mutation status",
        "Recomputed for the population this figure shows, from the tree's own "
        "`06_compare_germline/peptide_strata.tsv`: 40 of 74 peptides differ from their nearest "
        "germline (33 by somatic mutation, 7 junctional); 34 could not be classified -- no matched "
        "read had a usable germline alignment within the record cap. Region class splits 33 CDR, "
        "7 framework, 34 uncertain, and the loci split 33 IGH, 22 IGK, 19 IGL.",
    ),
)

OPEN_ITEMS: tuple[str, ...] = (
    "The funnel is 82,159 candidate pairs → 3,912 in the donor's own repertoire → 74 in that "
    "repertoire and no other → 74 after the cRAP screen, which removes nothing. The floor is not a "
    "screening step at the end any more: a peptide whose prediction resolved fewer than nine "
    "residues never enters the candidate table, so the first number already carries it.",
    "The per-stratum null is gone rather than restated: every retained peptide is "
    "individual-specific by construction, so each stratum's observed count is the stratum's own "
    "size and the statistic could not separate strata -- it scored framework above CDR, backwards "
    "from the mechanism it was built to test. What stage 16 leaves is the descriptive partition, "
    "reported above. What bounds the claim is the repertoire background: at the floor, a "
    "composition-preserving scramble lands in some donor's repertoire 0.0046% of the time against "
    "15.3% for the peptides themselves.",
    "The unassigned pool is not analysed here. It is 69.0% of the accepted population and its "
    "panels are supplements to this figure, kept for the separate analysis that owns them.",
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


def missing_panel_notes(stems: Iterable[str]) -> tuple[str, ...]:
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
    composite, composite_width = _read_panel(panel_dir / f"{FIGURE_STEM}.png")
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
