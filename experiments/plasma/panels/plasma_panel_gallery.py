"""Combine a panel series into one self-contained HTML gallery.

The series to render is a :class:`GallerySpec`, so the plasma manuscript panels and any
analysis-diagnostic series can share this module's asset validation without sharing a directory.
Keeping them in separate directories is what makes the strictness affordable: a gallery refuses to
build when its directory holds a panel it does not know about, which catches a stale or misnamed
panel but would otherwise also fire whenever an unrelated analysis wrote a panel beside it.
"""

import re
from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile

import typer
from loguru import logger

from experiments.plasma.panels.panel_style import DEFAULT_OUT_DIR

app = typer.Typer(add_completion=False)

PLOTLY_STEM = "plasma_sankey_plotly"
OUTPUT_NAME = "plasma_panels.html"


@dataclass(frozen=True)
class GallerySpec:
    """One renderable panel series.

    Attributes
    ----------
    title : str
        Document and header title.
    output_name : str
        Default file name written into the panel directory.
    groups : tuple
        Ordered ``(section title, ((stem, panel title), ...))`` pairs.
    explanations : dict
        Claim and axes text per panel stem; every stem in ``groups`` must have an entry.
    """

    title: str
    output_name: str
    groups: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]
    explanations: dict[str, tuple[str, str]]

    def stems(self) -> tuple[str, ...]:
        """Return every panel stem in section order."""
        return tuple(stem for _, panels in self.groups for stem, _ in panels)


PANEL_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Samples and search",
        (
            ("plasma_all_peptide_sample_distance_matrix", "Plasma peptide sample distance matrix"),
            ("plasma_prep_replication", "Paired preparation replication"),
            ("plasma_search_yield", "Search yield"),
        ),
    ),
    (
        "Literature-grounded analyses",
        (
            ("plasma_alphanovo_confirmation_curve", "AlphaNovo score and DIA confirmation"),
            ("plasma_origin_rarefaction", "Peptide discovery by molecular origin"),
            ("plasma_origin_prep_complementarity", "Neat/SPEC complementarity by origin"),
            ("plasma_bcr_null_model_comparison", "BCR specificity null models"),
        ),
    ),
    (
        "Peptide origins",
        (
            (PLOTLY_STEM, "Static peptide-origin Sankey"),
            ("plasma_sankey", "Peptide-origin Sankey"),
            ("plasma_sankey_grouped", "Grouped peptide-origin Sankey"),
            ("plasma_origin_strata_pie", "Origin strata"),
            ("unknown_explanation_ladder", "The distance ladder behind the ring's rule"),
            ("unknown_reassignment_null", "The outer ring against its null"),
            ("unknown_protein_census", "Proteins behind the near misses"),
            ("unknown_misread_family", "One family residue by residue"),
            ("plasma_grouped_origins_pie", "Grouped origins"),
            ("plasma_dia_confirmed_origins", "DIA-confirmed peptide origins"),
            ("plasma_alphanovo_origin_flow", "AlphaNovo confirmation flow"),
            ("plasma_alphanovo_origins_pie", "AlphaNovo-confirmed peptide origins"),
        ),
    ),
    (
        "IG overview",
        (
            ("ig_origin_shares", "IG origin share"),
            ("ig_donor_concordance", "IG donor concordance"),
            ("ig_donor_spread", "IG donor spread"),
        ),
    ),
    (
        "Private IG donor matching",
        (
            ("plasma_ig_by_donor", "IG per donor"),
            ("plasma_private_ig_owner_heatmap", "Private IG owner heatmap"),
            ("plasma_private_ig_by_donor", "Private IG by donor"),
            ("plasma_private_ig_owner_concordance", "Private IG owner concordance"),
            ("plasma_private_ig_detection_multiplicity", "Private IG detection multiplicity"),
        ),
    ),
    (
        "BCR validation controls",
        (
            ("plasma_bcr_validation_funnel", "BCR evidence filtering"),
            ("plasma_bcr_depth_specificity", "BCR depth and specificity"),
        ),
    ),
    (
        "BCR peptide evidence",
        (
            ("plasma_bcr_cdr_tracks", "BCR CDR peptide tracks"),
            ("plasma_bcr_overlapping_peptides", "Overlapping BCR peptides"),
            ("plasma_bcr_cdr_localization", "BCR CDR localization"),
            ("plasma_bcr_imgt_coverage", "Antibody-domain coverage"),
            ("plasma_bcr_retained_by_donor", "Retained BCR peptides by donor"),
            ("plasma_bcr_ig_germline_sharing", "IG germline sharing"),
        ),
    ),
)

PANEL_EXPLANATIONS: dict[str, tuple[str, str]] = {
    "plasma_all_peptide_sample_distance_matrix": (
        "Paired Neat/SPEC preparations from one donor are more similar (median Jaccard "
        "distance 0.279; range 0.248 to 0.395) than samples from different donors (median "
        "0.626; range 0.538 to 0.701) -- the two ranges do not overlap, and every one of the 36 "
        "samples has its own other preparation as its nearest neighbour.",
        "Both axes are the same 36 samples in donor-paired order, each donor's Neat and SPEC "
        "adjacent so a donor occupies a 2 x 2 block that the white grid separates. Individual "
        "samples carry no tick label at this panel size. Cell colour is Jaccard distance "
        "stretched to the cohort's observed 25-70% range, not the full 0-1 range; the colorbar "
        "line marks the empirical midpoint between the worst paired-preparation distance and the "
        "best different-donor distance. Pink cells are each donor's two off-diagonal Neat/SPEC "
        "cells.",
    ),
    "plasma_prep_replication": (
        "Neat and SPEC share a median 71.8% of their peptide union across donors (range 61.5 to 75.2%).",
        "Y is donor. X is Jaccard similarity on [0,1], displayed as a percentage. Each "
        "point is one donor; the dashed vertical line is the median across the 18 donors.",
    ),
    "plasma_search_yield": (
        "Adding donor-specific AlphaNovo sequences increases accepted precursor-run IDs "
        "from 197,092 to 326,583 and unique peptides from 8,681 to 48,995. Across the fixed "
        "18 donors, Confirmed AlphaNovo peptides / Novel FASTA entries is 54.6% median "
        "(50.4%-57.7% range).",
        "X contains paired reference-only (\u2212AN) and AlphaNovo-extended (+AN) bars "
        "for precursor-run identifications and unique peptide sequences. The left Y-axis "
        "counts precursor-run IDs; the right Y-axis counts unique peptides. Dark gray is "
        "reference-compatible hits and blue is hits whose entire reported protein group is "
        "AlphaNovo-derived; the key is the separate `plasma_search_yield_legend` panel, and blue "
        "marks AlphaNovo throughout the figure. Conversion instead counts any AlphaNovo FASTA "
        "assignment.",
    ),
    "plasma_alphanovo_confirmation_curve": (
        "Among 156,891 donor-candidate pairs actually appended to a search FASTA, the "
        "donor-macro confirmation rate is 83.1% for the top-scoring 25%, 70.7% at 50% "
        "coverage and 47.5% when all candidates are retained.",
        "X is the fraction of appended candidates retained after ranking within each donor "
        "by prediction_score_max. Y is the donor-macro mean fraction independently confirmed "
        "at 1% DIA-NN identification FDR in either preparation, Neat or SPEC. Candidates and "
        "DIA peptides are matched by I/L-collapsed identity, not mass equivalence. The green "
        "band is a pointwise 95% donor-bootstrap interval from 10,000 draws; the dashed line "
        "is the all-candidate donor-macro rate. DIA confirmation is orthogonal support, not truth.",
    ),
    "plasma_origin_rarefaction": (
        "After 18 donors the primary-origin union contains 8,527 reference-CDS, 9,339 "
        "public-IG, 1,622 private-IG, 15 CDS-variant and 30,838 initially unassigned "
        "peptides. In 10,000 random donor orders, the median eighteenth donor still adds "
        "85, 293, 75, 0 and 1,441 peptides to those strata, respectively.",
        "X is donors accumulated in random order. Y is the cumulative number of distinct "
        "I/L-collapsed peptides on a logarithmic scale. Lines are medians and shaded bands "
        "are the 2.5th-97.5th percentiles over donor orders. Parentheses in the key give "
        "fixed 18-donor richness. These are sampling-order intervals, not a hypothesis-test null.",
    ),
    "plasma_origin_prep_complementarity": (
        "Neat and SPEC recover the same peptide in 90.7% of public-IG and 90.2% of "
        "private-IG donor-origin unions. Their complementarity is origin-dependent: SPEC "
        "uniquely contributes 22.0% of reference-CDS pairs, whereas Neat uniquely contributes "
        "27.3% of unassigned pairs.",
        "X is molecular origin. Each 100% bar partitions the donor-macro mean within-donor "
        "Neat/SPEC union into Neat-only, both and SPEC-only fractions. Labels above bars are "
        "the exact I/L-collapsed donor-peptide union counts across all 18 donors; identity is "
        "not mass-equivalent. The 96 CDS-variant pairs derive from only 15 distinct peptides "
        "and are descriptive.",
    ),
    "plasma_bcr_null_model_comparison": (
        "The 194 retained donor-specific BCR pairs lie far above both 200-draw nulls, but the "
        "estimated false-discovery fraction depends heavily on the control: 1.98% for shuffled "
        "peptides (mean 3.85, range 0-10) versus 49.95% for composition-preserving shuffled "
        "repertoires (mean 96.91, range 71-120). The composition-preserving control accounts for "
        "about half the retained set, so the gap between the controls is the result.",
        "X is the I/L-collapsed donor-specific pair count after rerunning the full length-9 "
        "matching step. Each point is one null draw; black points are null means and the "
        "pink line is the observed count. Peptide scrambling preserves peptide length and "
        "composition; repertoire scrambling preserves each pool's composition and record "
        "boundaries. Both permutation p values are 1/201.",
    ),
    PLOTLY_STEM: (
        "The static Sankey includes the 26,830 search-validated peptides with no match in the "
        "searched origin sources: 48,975 of 48,995 accepted peptides are shown; the 20 "
        "CDS-variant assignments are omitted as hairlines.",
        "No numeric axes. Columns are displayed total → Coding sequence, Immunoglobulin, "
        "or Unknown → child strata. Group width is proportional to log10(group count + 1). "
        "Child ribbons split each incoming group width in proportion to log10(child count "
        "+ 1), so child widths are comparable within their parent; labels show exact "
        "counts. Unknown means accepted at 1% DIA-NN identification FDR but unmatched by "
        "the searched origin sources.",
    ),
    "plasma_sankey": (
        "22,165 of 48,995 accepted peptides (45.2%) receive one of four displayed origin "
        "assignments; the search left the other 26,830 (54.8%) unassigned. The origin donut's "
        "outer ring takes that block apart; this flow shows it whole.",
        "No numeric axes. Left-to-right columns are all accepted peptides → assigned or left "
        "unassigned → four assigned strata, the two germline-variant strata drawn as one node. "
        "Ribbon width is proportional to count except strata below the labeled floor are widened "
        "for visibility; every node prints the exact count.",
    ),
    "plasma_sankey_grouped": (
        "The accepted cohort splits into 8,689 coding-sequence, 13,476 immunoglobulin, and 26,830 "
        "peptides the search left unassigned; the second split shows the exact subcategory counts.",
        "No numeric axes. Columns are total → three origin groups → child strata. Vertical "
        "position is categorical. Ribbon and node height follows count but is clamped "
        "for tiny strata, then renormalized to fit; printed counts remain exact.",
    ),
    "plasma_origin_strata_pie": (
        "A two-ring donut over 48,995 accepted cohort-unique peptides. The inner ring is the "
        "search's own verdict: coding sequence 8,689 (17.7%), IG public 11,834 (24.2%), IG private "
        "1,642 (3.4%), and 26,830 (54.8%) left unassigned. The outer ring subdivides that "
        "unassigned block by sequence proximity measured after the search: reference proteome "
        "12,202, antibody repertoires 4,802, unresolved 9,826. Reassignment claims 17,004 of the "
        "26,830 against 670 of a pseudo-reversed pool, so the largest stratum left is unresolved at "
        "20.1% and total immunoglobulin reaches 18,278 (37.3%).",
        "No Cartesian axes. The inner ring's four wedges are the strata the search assigned plus "
        "the block it left unassigned, the two germline-variant strata folded into coding sequence; "
        "the outer ring's three wedges subdivide that one block and are hatched, because they are "
        "inferred rather than identified. Angle and area are count / 48,995 in both rings. External "
        "connector callouts name every wedge and give its exact count and percentage.",
    ),
    "unknown_explanation_ladder": (
        "The distance measurement the donut's outer ring is built on, with the control that decides "
        "which of its rungs the ring may assert. One substitution from a searched source claims "
        "7,908 peptides against 706 of a pseudo-reversed pool, but three substitutions claims 3,960 "
        "against 2,721, and a pool that far out is where a scrambled peptide lands just as readily. "
        "That is why the ring stops at one substitution and otherwise requires a ten-residue exact "
        "run, and why 54.8% unassigned is not the same quantity as 20.1% unresolved.",
        "One tier per distance rung, in order, each drawing the observed pool over its "
        "pseudo-reversed twin and printing both counts. X is peptides of the 26,830 on a log scale, "
        "which is what makes the claim additive: every rung's argument is a ratio of observed to "
        "null, and equal ratios become equal distances. The zero-distance rung is split in two "
        "because a mass-equivalent hit explains a spectrum exactly as well as a verbatim one and the "
        "instrument cannot separate them.",
    ),
    "unknown_protein_census": (
        "The peptides the donut's outer ring reassigns are not scattered over the proteome: the "
        "17,672 that sit one to three substitutions from a searched source resolve to 6,695 genes, "
        "led by albumin with 2,059 of the 17,582 that name a protein entry. That ordering is the "
        "abundance ranking of the plasma proteome, not a list of candidate discoveries.",
        "Y is the gene of the reference entry carrying that peptide's longest exact run, largest at "
        "the top. X counts peptides misreading it on a log scale, of the 17,582 named near misses, "
        "and each bar carries that count as text with no percentage. The log axis is what the "
        "distribution needs: albumin's 2,059 against a tail at 180 spends a linear axis on one bar. "
        "The top 12 genes are drawn, the depth at which a 5 pt gene symbol still keeps half its own "
        "height clear of its neighbour in this cell. Peptides whose run was seeded by a capped "
        "window name no entry and leave the census and its denominator together.",
    ),
    "unknown_reassignment_null": (
        "The outer ring of the origin donut asserts 17,004 reassignments, and this is the only place "
        "in the figure that prints what a scrambled pool achieves against the same databases under "
        "the same rule: 618 where the ring claims 12,202 for the reference proteome, and 52 where it "
        "claims 4,802 for the antibody repertoires. Without this panel the ring's claim has no "
        "printed control.",
        "One bar per claimed class, on a log count axis over the same 26,830-peptide denominator the "
        "ring divides, in that class's own ring colour. The pseudo-reversed null is a mark across "
        "the bar rather than a second bar, because the magenta that means unsupported elsewhere in "
        "this figure is already spent on the invented residues of the misread family. The "
        "enrichment is printed beside each bar; the unresolved class is not drawn, because it is "
        "what the ring could not claim rather than a claim needing a control.",
    ),
    "unknown_misread_family": (
        "One correctly-read region of one abundant protein produces a whole family of wrong "
        "completions: within a family the anchors are identical and everything between them "
        "differs, which is what a de novo model produces where consecutive backbone fragments are "
        "missing. Because the spectral library is predicted from the candidate sequences "
        "themselves, each wrong spelling gets a well-formed entry and its own chance of acceptance, "
        "and several members are identified in all 18 donors, so reproducibility is not evidence "
        "of sequence correctness.",
        "Each row is one peptide of the unassigned block, one cell per residue, aligned on the "
        "shared terminus. Grey cells lie inside an exact run of at least five residues shared with "
        "the named protein; pale magenta cells do not. Five residues is this panel's drawing unit "
        "so the anchor reads as one block, not the ten-residue run the donut's outer ring claims "
        "on. The trailing text gives the donors and PSMs supporting that peptide; rows are ordered "
        "by donor breadth.",
    ),
    "plasma_grouped_origins_pie": (
        "The block the search left unassigned is 54.8% of all 48,995 accepted peptides; "
        "immunoglobulin contributes 27.5% and coding sequence 17.7%. The origin-strata donut "
        "subdivides that block; this pie does not.",
        "No Cartesian axes. Wedge angle and area equal each grouped count divided by "
        "48,995. External connector callouts name Coding sequence, Immunoglobulin, and "
        "Unknown and give each group's exact count and percentage.",
    ),
    "plasma_dia_confirmed_origins": (
        "Antibody repertoires explain more DIA-confirmed peptides than the reference proteome "
        "does: 13,476 IG (11,834 public + 1,642 private) against 8,669 reference CDS. The largest "
        "single bar is what the search left unassigned -- 26,830 (54.8%) -- which is the block the "
        "origin donut's outer ring then reassigns, claiming 17,004 of it and leaving 9,826 "
        "unresolved.",
        "One horizontal bar per origin stratum over all 48,995 peptides confirmed at 1% DIA-NN "
        "FDR, largest at the top. X is the peptide count; the label beside each bar repeats it "
        "with its share of 48,995. Strata are assigned by priority -- reference proteome, then "
        "germline-variant proteome, then any donor's antibody repertoire -- so each peptide "
        "appears in exactly one bar.",
    ),
    "plasma_alphanovo_origin_flow": (
        "Of 102,598 cohort-unique I/L-collapsed AlphaNovo sequences, 87,559 (85.3%) were "
        "appended to at least one donor FASTA and 40,537 (39.5%) were confirmed in paired "
        "DIA; confirmed sequences are dominated by unassigned, then IG public, canonical "
        "reference, and IG private.",
        "No numeric axes. Columns are processing stages: AlphaNovo DDA sequence → "
        "appended or not appended by the canonical-FASTA screen → confirmed or not "
        "confirmed in DIA → origin of confirmed sequences. Ribbon width is linear in "
        "peptide count; node labels are exact counts. The confirmed-origin column draws "
        "four strata; the 13 CDS-variant peptides are hairlines, so the footnote states "
        "their count instead.",
    ),
    "plasma_alphanovo_origins_pie": (
        "Among 41,834 DIA-confirmed AlphaNovo sequences, 28,118 (67.2%) were left unassigned by "
        "the search, 10,777 (25.8%) map to IG repertoires, 2,926 (7.0%) to canonical reference, "
        "and 13 (0.03%) to donor variants.",
        "No Cartesian axes. Wedge angle and area equal the stratum count divided by "
        "41,834. External connector callouts name every positive origin and give its "
        "exact count and percentage; the center gives the denominator.",
    ),
    "ig_origin_shares": (
        "Immunoglobulin repertoires explain 13,476 of 22,165 peptides with an assigned "
        "origin (60.8%), more than canonical CDS (8,669; 39.1%).",
        "One horizontal bar. X is the absolute number of cohort-unique peptides accepted "
        "at 1% DIA-NN identification FDR; segment width is the count. Y has no numeric "
        "meaning. The denominator excludes the 26,830 peptides the search left unassigned.",
    ),
    "ig_donor_concordance": (
        "226 of 1,500 private-IG peptides detected in exactly one plasma donor were "
        "detected in their repertoire owner: 15.1% (95% exact CI 13.3% to 17.0%), "
        "2.71-fold the 1/18 baseline; exact binomial p = 2.7e-41. Owner detection cannot "
        "approach 100%: the same donor's two preparations agree on only 60.5-75.2% of "
        "their own peptide union, so a single plasma sample misses a quarter of the "
        "peptides its own replicate finds.",
        "X has two categories: observed owner-detection rate and the equal-donor "
        "expectation. Y is percent of eligible peptides. The observed error bar is a "
        "two-sided 95% Clopper-Pearson interval. The grey band spans the per-donor "
        "Neat/SPEC Jaccard range with its median dotted, giving the detection scale a "
        "perfect owner-detector could reach.",
    ),
    "ig_donor_spread": (
        "Of 13,476 IG-origin peptides, 1,642 (12.2%) occur in one donor repertoire, while "
        "3,603 occur in all 18; the distribution has both a private component and a large "
        "shared-germline component.",
        "X is n_donors_origin, the number of the 18 repertoire FASTAs containing a "
        "peptide. Y is the number of cohort-unique IG peptides at each value. The pink "
        "bar is n = 1; teal bars are n \u2265 2.",
    ),
    "plasma_ig_by_donor": (
        "All 18 donors carry DIA-confirmed private IG peptides, none at zero: 32 (Ind8) to 190 "
        "(Ind2), median 76. Public IG per donor runs 6,128 to 8,885, so the private share of a "
        "donor's own IG total is only 0.5% to 2.1%.",
        "X is donor, ticked every third. Pink bars on the left axis are private IG peptides that "
        "donor's repertoire alone carries; the teal line on the right axis is the public ones it "
        "shares. Two axes because public outnumbers private roughly fifty to one, which would "
        "reduce every private bar to a hairline on a shared scale. A public peptide is counted "
        "once per donor carrying it, so the teal series sums to donor incidences, not to the "
        "11,834 distinct public peptides.",
    ),
    "plasma_private_ig_owner_heatmap": (
        "The 1,642 private-IG peptides generate 1,925 owner-detector events; 250 events "
        "(13.0%) lie on the paired-donor diagonal, 2.27-fold the 110.3 expected from the "
        "row and column totals alone. The diagonal is the row maximum for 11 of the 18 "
        "owners, not all 18: plasma detection totals per column span 47 to 181, so a "
        "weak-signal row loses to a deeply detected column.",
        "Rows are the repertoire donor that uniquely carries the peptide. Columns are "
        "plasma donors in which it was detected. Cell fill is the count of private-IG "
        "peptides for that owner-detector pair; outlined diagonal cells are paired "
        "donors. A peptide detected in k donors contributes to k cells, and the 142 "
        "multi-detected peptides supply 425 of the events with only 24 on the diagonal, "
        "so this raw-count view dilutes the per-donor signal that the singleton-restricted "
        "concordance panels test.",
    ),
    "plasma_private_ig_by_donor": (
        "All 18 donors carry private IG peptides, none at zero, across a 5.9-fold range: 32 "
        "(Ind8) to 190 (Ind2), median 76, 1,642 in total. 250 (15.2%) were detected in their "
        "own owner's plasma, and every donor has at least some.",
        "X is donor. Y is the number of private IG peptides that donor's repertoire uniquely "
        "carries; the number above each bar is that total. The pink base is the subset detected "
        "in the owner's own plasma, the grey remainder those detected only in other donors' "
        "plasma. Counts, not rates -- the per-donor rate is the owner-concordance panel's "
        "subject, on a different (singleton-detected) denominator.",
    ),
    "plasma_private_ig_owner_concordance": (
        "Every donor's point estimate exceeds the 5.56% equal-donor baseline; rates range "
        "from 4.6% to 29.5%, and the pooled rate is 15.1% (226/1,500).",
        "Y is repertoire owner. X is the percent of that owner's private-IG peptides, "
        "among those detected in exactly one plasma donor, whose detector is the owner. "
        "Labels show numerator/denominator. The vertical line is 1/18.",
    ),
    "plasma_private_ig_detection_multiplicity": (
        "1,500 of 1,642 private-IG peptides (91.4%) are detected in exactly one plasma "
        "donor; 226 of those singleton peptides include their repertoire owner.",
        "X is the number of plasma donors detecting a private-IG peptide (1 to 18). Y is the "
        "number of unique private-IG peptides. Each bar is split by whether the "
        "repertoire owner is among the detecting donors.",
    ),
    "plasma_bcr_validation_funnel": (
        "DIA-confirmed filtering reduces 44,128 non-reference DIA-NN/AlphaNovo donor-peptide "
        "observations to 17,785 found in the donor's BCR repertoire, 194 found only in that "
        "donor's repertoire, and 194 retained after the length and contaminant screen.",
        "Y lists the nested evidence stages, top to bottom. X is the number of I/L-collapsed "
        "donor-peptide pairs on a logarithmic scale. Bold labels give the exact surviving "
        "count and grey labels the count removed by that step.",
    ),
    "plasma_bcr_depth_specificity": (
        "From the 50,000-read subsample to exact full depth, own-repertoire hits increase "
        "from 12,324 to 17,785 while own-repertoire-only candidates decrease from 307 to "
        "194. Deeper sequencing therefore tightens rather than inflates apparent specificity.",
        "X is the mean realized productive BCR records per donor on a logarithmic scale. "
        "The teal left Y-axis counts own-repertoire hits; the pink right Y-axis counts "
        "own-repertoire-only hits. Both Y-axes are linear. The dashed line marks the "
        "earlier 50,000-read analysis.",
    ),
    "plasma_bcr_cdr_tracks": (
        "Three fixed examples show retained peptides overlapping CDR1, CDR2, and CDR3 on "
        "donor-matched antibody V(D)J alignments.",
        "X is zero-based amino-acid position along each AIRR sequence_alignment_aa; ticks "
        "are displayed as residue positions. Y is a categorical stack of three selected "
        "reads, not a quantitative variable. Colored blocks are AIRR FWR/CDR annotations; "
        "outlined spans are peptide matches.",
    ),
    "plasma_bcr_overlapping_peptides": (
        "One same-donor overlap pattern survives the fully annotated-read criteria: an Ind3 IGH "
        "pair of nested peptides (SKTDDETTDYAAPVK and TDDETTDYAAPVK) represented by 37 AIRR "
        "records.",
        "X is amino-acid position along a fully annotated V(D)J alignment. Y separates "
        "read patterns and peptide spans; spacing has no numeric meaning. Yellow marks "
        "residues shared by two peptide spans; colored outlines identify each peptide.",
    ),
    "plasma_bcr_cdr_localization": (
        "117 of 194 retained antibody-V peptides (60.3%) have CDR consensus: 24 CDR1, 76 "
        "CDR2, and 17 CDR3; 39 are framework and 38 uncertain.",
        "Y is antibody locus (IGH, IGK, IGL), with locus totals 78, 57, and 59. X is the "
        "count of retained donor-peptide rows. Stacked segment width is the "
        "consensus-region count.",
    ),
    "plasma_bcr_retained_by_donor": (
        "The DIA-confirmed mass-equivalent BCR screen retains 194 donor-by-locus peptide counts "
        "across 18 donors, ranging from 1 (Ind13) to 34 (Ind10).",
        "X is donor. Y is the number of unique I/L-collapsed retained peptides within "
        "donor and locus. Bars stack IGH, IGK, and IGL; numbers above bars are locus sums.",
    ),
    "plasma_bcr_ig_germline_sharing": (
        "Variable-region peptides are more numerous (757) but, in this population, less broadly "
        "shared (median 5 donors) than constant-region peptides (337; median 11 donors); 110 "
        "variable and 95 constant peptides occur in all 18 donors.",
        "X is the number of donors containing an exact peptide string. Y is the number of "
        "unique exact peptide strings at that donor count. Paired bars separate canonical "
        "IG constant and variable categories.",
    ),
    "plasma_bcr_imgt_coverage": (
        "152 of the 194 retained antibody-V peptides carry a fully annotated donor read and "
        "map onto the IMGT V-DOMAIN frame; coverage peaks across CDR2 and the CDR3 junction "
        "rather than the framework.",
        "X is IMGT V-DOMAIN position 1 to 128, with the framework and CDR blocks drawn at "
        "their IMGT windows and V-segment, junction and J-segment brackets above. Y counts "
        "retained peptides covering a position, stacked by antibody locus. IgBLAST reports "
        "ungapped regions, so residues are distributed proportionally inside each region "
        "window; region boundaries are exact. D is nested inside the junction at IMGT 109-112, "
        "measured from the 21 of 78 IGH peptides whose reads carry an identifiable D call rather "
        "than defined by the frame; IGK and IGL have no D segment.",
    ),
}

PLASMA_SERIES = GallerySpec(
    title="Plasma cohort panel series",
    output_name=OUTPUT_NAME,
    groups=PANEL_GROUPS,
    explanations=PANEL_EXPLANATIONS,
)


_RESOURCE_ATTRIBUTES = {"src", "href", "xlink:href", "poster", "data", "background"}
_ACTIVE_CONTENT_TAGS = {
    "animate",
    "animatemotion",
    "animatetransform",
    "embed",
    "foreignobject",
    "iframe",
    "object",
    "set",
}
_CSS_URL_PATTERN = re.compile(r"url\(\s*([\"']?)(.*?)\1\s*\)", re.IGNORECASE | re.DOTALL)
_CSS_IMPORT_PATTERN = re.compile(r"@import\s+([\"'])(.*?)\1", re.IGNORECASE | re.DOTALL)
_GALLERY_STYLE = """
:root {
  color-scheme: dark;
  --page: #2e3440;
  --card: #3b4252;
  --raised: #434c5e;
  --border: #4c566a;
  --text: #d8dee9;
  --heading: #eceff4;
  --muted: #aeb8c8;
  --accent: #88c0d0;
  --good: #a3be8c;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; background: var(--page); }
body {
  margin: 0;
  background: var(--page);
  color: var(--text);
  font-family: Arimo, Arial, sans-serif;
  line-height: 1.45;
}
header, main { width: min(calc(100% - 2rem), 88rem); margin-inline: auto; }
header { padding-block: 2.5rem 1.5rem; }
h1, h2, h3, h4 { color: var(--heading); line-height: 1.2; }
h1 { margin: 0 0 0.4rem; font-size: clamp(1.7rem, 4vw, 2.5rem); }
.summary { margin: 0 0 1.5rem; color: var(--muted); }
nav ul { display: flex; flex-wrap: wrap; gap: 0.55rem; margin: 0; padding: 0; list-style: none; }
a { color: var(--accent); }
nav a {
  display: inline-block;
  padding: 0.4rem 0.7rem;
  border: 1px solid var(--border);
  border-radius: 999px;
  text-decoration: none;
}
nav a:hover, nav a:focus-visible { border-color: var(--accent); }
.panel-group { margin-bottom: 3rem; scroll-margin-top: 1rem; }
.panel-group > h2 { margin: 0 0 1rem; font-size: 1.35rem; }
.panel-card {
  overflow: hidden;
  margin-bottom: 1.25rem;
  border: 1px solid var(--border);
  border-radius: 0.5rem;
  background: var(--card);
  scroll-margin-top: 1rem;
}
.panel-card h3 {
  margin: 0;
  padding: 1rem 1.25rem;
  border-bottom: 1px solid var(--border);
  background: var(--raised);
  font-size: 1rem;
  font-weight: 600;
}
.panel-artwork {
  overflow: auto;
  padding: clamp(0.5rem, 2vw, 1.25rem);
  background: white;
}
.panel-artwork > svg {
  display: block;
  width: min(100%, 64rem);
  height: auto;
  margin: 0 auto;
}
.panel-explanation { display: grid; grid-template-columns: 1fr 1fr; border-top: 1px solid var(--border); }
.panel-explanation section { padding: 1rem 1.25rem; }
.panel-explanation h4 {
  margin: 0 0 0.35rem;
  color: var(--accent);
  font-size: 0.7rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.panel-explanation p { margin: 0; }
.panel-claim {
  border-right: 1px solid var(--border);
  border-left: 0.3rem solid var(--good);
  background: #364756;
}
.panel-claim h4 { color: var(--good); }
.back { display: inline-block; margin-top: 0.25rem; font-size: 0.9rem; }
@media (max-width: 48rem) {
  header, main { width: min(calc(100% - 1rem), 88rem); }
  header { padding-top: 1.25rem; }
  .panel-explanation { grid-template-columns: 1fr; }
  .panel-claim { border-right: 0; }
}
@media print {
  :root { color-scheme: light; }
  html, body { background: white; color: #2e3440; }
  header, main { width: 100%; }
  nav, .back { display: none; }
  .panel-card { break-inside: avoid; border-color: #d8dee9; background: white; }
  .panel-card h3 { background: white; }
  .panel-claim { background: white; }
  h1, h2, h3, h4 { color: #2e3440; }
}
""".strip()


class _AssetParser(HTMLParser):
    """Collect resource references and structural panel spans."""

    def __init__(self, document: str) -> None:
        super().__init__()
        self.document = document
        self.external_references: list[str] = []
        self.script_count = 0
        self.active_content: list[str] = []
        self.svg_root_count = 0
        self.svg_root_span: tuple[int, int] | None = None
        self.svg_depth = 0
        self.svg_malformed = False
        self._svg_start: int | None = None
        self._style_depth = 0
        self._line_offsets = [0]
        self._line_offsets.extend(match.end() for match in re.finditer("\n", document))

    def _position(self) -> int:
        line, column = self.getpos()
        return self._line_offsets[line - 1] + column

    def _collect_reference(self, value: str) -> None:
        value = value.strip()
        if value and not value.startswith("#") and value[:5].casefold() != "data:":
            self.external_references.append(value)

    def _collect_css_references(self, css: str) -> None:
        for pattern in (_CSS_URL_PATTERN, _CSS_IMPORT_PATTERN):
            for match in pattern.finditer(css):
                self._collect_reference(match.group(2))

    def _start_svg(self) -> None:
        if self.svg_depth == 0:
            self._svg_start = self._position()
        self.svg_depth += 1

    def _end_svg(self) -> None:
        if self.svg_depth == 0:
            self.svg_malformed = True
            return
        self.svg_depth -= 1
        if self.svg_depth:
            return
        assert self._svg_start is not None
        close_end = self.document.find(">", self._position())
        assert close_end >= 0
        self.svg_root_count += 1
        if self.svg_root_count == 1:
            self.svg_root_span = (self._svg_start, close_end + 1)
        self._svg_start = None

    def _collect_attributes(self, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            normalized_name = name.casefold()
            if normalized_name.startswith("on") or normalized_name == "srcdoc":
                self.active_content.append(f"attribute {name}")
            if not value:
                continue
            if normalized_name in _RESOURCE_ATTRIBUTES:
                self._collect_reference(value)
            elif normalized_name == "srcset":
                self.external_references.append(value)
            elif normalized_name == "style":
                self._collect_css_references(value)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized_tag = tag.casefold()
        if normalized_tag == "script":
            self.script_count += 1
        elif normalized_tag == "style":
            self._style_depth += 1
        elif normalized_tag == "svg":
            self._start_svg()
        if normalized_tag in _ACTIVE_CONTENT_TAGS:
            self.active_content.append(f"element {tag}")
        self._collect_attributes(attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag == "style" and self._style_depth:
            self._style_depth -= 1
        elif tag == "svg":
            self._end_svg()

    def handle_data(self, data: str) -> None:
        if self._style_depth:
            self._collect_css_references(data)


def _validated_assets(document: str, source: Path) -> _AssetParser:
    parser = _AssetParser(document)
    parser.feed(document)
    parser.close()
    if parser.external_references:
        raise ValueError(f"{source} references external assets: {parser.external_references}")
    return parser


def _static_svg(document: str, source: Path) -> str:
    parser = _validated_assets(document, source)
    if parser.script_count or parser.active_content:
        raise ValueError(f"{source} is not a static SVG panel")
    if parser.svg_malformed or parser.svg_depth:
        raise ValueError(f"{source} has malformed svg markup")
    if parser.svg_root_count != 1:
        raise ValueError(f"{source} must contain exactly one svg root; found {parser.svg_root_count}")
    assert parser.svg_root_span is not None
    start, end = parser.svg_root_span
    return document[start:end]


def _group_id(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")


def _panel_sources(spec: GallerySpec, panel_dir: Path, output: Path) -> dict[str, Path]:
    if not panel_dir.is_dir():
        raise FileNotFoundError(f"panel directory does not exist: {panel_dir}")
    expected = set(spec.stems())
    excluded = {output.resolve(), (panel_dir / spec.output_name).resolve()}
    sources = {path.stem: path for path in panel_dir.glob("*.html") if path.resolve() not in excluded}
    missing = sorted(expected - sources.keys())
    unexpected = sorted(sources.keys() - expected)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing panels: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected panels: {', '.join(unexpected)}")
        raise ValueError("panel gallery inputs do not match the expected series; " + "; ".join(details))
    return sources


def _panel_card(spec: GallerySpec, stem: str, title: str, source: Path) -> str:
    document = source.read_text(encoding="utf-8")
    artwork = _static_svg(document, source)
    claim, axes = spec.explanations[stem]
    return (
        f'<article class="panel-card" id="{stem}">\n'
        f"<h3>{escape(title)}</h3>\n"
        f'<div class="panel-artwork">\n{artwork}\n</div>\n'
        '<div class="panel-explanation">\n'
        f'<section class="panel-claim"><h4>Claim</h4><p>{escape(claim)}</p></section>\n'
        f'<section class="panel-axes"><h4>Axes / encodings</h4><p>{escape(axes)}</p></section>\n'
        "</div>\n"
        "</article>"
    )


def _gallery_document(spec: GallerySpec, sources: dict[str, Path]) -> str:
    navigation = "\n".join(f'<li><a href="#{_group_id(group)}">{escape(group)}</a></li>' for group, _ in spec.groups)
    groups = []
    for group, panels in spec.groups:
        cards = "\n".join(_panel_card(spec, stem, title, sources[stem]) for stem, title in panels)
        group_id = _group_id(group)
        groups.append(
            f'<section class="panel-group" id="{group_id}" aria-labelledby="{group_id}-title">\n'
            f'<h2 id="{group_id}-title">{escape(group)}</h2>\n'
            f"{cards}\n"
            '<a class="back" href="#top">Back to contents</a>\n'
            "</section>"
        )
    panel_count = len(spec.stems())
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(spec.title)}</title>\n"
        f"<style>\n{_GALLERY_STYLE}\n</style>\n"
        "</head>\n<body>\n"
        f'<header id="top">\n<h1>{escape(spec.title)}</h1>\n'
        f'<p class="summary">{panel_count} panels · {len(spec.groups)} sections · one self-contained file</p>\n'
        f'<nav aria-label="Panel groups"><ul>\n{navigation}\n</ul></nav>\n'
        "</header>\n<main>\n" + "\n".join(groups) + "\n</main>\n</body>\n</html>\n"
    )


def _write_atomic_text(output: Path, document: str) -> None:
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(document)
        temporary.chmod(output.stat().st_mode & 0o777 if output.exists() else 0o644)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_panel_gallery(panel_dir: Path, output: Path | None = None, spec: GallerySpec | None = None) -> Path:
    """Write one self-contained HTML document containing every panel of a series.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory containing the complete standalone HTML panel series.
    output : pathlib.Path, optional
        Gallery path. Defaults to ``panel_dir / spec.output_name``.
    spec : GallerySpec, optional
        Series to render. Defaults to the plasma manuscript series.

    Returns
    -------
    pathlib.Path
        Written gallery path.
    """
    spec = spec or PLASMA_SERIES
    output = output or panel_dir / spec.output_name
    source_paths = {(panel_dir / f"{stem}.html").resolve() for stem in spec.stems()}
    if output.resolve() in source_paths:
        raise ValueError(f"gallery output would overwrite a source panel: {output}")
    sources = _panel_sources(spec, panel_dir, output)
    document = _gallery_document(spec, sources)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic_text(output, document)
    logger.info("Wrote {} with {} embedded panels", output, len(sources))
    return output


@app.command()
def render(
    panel_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Directory containing standalone plasma panel HTML files."),
    output: Path | None = typer.Option(None, help="Combined HTML path. Defaults to PANEL_DIR/plasma_panels.html."),
) -> None:
    """Render the complete plasma panel series as one HTML document.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory containing the complete standalone HTML panel series.
    output : pathlib.Path, optional
        Combined gallery path. Defaults to ``panel_dir / "plasma_panels.html"``.
    """
    write_panel_gallery(panel_dir, output)


if __name__ == "__main__":
    app()
