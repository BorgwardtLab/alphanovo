"""Combine the plasma panel series into one self-contained HTML gallery."""

import re
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile

import typer
from loguru import logger

from experiments.peptide_prism.panel_style import DEFAULT_OUT_DIR

app = typer.Typer(add_completion=False)

PLOTLY_STEM = "plasma_sankey_plotly"
OUTPUT_NAME = "plasma_panels.html"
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
            ("plasma_grouped_origins_pie", "Grouped origins"),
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
            ("plasma_private_ig_owner_heatmap", "Private IG owner heatmap"),
            ("plasma_private_ig_repertoire_matching", "Private IG repertoire matching"),
            ("plasma_private_ig_donor_score_ladders", "Private IG donor score ladders"),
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
        "Paired Neat/SPEC preparations from one donor are more similar descriptively "
        "(median Jaccard distance 0.282; range 0.248 to 0.385) than samples from different "
        "donors (median 0.636; range 0.550 to 0.707).",
        "Both axes list the same 36 samples in donor-paired order: Ind1 Neat, Ind1 SPEC, "
        "…, Ind18 SPEC. Cell color is Jaccard distance from 0 (identical sets) to 1 "
        "(disjoint sets). Pink outlines mark the two off-diagonal Neat/SPEC cells for "
        "each donor.",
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
        "X contains paired canonical-only (No AN) and AlphaNovo-extended (With AN) bars "
        "for precursor-run identifications and unique peptide sequences. The left Y-axis "
        "counts precursor-run IDs; the right Y-axis counts unique peptides. The inline "
        "legend maps dark gray to reference-compatible hits and blue to hits whose entire "
        "reported protein group is AlphaNovo-derived. Conversion instead counts any "
        "AlphaNovo FASTA assignment.",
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
        "fixed 18-donor richness. Unassigned precedes PRISM dark-category reclassification. "
        "These are sampling-order intervals, not a hypothesis-test null.",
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
        "The 294 retained donor-specific BCR pairs lie far above both 200-draw nulls, but "
        "the estimated false-discovery fraction depends on the control: 0.2% for shuffled "
        "peptides versus 30.9% for composition-preserving shuffled repertoires.",
        "X is the I/L-collapsed donor-specific pair count after rerunning the full length-9 "
        "matching step. Each point is one null draw; black points are null means and the "
        "pink line is the observed count. Peptide scrambling preserves peptide length and "
        "composition; repertoire scrambling preserves each pool's composition and record "
        "boundaries. Both permutation p values are 1/201.",
    ),
    PLOTLY_STEM: (
        "The static Sankey includes the 30,744 search-validated peptides with no "
        "match in the searched origin sources: 50,312 of 50,341 accepted peptides are "
        "shown; 14 Dark and 15 CDS-variant assignments are omitted.",
        "No numeric axes. Columns are displayed total → Coding sequence, Immunoglobulin, "
        "or Unknown → child strata. Group width is proportional to log10(group count + 1). "
        "Child ribbons split each incoming group width in proportion to log10(child count "
        "+ 1), so child widths are comparable within their parent; labels show exact "
        "counts. Unknown means accepted at 1% DIA-NN identification FDR but unmatched by "
        "the searched origin sources.",
    ),
    "plasma_sankey": (
        "19,597 of 50,341 accepted peptides (38.9%) receive one of seven displayed origin "
        "assignments; 30,744 (61.1%) remain unexplained.",
        "No numeric axes. Left-to-right columns are all accepted peptides → explained or "
        "unexplained → seven explained strata. Ribbon width is proportional to count "
        "except strata below the labeled floor are widened for visibility; every node "
        "prints the exact count.",
    ),
    "plasma_sankey_grouped": (
        "The accepted cohort splits into 8,622 coding-sequence, 10,961 immunoglobulin, "
        "14 dark, and 30,744 unknown peptides; the second split shows the exact "
        "subcategory counts.",
        "No numeric axes. Columns are total → four origin groups → child strata. Vertical "
        "position is categorical. Ribbon and node height follows count but is clamped "
        "for tiny strata, then renormalized to fit; printed counts remain exact.",
    ),
    "plasma_origin_strata_pie": (
        "Of 50,341 accepted cohort-unique peptides, 30,744 (61.1%) are unexplained, "
        "10,961 (21.8%) are IG, 8,622 (17.1%) are coding-sequence, and 14 (0.028%) are "
        "dark-proteome assignments.",
        "No Cartesian axes. Each wedge is one of the seven explained strata plus "
        "unexplained; angle and area are count / 50,341. External connector callouts "
        "name every positive stratum and give its exact count and percentage.",
    ),
    "plasma_grouped_origins_pie": (
        "Unknown is 61.1% of all 50,341 accepted peptides; immunoglobulin contributes "
        "21.8%, coding sequence 17.1%, and dark categories 0.028%.",
        "No Cartesian axes. Wedge angle and area equal each grouped count divided by "
        "50,341. External connector callouts name Coding sequence, Immunoglobulin, Dark, "
        "and Unknown and give each group's exact count and percentage.",
    ),
    "plasma_alphanovo_origin_flow": (
        "Of 102,598 cohort-unique I/L-collapsed AlphaNovo sequences, 92,237 (89.9%) were "
        "appended to at least one donor FASTA and 41,834 (40.8%) were confirmed in paired "
        "DIA; confirmed sequences are dominated by unassigned (28,118), then IG public "
        "(9,191), canonical reference (2,926), and IG private (1,586).",
        "No numeric axes. Columns are processing stages: AlphaNovo DDA sequence → "
        "appended or not appended by the canonical-FASTA screen → confirmed or not "
        "confirmed in DIA → origin of confirmed sequences. Ribbon width is linear in "
        "peptide count; node labels are exact counts. The confirmed-origin column draws "
        "four strata; the 13 CDS-variant peptides are hairlines, so the footnote states "
        "their count instead.",
    ),
    "plasma_alphanovo_origins_pie": (
        "Among 41,834 DIA-confirmed AlphaNovo sequences, 28,118 (67.2%) remain unassigned, "
        "10,777 (25.8%) map to IG repertoires, 2,926 (7.0%) to canonical reference, and "
        "13 (0.03%) to donor variants.",
        "No Cartesian axes. Wedge angle and area equal the stratum count divided by "
        "41,834. External connector callouts name every positive origin and give its "
        "exact count and percentage; the center gives the denominator.",
    ),
    "ig_origin_shares": (
        "Immunoglobulin repertoires explain 10,961 of 19,597 peptides with an assigned "
        "origin (55.9%), more than canonical CDS (8,607; 43.9%).",
        "One horizontal bar. X is the absolute number of cohort-unique peptides accepted "
        "at 1% DIA-NN identification FDR; segment width is the count. Y has no numeric "
        "meaning. The denominator excludes 30,744 unexplained peptides.",
    ),
    "ig_donor_concordance": (
        "247 of 1,445 private-IG peptides detected in exactly one plasma donor were "
        "detected in their repertoire owner: 17.1% (95% exact CI 15.2% to 19.1%), "
        "3.08-fold the 1/18 baseline; exact binomial p = 6.6e-55. Owner detection cannot "
        "approach 100%: the same donor's two preparations agree on only 61.5-75.2% of "
        "their own peptide union, so a single plasma sample misses a quarter of the "
        "peptides its own replicate finds.",
        "X has two categories: observed owner-detection rate and the equal-donor "
        "expectation. Y is percent of eligible peptides. The observed error bar is a "
        "two-sided 95% Clopper-Pearson interval. The grey band spans the per-donor "
        "Neat/SPEC Jaccard range with its median dotted, giving the detection scale a "
        "perfect owner-detector could reach.",
    ),
    "ig_donor_spread": (
        "Of 10,961 IG-origin peptides, 1,622 (14.8%) occur in one donor repertoire, while "
        "2,357 occur in all 18; the distribution has both a private component and a large "
        "shared-germline component.",
        "X is n_donors_origin, the number of the 18 repertoire FASTAs containing a "
        "peptide. Y is the number of cohort-unique IG peptides at each value. The pink "
        "bar is n = 1; blue bars are n ≥ 2.",
    ),
    "plasma_private_ig_owner_heatmap": (
        "The 1,622 private-IG peptides generate 1,969 owner-detector events; 281 events "
        "(14.3%) lie on the paired-donor diagonal, 2.54-fold the 110.4 expected from the "
        "row and column totals alone. The diagonal is the row maximum for 12 of the 18 "
        "owners, not all 18: plasma detection totals per column span 48 to 178, so a "
        "weak-signal row loses to a deeply detected column.",
        "Rows are the repertoire donor that uniquely carries the peptide. Columns are "
        "plasma donors in which it was detected. Cell fill is the count of private-IG "
        "peptides for that owner-detector pair; outlined diagonal cells are paired "
        "donors. A peptide detected in k donors contributes to k cells, and the 177 "
        "multi-detected peptides supply 524 of the events with only 34 on the diagonal, "
        "so this raw-count view dilutes the per-donor signal that the singleton-restricted "
        "concordance panels test.",
    ),
    "plasma_private_ig_repertoire_matching": (
        "Maximum-count bipartite matching recovers all 18 known donor labels, but the "
        "optimum scores only 247 versus 246 for the best alternative; 11/18 paired "
        "repertoires are a column maximum. The roster recovery is therefore real but "
        "fragile to one count.",
        "Rows are candidate repertoire donors; columns are plasma donors. Cell fill is "
        "the number of private-IG peptides detected exactly once for that pair. Pink "
        "outlines are the selected one-to-one assignment, not independent per-column "
        "maxima.",
    ),
    "plasma_private_ig_donor_score_ladders": (
        "The paired repertoire is a possibly tied maximum for 11/18 plasma donors and "
        "the unique maximum for 10/18. The global assignment recovers 18/18 labels with "
        "score 247 versus 246 for the best alternative.",
        "Y is plasma donor. X is the singleton private-IG count for each of 18 candidate "
        "repertoires. Grey points are all 324 scores; diamonds mark the paired repertoire, "
        "triangles the best non-paired score, rings maxima, and squares the globally "
        "selected assignment. rN is paired rank, with ties sharing rank.",
    ),
    "plasma_private_ig_owner_concordance": (
        "Every donor's point estimate exceeds the 5.56% equal-donor baseline; rates range "
        "from 6.0% to 31.7%, and the pooled rate is 17.1% (247/1,445).",
        "Y is repertoire owner. X is the percent of that owner's private-IG peptides, "
        "among those detected in exactly one plasma donor, whose detector is the owner. "
        "Labels show numerator/denominator. The vertical line is 1/18.",
    ),
    "plasma_private_ig_detection_multiplicity": (
        "1,445 of 1,622 private-IG peptides (89.1%) are detected in exactly one plasma "
        "donor; 247 of those singleton peptides include their repertoire owner.",
        "X is the number of plasma donors detecting a private-IG peptide (1 to 18). Y is the "
        "number of unique private-IG peptides. Each bar is split by whether the "
        "repertoire owner is among the detecting donors.",
    ),
    "plasma_bcr_validation_funnel": (
        "Full-depth filtering reduces 153,002 non-reference DDA donor-peptide observations "
        "to 27,285 found in the donor's BCR repertoire, 333 found only in that donor's "
        "repertoire, and 294 retained after the length and contaminant screen.",
        "Y lists the nested evidence stages, top to bottom. X is the number of I/L-collapsed "
        "donor-peptide pairs on a logarithmic scale. Bold labels give the exact surviving "
        "count and grey labels the count removed by that step.",
    ),
    "plasma_bcr_depth_specificity": (
        "From the 50,000-read subsample to exact full depth, own-repertoire hits increase "
        "from 19,236 to 27,285 while own-repertoire-only candidates decrease from 486 to "
        "333. Deeper sequencing therefore tightens rather than inflates apparent specificity.",
        "X is the mean realized productive BCR records per donor on a logarithmic scale. "
        "The blue left Y-axis counts own-repertoire hits; the pink right Y-axis counts "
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
        "Two distinct same-donor overlap patterns survive the fully annotated-read "
        "criteria: an Ind3 IGH pair represented by 37 AIRR records and an Ind12 IGL pair "
        "represented by 19 records.",
        "X is amino-acid position along a fully annotated V(D)J alignment. Y separates "
        "read patterns and peptide spans; spacing has no numeric meaning. Yellow marks "
        "residues shared by two peptide spans; colored outlines identify each peptide.",
    ),
    "plasma_bcr_cdr_localization": (
        "221 of 294 retained antibody-V peptides (75.2%; displayed as 75%) have CDR "
        "consensus: 49 CDR1, 140 CDR2, and 32 CDR3; 69 are framework and 4 uncertain.",
        "Y is antibody locus (IGH, IGK, IGL), with locus totals 103, 94, and 97. X is the "
        "count of retained donor-peptide rows. Stacked segment width is the "
        "consensus-region count.",
    ),
    "plasma_bcr_retained_by_donor": (
        "The frozen BCR screen retains 294 donor-by-locus peptide counts across 18 donors, "
        "ranging from 4 (Ind13) to 42 (Ind10).",
        "X is donor. Y is the number of unique I/L-collapsed retained peptides within "
        "donor and locus. Bars stack IGH, IGK, and IGL; numbers above bars are locus sums.",
    ),
    "plasma_bcr_ig_germline_sharing": (
        "Variable-region peptides are more numerous (757) but less broadly shared "
        "(median 5 donors) than constant-region peptides (337; median 11 donors); 110 "
        "variable and 95 constant peptides occur in all 18 donors.",
        "X is the number of donors containing an exact peptide string. Y is the number of "
        "unique exact peptide strings at that donor count. Paired bars separate canonical "
        "IG constant and variable categories.",
    ),
    "plasma_bcr_imgt_coverage": (
        "285 of the 294 retained antibody-V peptides carry a fully annotated donor read and "
        "map onto the IMGT V-DOMAIN frame; coverage peaks across CDR2 and the CDR3 junction "
        "rather than the framework.",
        "X is IMGT V-DOMAIN position 1 to 128, with the framework and CDR blocks drawn at "
        "their IMGT windows and V-segment, junction and J-segment brackets above. Y counts "
        "retained peptides covering a position, stacked by antibody locus. IgBLAST reports "
        "ungapped regions, so residues are distributed proportionally inside each region "
        "window; region boundaries are exact.",
    ),
}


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


def _expected_stems() -> tuple[str, ...]:
    return tuple(stem for _, panels in PANEL_GROUPS for stem, _ in panels)


def _panel_sources(panel_dir: Path, output: Path) -> dict[str, Path]:
    if not panel_dir.is_dir():
        raise FileNotFoundError(f"panel directory does not exist: {panel_dir}")
    expected = set(_expected_stems())
    excluded = {output.resolve(), (panel_dir / OUTPUT_NAME).resolve()}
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


def _panel_card(stem: str, title: str, source: Path) -> str:
    document = source.read_text(encoding="utf-8")
    artwork = _static_svg(document, source)
    claim, axes = PANEL_EXPLANATIONS[stem]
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


def _gallery_document(sources: dict[str, Path]) -> str:
    navigation = "\n".join(f'<li><a href="#{_group_id(group)}">{escape(group)}</a></li>' for group, _ in PANEL_GROUPS)
    groups = []
    for group, panels in PANEL_GROUPS:
        cards = "\n".join(_panel_card(stem, title, sources[stem]) for stem, title in panels)
        group_id = _group_id(group)
        groups.append(
            f'<section class="panel-group" id="{group_id}" aria-labelledby="{group_id}-title">\n'
            f'<h2 id="{group_id}-title">{escape(group)}</h2>\n'
            f"{cards}\n"
            '<a class="back" href="#top">Back to contents</a>\n'
            "</section>"
        )
    panel_count = len(_expected_stems())
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>Plasma cohort panel series</title>\n"
        f"<style>\n{_GALLERY_STYLE}\n</style>\n"
        "</head>\n<body>\n"
        '<header id="top">\n<h1>Plasma cohort panel series</h1>\n'
        f'<p class="summary">{panel_count} panels · {len(PANEL_GROUPS)} sections · one self-contained file</p>\n'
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


def write_panel_gallery(panel_dir: Path, output: Path | None = None) -> Path:
    """Write one self-contained HTML document containing every plasma panel.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory containing the complete standalone HTML panel series.
    output : pathlib.Path, optional
        Gallery path. Defaults to ``panel_dir / "plasma_panels.html"``.

    Returns
    -------
    pathlib.Path
        Written gallery path.
    """
    output = output or panel_dir / OUTPUT_NAME
    source_paths = {(panel_dir / f"{stem}.html").resolve() for stem in _expected_stems()}
    if output.resolve() in source_paths:
        raise ValueError(f"gallery output would overwrite a source panel: {output}")
    sources = _panel_sources(panel_dir, output)
    document = _gallery_document(sources)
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
