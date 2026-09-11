"""Taxonomy figures for the matched microbial peptides.

Maps exact and anchor-bag microbial peptides to UHGP genomes, then to MGnify GTDB
lineages, and assigns each unique peptide to the lowest common ancestor (LCA) of all
genomes it hits. Mass-only microbial rescues remain in the distinct-peptide denominator
as unresolved because their peptide-only matches carry no genome evidence.

Produces:
  summary/fig5.pdf / .svg / .png     the composite: design, descriptive reproducibility,
                                     source attribution, LCA depth and taxonomic containment
  summary/fig5_preview.png           the same drawing at screen resolution
  summary/species_by_sample_nbt.*    supplement: distinct peptides per species per run
  summary/species_by_sample_dots_nbt.*  the same matrix drawn as dots
  summary/species_by_sample_legend.*  standalone depth-fill and dot-size legend
  summary/prediction_conversion_nbt.*  supplement: share of appended search-space entries
                                     with run-level peptide support
  summary/species_by_sample.csv      the matrix behind both supplements
"""

import functools
import json
import math
import textwrap
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import combinations, pairwise
from pathlib import Path

import matplotlib as mpl
from alphapepttools.pl.colors import BaseColormaps

mpl.use("Agg")
import matplotlib.axes
import matplotlib.figure
import matplotlib.image
import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import typer
from loguru import logger
from matplotlib.colors import to_hex
from matplotlib.patches import Arc, Ellipse, FancyBboxPatch, Patch, Polygon

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import BaseColors, BasePalettes
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import label_axes
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.attribution import (
    GROUPS,
    TIER_GROUP,
    attribute_rows,
    load_reference_hits,
    tier_controls,
    tier_table,
)
from experiments.metaproteomics_explorations.cli import (
    DEFAULT_OUTPUT_ROOT,
    _file_identity,
    _frozen_file_identities,
    _sha256,
    _validate_file_identity,
    _write_json_atomic,
    validate_frozen_root_provenance,
)
from experiments.metaproteomics_explorations.dda_verification import (
    DECOY_PREFIX,
    EXPERIMENT_NAME,
    PREDICTION_TAG,
    PSM_COLUMNS,
    validated_analysis_identity,
    validated_run_searches,
)
from experiments.metaproteomics_explorations.manuscript import (
    BODY_PT,
    DOUBLE_COLUMN_MM,
    MAX_FIGURE_HEIGHT_MM,
    SOURCE_COLORS,
    export_matplotlib_publication_figure,
    mm_to_inches,
    publication_figure_size,
)
from experiments.metaproteomics_explorations.manuscript import (
    manuscript_style as _manuscript_style,
)

# Filename stem of the composite, which is the manuscript's figure number rather than a
# description of the contents: the artwork ships under the name the submission cites, so
# nothing is renamed between regeneration and submission. The supplements keep descriptive
# names because they are cited as supplementary items, not by number.
COMPOSITE_STEM = "fig5"


RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]
PREDS_SEARCH_ARM = "preds"
UHGP90_SEARCH_ARM = "uhgp90"
UHGP90_STANDARD_SEARCH_ARM = "uhgp90_standard"
# Figure 5's taxonomic peptide population comes from one pooled search: every analysed mzML is
# searched against one FASTA of the UHGP-90 + human + cRAP catalogue with every analysed run's
# retained predictions appended, the same basis panel b's per-run arms extend.
POOLED_SUPPORT_SPACE = UHGP90_SEARCH_ARM
POOLED_SUPPORT_SEARCH_RELATIVE = Path("verification") / "search" / POOLED_SUPPORT_SPACE
SPECTRUM_IDENTIFIER_COLUMNS = ("Spectrum", "Spectrum ID", "Scan", "Scan Number")
TREE_RANKS = ["phylum", "genus", "species"]
TAXONOMY_SPECIFICITY_RANKS = ["species", "genus", "family", "order", "class", "phylum", "domain"]
TAXONOMY_SPECIFICITY_LABELS = {rank: f"{rank.capitalize()}-level LCA" for rank in TAXONOMY_SPECIFICITY_RANKS}
TAXONOMY_SPECIFICITY_LABELS["unresolved"] = "Unresolved"
# One warm/cool theme runs through the composite. Workflow and taxonomy use muted cool
# colours; warm orange is reserved for material that remains unmatched or unresolved; grey
# marks cRAP, pooled remainders and original-basis counts. Ordered taxonomic depth still uses
# a sequential ramp, while named clades retain distinct qualitative hues, but all taxonomy
# colours now stay in the same cool family.
TAXONOMY_SPECIFICITY_CMAP = "PuBuGn_r"
TAXONOMY_SPECIFICITY_CLIP = (0.05, 0.82)
# Radial taxonomic containment: concentric phylum, genus and species bands extend
# outward from a central hub. Each parent keeps its top-N children and pools the rest
# into one sibling, so the displayed children remain a partition of the parent span.
TREE_CAPS = {"phylum": 5, "genus": 4, "species": 3}
# Below the phylum ring a named child must also hold this share of its parent. Without a
# floor, taxa carrying a handful of rows claim a full angular slot and a rim label.
TREE_MIN_PARENT_SHARE = 0.02
# Outer radius per rank, in axis units with rmax = 1. ``root`` is also the hub disc
# radius. Each rank's band begins at its parent's radius. The remaining radius is split
# between the leaf bar track and the rim labels, whose longest binomial needs roughly a
# quarter of the radius.
TREE_RING_RADII = {"root": 0.175, "phylum": 0.255, "genus": 0.46, "species": 0.615}
TREE_BAR_BASE = 0.635
TREE_BAR_SPAN = 0.115
TREE_BAR_WIDTH_FRACTION = 0.68
TREE_LABEL_RADIUS = 0.765
TREE_SECTOR_ALPHA = {"phylum": 0.34, "genus": 0.72, "species": 0.86}
# No rim label may reach past this radius, which is what the measured geometry scale solves
# for; leaving the last 1.5% of the radius clear keeps the labels off the axes edge.
TREE_LABEL_LIMIT = 0.985
# The fit loop grows the tree until its ink reaches its own box. Four passes is two more than
# the real tree needs; the tolerance is a fifth of a millimetre on a 112 mm disc, below which
# another pass would only re-render the figure to move a label by less than a stroke width.
# The hub block's line spacing and the clearance between its corners and the disc's own
# outline. The spacing is a constant because _annotate_tree_hub measures the block with it
# before drawing with it, and a measurement taken at a different spacing is not one.
TREE_HUB_LINESPACING = 1.45
TREE_HUB_PAD_MM = 0.6
TREE_FIT_PASSES = 4
TREE_FIT_TOLERANCE = 0.002
# The fit targets this share of the box, not all of it. Filling the box exactly puts rim ink
# on the page edge above and on the key strip below, with nothing left for print trim; 1.5%
# of a 112.5 mm disc is 1.7 mm of clearance, and matches TREE_LABEL_LIMIT's reasoning.
TREE_FIT_FILL = 0.985
# Wedge left empty at 12 o'clock, carrying the rank names instead of sectors.
TREE_GAP_DEG = 22.0
TREE_RANK_LABEL_DEG = 90.0
TREE_KEY_TITLE = "bar length (log10)"
# The key is one row: the caption, then a sample bar per decade with its count beside it. The
# caption takes this share of the row and the bars split the rest, each drawn at its own log
# length inside its slot so the three read as three lengths rather than three blocks.
TREE_KEY_CAPTION_SHARE = 0.34
TREE_KEY_BAR_SHARE = 0.62
TREE_KEY_BAR_H = 0.34
TREE_KEY_LABEL_GAP = 0.012
# The key's title is wider than the bars it captions, so its box is shifted left at draw time
# until the string ends inside the canvas. This is the clearance kept at the right edge; a box
# placed by eye here ran the title off the page.
TREE_KEY_MARGIN = 0.006
# Five cool qualitative hues for the displayed phyla. Exact colours are not reused by the
# resolution or provenance encodings, even though all three share the cool theme.
_QUALITATIVE_COLORS = BasePalettes.get("qualitative", n=9)
TREE_PHYLUM_COLORS = (
    to_hex(_QUALITATIVE_COLORS[0]),
    to_hex(_QUALITATIVE_COLORS[1]),
    to_hex(BaseColormaps.get("BuPu_r")(0.45)),
    to_hex(_QUALITATIVE_COLORS[3]),
    to_hex(_QUALITATIVE_COLORS[6]),
)
# Named genera retain their phylum hue. Tints are assigned by genus name rather than
# abundance, so changing the cohort does not turn shade into a second count encoding. The
# extra tint covers the lone below-threshold child that is named rather than pooled.
TREE_GENUS_TINT_FRACTIONS = (0.0, 0.16, 0.32, 0.48, 0.64)
TREE_POOLED_FILL = to_hex(BaseColors.get("grey", lighten=-0.55))
TREE_POOLED_TEXT = to_hex(BaseColors.get("grey", lighten=-1.9))
TREE_INK = to_hex(BaseColors.get("black"))


# Composite overview: the left column stacks the design, assignment, descriptive Jaccards,
# source attribution and LCA ladder; the taxonomic containment hierarchy takes the right
# column. The strip beneath it carries only the bar-length key, while the source count
# occupies the hierarchy's clear top-left corner.
# The canvas height is SOLVED, not chosen. A disc inscribed in a column takes the smaller of
# that column's two dimensions, so a canvas shorter than the column is wide leaves the unused
# millimetres as blank page beside the circle -- 113 mm left 11 mm of the tree column dead and
# charged the shortfall to the violin. Setting the height so the disc becomes width-bound
# spends those millimetres twice over: the disc grows to the full column width, and the left
# column gets the same 11 mm for panels b and c.
# Every panel carries one line of title at body size, so each slot reserves a band for it. One
# 5 pt line sets in a 2.4 mm ascender-to-descender box; 3.6 mm leaves the panel below it a
# millimetre of air without opening a gap the eye reads as a break.
@functools.cache
def _text_extent_mm(text: str, point_size: float, linespacing: float) -> tuple[float, float]:
    """Advance width and full stack height of ``text`` in mm, set in the manuscript font.

    Measured through a renderer rather than a font table, because the layout a panel is solved
    against has to be the layout matplotlib will draw: `TextPath` reports ink extents, which
    run about 0.25 mm narrow at this size because they drop the side bearings, and a panel
    solved against ink would seat its labels a quarter-millimetre off the edge it reserved.
    """
    with _manuscript_style():
        fig = plt.figure(figsize=(1.0, 1.0))
        artist = fig.text(0.0, 0.0, text, fontsize=point_size, linespacing=linespacing)
        box = artist.get_window_extent(fig.canvas.get_renderer())
        inches_per_mm, dpi = mm_to_inches(1.0), fig.dpi
        plt.close(fig)
    return box.width / dpi / inches_per_mm, box.height / dpi / inches_per_mm


OVERVIEW_TITLE_MM = 3.6
OVERVIEW_TREE_X = 0.405
OVERVIEW_TREE_W = 0.585
# Once the disc is width-bound, a taller strip grows the canvas instead of shrinking the
# circle. The strip clears the six o'clock rim labels and holds the tree bar-length key.
OVERVIEW_STRIP_MM = 14.5
# The tree's title band comes out of the canvas too, for the same reason as the strip: taking it
# out of the tree box instead would make the disc height-bound again and shrink it by the very
# millimetres the solved height just bought. The band also holds the one-line source funnel
# text under the title: rim labels are fitted to the tree box, so the band above it is the
# one place near the disc a label can never reach.
TREE_FUNNEL_LINESPACING = 1.35
TREE_FUNNEL_BELOW_MM = 0.8
OVERVIEW_TREE_TITLE_MM = (
    OVERVIEW_TITLE_MM
    + _text_extent_mm("0", plot_settings.font_sizes["small"], TREE_FUNNEL_LINESPACING)[1]
    + TREE_FUNNEL_BELOW_MM
)
OVERVIEW_HEIGHT_MM = OVERVIEW_TREE_W * DOUBLE_COLUMN_MM + OVERVIEW_STRIP_MM + OVERVIEW_TREE_TITLE_MM
OVERVIEW_STRIP_FRACTION = OVERVIEW_STRIP_MM / OVERVIEW_HEIGHT_MM
OVERVIEW_TREE_BOX = (
    OVERVIEW_TREE_X,
    OVERVIEW_STRIP_FRACTION,
    OVERVIEW_TREE_W,
    1.0 - OVERVIEW_STRIP_FRACTION - OVERVIEW_TREE_TITLE_MM / OVERVIEW_HEIGHT_MM,
)
FIGURES_PROVENANCE_NAME = "FIGURES_PROVENANCE.json"
FIGURES_PROVENANCE_SCHEMA = "metaproteomics_figures/v2"
FIGURE_SEARCH_ARMS = (PREDS_SEARCH_ARM, UHGP90_SEARCH_ARM, UHGP90_STANDARD_SEARCH_ARM)
# Frames the composite is drawn from, written by ``taxonomy`` so ``redraw`` can rebuild the figure
# without recomputing support and taxonomy.
SUPPORTED_ROWS_NAME = "fig5_supported_rows.parquet"
PEPTIDE_LCA_NAME = "fig5_peptide_lca.parquet"
UHGP90_ASSIGNMENTS_STEM = "fig5_search_assignments_uhgp90"
ATTRIBUTION_CONTROLS_NAME = "fig5_attribution_controls.csv"
ATTRIBUTION_TIERS_NAME = "fig5_attribution_tiers.csv"
FIGURE_OUTPUT_NAMES = (
    "fig5.pdf",
    ATTRIBUTION_CONTROLS_NAME,
    ATTRIBUTION_TIERS_NAME,
    "fig5.svg",
    "fig5.png",
    "fig5_preview.png",
    "species_by_sample_legend.pdf",
    "species_by_sample_legend.svg",
    "species_by_sample_legend.png",
    f"{UHGP90_ASSIGNMENTS_STEM}.csv",
    f"{UHGP90_ASSIGNMENTS_STEM}_by_run.csv",
    SUPPORTED_ROWS_NAME,
    PEPTIDE_LCA_NAME,
    "species_by_sample.csv",
    "species_by_sample.png",
    "species_by_sample_nbt.pdf",
    "species_by_sample_nbt.svg",
    "species_by_sample_nbt.png",
    "species_by_sample_dots.png",
    "species_by_sample_dots_nbt.pdf",
    "species_by_sample_dots_nbt.svg",
    "species_by_sample_dots_nbt.png",
    "prediction_conversion.csv",
    "prediction_conversion.png",
    "prediction_conversion_nbt.pdf",
    "prediction_conversion_nbt.svg",
    "prediction_conversion_nbt.png",
)
OVERVIEW_KEY_BOX = (0.700, 0.974, 0.294, 0.024)
# The bottom strip holds the phylum key for the taxonomy disc and clearance for its
# six-o'clock rim labels. Panel d keeps its own provenance annotations beside a smaller
# donut, so neither key is detached from the plot it explains.
OVERVIEW_PHYLUM_KEY_BOX = (0.590, 0.006, 0.404, 0.064)
OVERVIEW_PHYLUM_KEY_COLUMNS = 3
#
# Row c is a donut-with-labels beside a ladder. The donut and its five-row annotation list
# share one panel box and one title.
#
# Row b's height is chosen for its panels' shape: each of the pair owns about 26 mm of axes
# width, and the row's axes height matches it so both panels read as roughly square tiles.
#
# The schematic is taller than its drawing strictly needs, deliberately: the two rows' TOTAL
# is what fixes row c's top edge, and a deeper top sits further from the disc's centre, where
# the rim-label circle has curved away -- so the schematic's height is what BUYS row c the
# width its donut and ladder are drawn at. The schematic spends the gift on itself too: its
# icon radius is a fraction of its panel height, so a taller panel draws bigger icons rather
# than the same icons further apart.
OVERVIEW_SIMILARITY_MM = 26.0
# Floors, not heights. Below these the panel is squashed rather than compact, and the layout
# has to be re-solved instead of silently drawing over itself.
OVERVIEW_SCHEMATIC_MM = 47.0
OVERVIEW_SCHEMATIC_MIN_MM = 28.0
OVERVIEW_SIMILARITY_MIN_MM = 20.0
OVERVIEW_TITLES = {
    "schematic": "Replicate design of the four arms",
    "assignment": "Search assignments",
    "similarity": "Replicate similarity",
    "provenance": "Sources of identified rows",
    "specificity": "Taxonomic resolution reached",
    "tree": "GTDB taxonomic containment",
}
OVERVIEW_PANEL_LETTERS = {
    "schematic": "a",
    "assignment": "b",
    "similarity": "c",
    "provenance": "d",
    "specificity": "e",
    "tree": "f",
}
OVERVIEW_PANEL_LETTER_INSET_MM = 1.0
OVERVIEW_PANEL_TITLE_OFFSET_MM = 4.0


# Panel b's fill key sits under its title, in the band above the row-b axes. Its height is
# the measured two-line stack plus the gap that separates it from the axes below.
ASSIGNMENT_KEY_LABELS = ("Catalogue entry", "Appended AlphaNovo entry")
ASSIGNMENT_KEY_LINESPACING = 1.35
ASSIGNMENT_KEY_SWATCH_MM = (2.4, 1.5)
ASSIGNMENT_KEY_TEXT_GAP_MM = 0.8
ASSIGNMENT_KEY_BELOW_MM = 1.2


def _assignment_key_mm() -> float:
    """Height of panel b's fill key in mm, measured from its two labels."""
    _, height = _text_extent_mm(
        "\n".join(ASSIGNMENT_KEY_LABELS), plot_settings.font_sizes["small"], ASSIGNMENT_KEY_LINESPACING
    )
    return height + ASSIGNMENT_KEY_BELOW_MM


# Millimetres each panel draws outside its own axes, as (below, above). Every panel pays
# its title from the band above; the two row-b axes start and end on the same lines, so
# the similarity panel's band above carries panel b's key height too.
OVERVIEW_ROW_B_TITLE_MM = OVERVIEW_TITLE_MM + _assignment_key_mm()
OVERVIEW_LABEL_BAND_MM = {
    "schematic": (0.0, OVERVIEW_TITLE_MM),
    "assignment": (8.5, OVERVIEW_ROW_B_TITLE_MM),
    "similarity": (6.0, OVERVIEW_ROW_B_TITLE_MM),
    "specificity": (0.0, OVERVIEW_TITLE_MM),
}
# Renderer rounding allowed when checking a panel against its slot, in millimetres. A quarter
# of the thinnest stroke the artwork spec permits, so nothing it admits can be seen.
OVERVIEW_SLOT_TOLERANCE_MM = 0.05
# (left, width) per left-column panel. Row b splits into the assignment panel and the
# descriptive Jaccard panel; each pays its own y-label inset from its half.
OVERVIEW_ROW_B_SPLIT = 0.1955
OVERVIEW_ASSIGNMENT_INSET = 0.052
OVERVIEW_SIMILARITY_INSET = 0.055
OVERVIEW_COLUMN_X = {
    "schematic": (0.014, 0.377),
    "assignment": (OVERVIEW_ASSIGNMENT_INSET, OVERVIEW_ROW_B_SPLIT - OVERVIEW_ASSIGNMENT_INSET),
    "similarity": (
        OVERVIEW_ROW_B_SPLIT + OVERVIEW_SIMILARITY_INSET,
        0.391 - OVERVIEW_ROW_B_SPLIT - OVERVIEW_SIMILARITY_INSET,
    ),
}
# The left column's rows, top down. Explicit because row c's boxes are solved rather than
# listed above, so the column's order can no longer be read off OVERVIEW_COLUMN_X.
OVERVIEW_ROW_ORDER = ("schematic", "similarity", "specificity")
# Row c may extend under the taxonomy tree only as far as the tree's rim labels allow, so
# the provenance panel is the remainder after the ladder and the gap; its donut is sized so
# that the widest of its direct labels still fits beside it in that remainder and the minor
# labels still stack within its height.
OVERVIEW_PROVENANCE_MM = 48.0
OVERVIEW_PROVENANCE_DONUT_MM = 20.0
OVERVIEW_PROVENANCE_LABEL_LINESPACING = 1.15
OVERVIEW_PROVENANCE_LABEL_GAP_MM = 0.6
OVERVIEW_DEPTH_MM = 35.0
OVERVIEW_ROW_C_GAP_MM = 2.0
OVERVIEW_PROVENANCE_X = 0.000
OVERVIEW_TITLE_X = 0.004
OVERVIEW_TREE_TITLE_X = OVERVIEW_TREE_X
OVERVIEW_TITLE_DROP_MM = 0.4
# Design schematic for Figure 5's four arms. Each arm holds every upstream stage fixed and
# replicates from one stage onward, so the branch point walking leftwards down the rows IS
# the design. A pale AlphaNovo-blue band and stronger blue connectors mark the stages that
# vary; the shared prefix stays neutral.
# One word per stage. Two-line headers cost the panel a whole row's worth of height for no
# extra meaning: in a diagram whose columns are icons, "Stool" and "Digest" are unambiguous.
SCHEMATIC_STAGES = ("Donor", "Stool", "Digest", "LC-MS/MS")
# Index of the first stage that varies within each arm, keyed by the arm label the violin
# panel uses. The arms and their order come from SIMILARITY_GROUPS at draw time so the two
# panels can never disagree about which arms Figure 5 shows.
SCHEMATIC_BRANCH = {
    "Technical replicates": 3,
    "Workflow replicates": 2,
    "Intra-individual": 1,
    "Inter-individual": 0,
}
SCHEMATIC_STAGE_X = (0.28, 0.47, 0.66, 0.85)
SCHEMATIC_ICON_R = 0.030
# Vertical offset of the two drawn copies at and after a branch. Two copies read as "many"
# without fanning out the n icons the panel has no room for; the run count carries the rest.
SCHEMATIC_BRANCH_DY = 0.046
# A row is only as tall as its branch pair, 2*(BRANCH_DY + ICON_R) = 0.152, and the rows are
# placed to span the panel rather than to a chosen pitch: the bottom row's lower icon sits just
# inside the axes and the top row's upper icon just under the header band. Centring them on a
# round pitch instead left 3.3 mm of the composite's slot empty below the last row, which on a
# tiled column is dead page rather than a margin.
SCHEMATIC_ROW_Y = (0.815, 0.570, 0.325, 0.080)
# Where the row label ends and where its run count starts. The count trails the last icon
# rather than sitting at the axes edge, which a full-bleed panel would clip.
SCHEMATIC_LABEL_X = 0.15
SCHEMATIC_COUNT_X = 0.92
SCHEMATIC_STOOL_FILL = to_hex(BaseColors.get("grey", lighten=0.45))
SCHEMATIC_VARIANT_COLOR = to_hex(BASELINE_COLORS["AlphaNovo"])
SCHEMATIC_VARIANT_ALPHA = 0.10
SCHEMATIC_VARIANT_LINEWIDTH = 0.65
SCHEMATIC_SHARED_LINEWIDTH = 0.4
SCHEMATIC_BAND_PAD_X = 0.012
SCHEMATIC_BAND_PAD_Y = 0.012

# Supplementary species-by-sample panel. Figure 5 pools all 58 runs into one containment
# hierarchy, so it cannot say whether a clade is carried by every run or by one deep run.
#
# 25 rows is where the cap stops buying signal: the top 25 species hold 56% of the
# species-resolved peptide observations and every one of them appears in at least 53 of the 58
# runs, so the drawn block is dense. Past that the tail is 2,399 species contributing a median
# of one peptide per run, which is a ragged block of near-empty cells. They are not dropped --
# the pooled row carries them, so a column still sums to that run's species-resolved total.
SPECIES_BY_SAMPLE_CAP = 25
# Counts run 1 to 1,394 with a median of 1, so the ramp has to be logarithmic; on a linear one
# everything but a handful of cells is the same colour. Absent is drawn white rather than as
# the ramp's zero, because "this run has none" is a different statement from "this run has few".
#
# The ramp is magma reversed: cream, salmon, magenta, purple, near-black. It spans the widest
# range of the perceptually uniform maps, which is what a matrix of 1,450 cells needs to be
# read at all. It sits a millimetre from the phylum track carrying Figure 5's clade hues, and
# the only place their hues meet is its palest cream against the gold clade -- where lightness
# separates them completely. Clipped off both ends so the smallest count still reads as a value
# rather than as an absent cell, and the largest is not flat black.
SPECIES_BY_SAMPLE_CMAP = "magma_r"
SPECIES_BY_SAMPLE_CLIP = (0.06, 0.94)
SPECIES_ABSENT_FILL = "#FFFFFF"
SPECIES_DEPTH_FILL = to_hex(BaseColors.get("grey", lighten=-0.9))
SPECIES_TAIL_FILL = to_hex(BaseColors.get("grey", lighten=0.35))
# The panel's height is content-driven: a row has to hold one line of 5 pt type, and the margin
# is the depth bar, arm labels and colour bar. Widening the cap grows the canvas rather than
# squeezing the rows, and the figure refuses itself if that crosses the artwork ceiling.
#
# 2.9 mm is the row floor, not a preference: 5 pt type is 1.76 mm of cap height and its
# ascender-to-descender box is 2.4 mm, so a tighter pitch sets the binomials touching.
SPECIES_ROW_MM = 2.9
SPECIES_BY_SAMPLE_MARGIN_MM = 37.0
# Boxes are (left, bottom, width, height) in figure fractions. Left to right the row runs
# labels, phylum track, cells, colour bar; the label pad is what holds the labels clear of the
# track, since they are the cells' own tick labels and would otherwise start against it.
SPECIES_HEATMAP_BOX = (0.121, 0.130, 0.810, 0.662)
SPECIES_PHYLUM_BOX = (0.108, 0.130, 0.009, 0.662)
SPECIES_LABEL_PAD_PT = 9.0
SPECIES_DEPTH_BOTTOM = 0.820
SPECIES_DEPTH_H = 0.160
SPECIES_COLORBAR_BOX = (0.941, 0.130, 0.011, 0.662)
# Dot-plot variant of the same matrix. Area carries the count and colour carries the clade, so
# the phylum track the heatmap needs becomes redundant and so does the colour bar -- the box
# runs to the page edge instead, which the heatmap cannot do and which buys wider columns.
#
# Radii are in points, and the ceiling is the grid cell: at 58 columns in 160 mm a column is
# 2.75 mm and a row is 2.9 mm, so a dot over about 7 pt across touches its neighbour and stops
# being a per-cell reading.
SPECIES_DOT_BOX = (0.121, 0.130, 0.873, 0.662)
SPECIES_DOT_RADIUS_MIN = 0.55
SPECIES_DOT_RADIUS_MAX = 3.4
SPECIES_DOT_GUIDE = to_hex(BaseColors.get("grey", lighten=0.55))
SPECIES_DOT_KEY_TICKS = (1, 10, 100, 1000)
SPECIES_LEGEND_WIDTH_MM = plot_settings.preset_sizes["0.5"]
SPECIES_LEGEND_HEIGHT_MM = 4.5


app = typer.Typer(add_completion=False, help=__doc__)


def _load_lineages(metadata: Path) -> pd.DataFrame:
    """Genome -> GTDB rank columns, from the MGnify metadata TSV."""
    meta = pd.read_csv(metadata, sep="\t", usecols=["Genome", "Lineage"])
    ranks = meta["Lineage"].str.split(";", expand=True)
    ranks.columns = RANKS[: ranks.shape[1]]
    for r in RANKS:
        ranks[r] = ranks[r].str.split("__").str[1].replace("", pd.NA)
    ranks["Genome"] = meta["Genome"].str.replace(r"\.\d+$", "", regex=True)
    return ranks


def _exact_peptide_genomes(hits: Path) -> pd.DataFrame:
    """``peptide, Genome`` pairs from the exact hit table, one row per matched protein."""
    df = pd.read_csv(hits, sep="\t", usecols=["peptide", "protein_id"])
    df["Genome"] = df["protein_id"].str.rsplit("_", n=1).str[0]
    return df[["peptide", "Genome"]]


def _bag_peptide_genomes(hits: Path) -> pd.DataFrame:
    """``peptide, Genome`` pairs from the anchor-bag rescue table.

    Already reduced to genomes by ``cli.py fold-bags``: only the genome reaches the LCA, and
    a pattern hits tens of proteins inside one genome, so carrying protein ids this far costs
    a large multiple of the rows for no additional resolution.
    """
    df = pd.read_csv(hits, sep="\t", usecols=["peptide", "genome"])
    return df.rename(columns={"genome": "Genome"})


def _peptide_lca(
    exact_hits: Path,
    bag_hits: Path | None,
    lineages: pd.DataFrame,
    *,
    peptide_universe: set[str] | None = None,
) -> pd.DataFrame:
    """Assign each normalized microbial peptide to an LCA or an unresolved row.

    A bag-rescued peptide carries genome hits and enters on the same footing as an exact
    peptide. Its genome set must be complete: a truncated set agrees at ranks the full set
    would not, which reads as better resolution instead of missing data.

    Grouping happens on the NORMALIZED peptide, the key every downstream join uses. The hit
    tables carry raw spellings, so two spellings of one normalized peptide would otherwise
    each get an LCA over half the genome set -- both over-resolved -- and the joins on
    ``norm`` would then duplicate every prediction row that matched both spellings.
    ``peptide_universe`` also retains mass-only microbial peptides as unresolved: a
    peptide-only mass match carries no genome evidence and must not invent a lineage.
    """
    frames = [_exact_peptide_genomes(exact_hits)]
    if bag_hits is not None:
        frames.append(_bag_peptide_genomes(bag_hits))
    df = pd.concat(frames, ignore_index=True)
    df["norm"] = df["peptide"].map(normalize_peptide_sequence)
    df = df.drop_duplicates(["norm", "Genome"])[["norm", "Genome"]]
    df = df.merge(lineages, on="Genome", how="left")
    logger.info(
        f"{df['norm'].nunique():,} unique peptides over {len(df):,} peptide-genome pairs "
        f"from {len(frames)} hit source(s)"
    )

    grp = df.groupby("norm")
    nun = grp[RANKS].nunique()
    complete = grp[RANKS].count().eq(grp.size(), axis=0)
    first = grp[RANKS].first()
    # Missing metadata for any matched genome prevents resolution at that rank.
    resolved = ((nun == 1) & complete).cummin(axis=1)
    lca = first.where(resolved).reset_index()
    if peptide_universe is None:
        return lca
    lca = lca[lca["norm"].isin(peptide_universe)]
    missing = sorted(peptide_universe - set(lca["norm"]))
    unresolved = pd.DataFrame({"norm": missing}, columns=["norm", *RANKS])
    return pd.concat([lca, unresolved], ignore_index=True).sort_values("norm").reset_index(drop=True)


# Panel d's slices are ``attribution.GROUPS``, each labelled directly. Microbial keeps the
# tree's teal; the other shades are solved against the ring test, which holds every pair
# thirty CIELAB units apart and every slice twenty from the neighbouring panels' colours.
SOURCE_BREAKDOWN = GROUPS
SOURCE_RING_COLORS = {
    "microbial": to_hex(BaseColormaps.get("PuBuGn_r")(0.22)),
    "phage": to_hex(BaseColormaps.get("YlGn_r")(0.35)),
    "human": to_hex(BaseColormaps.get("BuPu_r")(0.1)),
    "diet": to_hex(BaseColormaps.get("YlOrBr_r")(0.6)),
    "fungi": to_hex(BaseColormaps.get("Reds_r")(0.72)),
    "eukaryota": to_hex(BaseColormaps.get("RdPu_r")(0.47)),
    "contaminant": to_hex(BaseColormaps.get("Greys_r")(0.23)),
    "unmatched": to_hex(BaseColors.get("orange")),
}
assert set(SOURCE_RING_COLORS) == {key for key, _ in SOURCE_BREAKDOWN}


def _fmt(n: float) -> str:
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.0f}k"
    return f"{n:.0f}"


def _display_taxon(name: object) -> str:
    """Return a display taxon name without the GTDB database underscores."""
    return str(name).replace("_", " ")


@dataclass
class TaxonNode:
    """One displayed taxon in the radial containment hierarchy.

    :func:`_place_tree` fills ``theta``, ``theta_min``, ``theta_max`` and ``radius``.
    Until then the node carries only its identity, prediction-row count and children.
    """

    key: str
    name: str
    rank: str
    n_rows: int
    phylum: str | None
    pooled: bool = False
    children: list["TaxonNode"] = field(default_factory=list)
    theta: float = 0.0
    theta_min: float = 0.0
    theta_max: float = 0.0
    radius: float = 0.0


def _walk_tree(node: TaxonNode) -> Iterator[TaxonNode]:
    """Yield ``node`` and every descendant, parents before children."""
    yield node
    for child in node.children:
        yield from _walk_tree(child)


def _tree_leaves(root: TaxonNode) -> list[TaxonNode]:
    """Return the childless nodes in depth-first order, which is the drawn slot order."""
    return [node for node in _walk_tree(root) if not node.children]


def _split_children(counts: pd.Series, cap: int, min_rows: float) -> tuple[list[tuple[str, int]], int, int]:
    """Split a rank's counts into named children and one pooled remainder.

    A pool of one is not a pool. When the cap and the share floor would hold back a single
    taxon, that taxon is named instead: "1 more species" spends a rim label and an angular slot
    saying only that something exists, and reads as a defect next to its named siblings.

    Parameters
    ----------
    counts : pandas.Series
        Prediction-row counts per child taxon, descending.
    cap : int
        Maximum number of named children.
    min_rows : float
        A named child must also carry at least this many rows; without a floor a
        single-row taxon claims a full angular slot and a rim label.

    Returns
    -------
    tuple
        ``(named, pooled_rows, pooled_taxa)`` where ``named`` is ``(name, rows)`` pairs and
        ``pooled_taxa`` is either zero or at least two.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.figures import _split_children
    >>> _split_children(pd.Series({"a": 50, "b": 2}), cap=1, min_rows=10)
    ([('a', 50), ('b', 2)], 0, 0)
    >>> _split_children(pd.Series({"a": 50, "b": 2, "c": 1}), cap=1, min_rows=10)
    ([('a', 50)], 3, 2)
    """
    ordered = [(str(name), int(rows)) for name, rows in counts.items()]
    # counts is descending and min_rows is a threshold, so the kept children are a prefix.
    named = [pair for pair in ordered[:cap] if pair[1] >= min_rows]
    remainder = ordered[len(named) :]
    if len(remainder) == 1:
        named = named + remainder
        remainder = []
    return named, sum(rows for _, rows in remainder), len(remainder)


TREE_POOL_PLURALS = {"phylum": "phyla", "genus": "genera", "species": "species"}


def _pooled_name(count: int, rank: str) -> str:
    """Name a pooled sibling in words, so the rim never shows a bare ``+N``.

    ``_split_children`` names a lone leftover rather than pooling it, so the count is never
    one and the noun is always plural.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figures import _pooled_name
    >>> _pooled_name(479, "genus")
    '479 more genera'
    >>> _pooled_name(14, "species")
    '14 more species'
    """
    assert count >= 2, f"a pool of {count} should have been named by _split_children, not pooled"
    return f"{count} more {TREE_POOL_PLURALS[rank]}"


def _build_taxonomy_tree(micro: pd.DataFrame) -> TaxonNode:
    """Build the phylum -> genus -> species containment hierarchy for the radial panel.

    Every node's count is prediction rows whose LCA reaches that taxon. Each rank keeps its
    top :data:`TREE_CAPS` children and folds the rest into one pooled sibling, so a parent's
    drawn children sum to the rows that reach the next rank, not to the parent. Lineages that
    stop at the parent's rank have no child to sit under. That shortfall is the resolution the
    hub text reports. Bar lengths are log10 of prediction rows: counts span five orders of
    magnitude here, so a proportional bar leaves most leaves below the visible floor while
    the pooled sibling takes the whole span. Lengths are therefore not additive.

    Parameters
    ----------
    micro : pandas.DataFrame
        One row per microbial prediction row, carrying the :data:`RANKS` columns with
        values missing below each row's deepest resolved rank.

    Returns
    -------
    TaxonNode
        The hub node, whose count is the number of rows resolved to phylum.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.figures import _build_taxonomy_tree
    >>> micro = pd.DataFrame(
    ...     {
    ...         "phylum": ["Bacillota", "Bacillota", "Bacillota", None],
    ...         "genus": ["Blautia", "Blautia", None, None],
    ...         "species": ["Blautia wexlerae", None, None, None],
    ...     }
    ... )
    >>> hub = _build_taxonomy_tree(micro)
    >>> hub.n_rows, [(node.name, node.n_rows) for node in hub.children]
    (3, [('Bacillota', 3)])
    >>> [(node.name, node.n_rows) for node in hub.children[0].children]
    [('Blautia', 2)]
    """
    resolved = micro[micro["phylum"].notna()]
    hub = TaxonNode("hub", "Microbial", "root", len(resolved), None)
    phyla = resolved["phylum"].value_counts()
    # No share floor at the phylum band: the cap already holds it to a handful of sectors,
    # and the smallest named phyla are exactly the ones a share floor would silence.
    named_phyla, pooled_phyla_rows, pooled_phyla = _split_children(phyla, TREE_CAPS["phylum"], 0)
    for phylum, phylum_rows in named_phyla:
        phylum_node = TaxonNode(f"phylum:{phylum}", phylum, "phylum", phylum_rows, phylum)
        hub.children.append(phylum_node)
        in_phylum = resolved[resolved["phylum"] == phylum]
        genera = in_phylum.loc[in_phylum["genus"].notna(), "genus"].value_counts()
        named_genera, pooled_genus_rows, pooled_genera = _split_children(
            genera, TREE_CAPS["genus"], TREE_MIN_PARENT_SHARE * phylum_rows
        )
        for genus, genus_rows in named_genera:
            genus_node = TaxonNode(f"genus:{phylum}:{genus}", genus, "genus", genus_rows, phylum)
            phylum_node.children.append(genus_node)
            in_genus = in_phylum[in_phylum["genus"] == genus]
            species = in_genus.loc[in_genus["species"].notna(), "species"].value_counts()
            named_species, pooled_species_rows, pooled_species = _split_children(
                species, TREE_CAPS["species"], TREE_MIN_PARENT_SHARE * genus_rows
            )
            for name, rows in named_species:
                genus_node.children.append(TaxonNode(f"species:{phylum}:{genus}:{name}", name, "species", rows, phylum))
            if pooled_species:
                genus_node.children.append(
                    TaxonNode(
                        f"species-pool:{phylum}:{genus}",
                        _pooled_name(pooled_species, "species"),
                        "species",
                        pooled_species_rows,
                        phylum,
                        pooled=True,
                    )
                )
        if pooled_genera:
            phylum_node.children.append(
                TaxonNode(
                    f"genus-pool:{phylum}",
                    _pooled_name(pooled_genera, "genus"),
                    "genus",
                    pooled_genus_rows,
                    phylum,
                    pooled=True,
                )
            )
    if pooled_phyla:
        hub.children.append(
            TaxonNode(
                "phylum-pool", _pooled_name(pooled_phyla, "phylum"), "phylum", pooled_phyla_rows, None, pooled=True
            )
        )
    return hub


@dataclass(frozen=True)
class TreeGeometry:
    """Containment-band radii, bar track and label radius, all with rmax = 1."""

    rings: dict[str, float]
    bar_base: float
    bar_span: float
    label_radius: float


def _tree_geometry(scale: float) -> TreeGeometry:
    """Scale the nominal tree geometry so the rim labels end inside the axes."""
    return TreeGeometry(
        rings={rank: radius * scale for rank, radius in TREE_RING_RADII.items()},
        bar_base=TREE_BAR_BASE * scale,
        bar_span=TREE_BAR_SPAN * scale,
        label_radius=TREE_LABEL_RADIUS * scale,
    )


def _tree_leaf_label(leaf: TaxonNode) -> str:
    """Return a leaf's rim label: name plus its prediction-row count.

    Every bar carries its own count, so a reader never has to measure a log-scaled bar
    against the ruler to recover a number. The repeated genus of a species binomial is
    abbreviated because the full binomial needs a third of the radius; exact names and
    counts both stay available in the node table.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figures import TaxonNode, _tree_leaf_label
    >>> _tree_leaf_label(TaxonNode("s", "Blautia_A wexlerae_A", "species", 5, "Bacillota"))
    'B. wexlerae A · 5'
    >>> _tree_leaf_label(TaxonNode("p", "19 more phyla", "phylum", 5, None, pooled=True))
    '19 more phyla · 5'
    """
    if leaf.pooled:
        return f"{leaf.name} · {_fmt(leaf.n_rows)}"
    genus, _, epithet = leaf.name.partition(" ")
    stem = _display_taxon(leaf.name) if not epithet else f"{genus[0]}. {_display_taxon(epithet)}"
    return f"{stem} · {_fmt(leaf.n_rows)}"


def _place_tree(root: TaxonNode, geometry: TreeGeometry) -> float:
    """Assign equal leaf slots, descendant angular bounds and rank radii.

    Leaves take equal angular slots rather than slots proportional to their counts. Two
    sectors hold most of the signal, so proportional slots would crush every deep group
    into an unlabelled sliver. Magnitude is carried by the outer leaf bars instead. Each
    internal interval is the exact union of its descendant leaf slots.

    Returns
    -------
    float
        The angular width of one leaf slot, in radians.
    """
    leaves = _tree_leaves(root)
    slot_deg = (360.0 - TREE_GAP_DEG) / len(leaves)
    slot = np.deg2rad(slot_deg)
    first = 90.0 - TREE_GAP_DEG / 2.0
    for index, leaf in enumerate(leaves):
        leaf.theta = np.deg2rad(first - (index + 0.5) * slot_deg)
        leaf.theta_min = leaf.theta - slot / 2.0
        leaf.theta_max = leaf.theta + slot / 2.0

    def place(node: TaxonNode) -> None:
        node.radius = geometry.rings[node.rank]
        if node.children:
            for child in node.children:
                place(child)
            node.theta = float(np.mean([child.theta for child in node.children]))
            node.theta_min = min(child.theta_min for child in node.children)
            node.theta_max = max(child.theta_max for child in node.children)

    place(root)
    return slot


def _tree_label_scale(ax: mpl.axes.Axes, leaves: list[TaxonNode], label_pt: float) -> float:
    """Measure every rim label against the box edge it actually points at, and return the scale.

    The label strip is a fixed number of millimetres wide but a share of the radius that
    grows as the panel shrinks, so the standalone and composite renderings need different
    tree sizes. Measuring beats a hand-tuned constant: the widest binomial changes with
    the data and with the reference taxonomy.

    Each label is measured **in its own direction**. Charging the widest label's length to the
    radius, as if it pointed due east, is the conservative reading and it costs real size: a
    disc inscribed in a square only touches the edge at four points, so a label 19 degrees off
    a cardinal reaches |cos 19| = 0.95 of its length towards the edge and the other 5% is
    blank. It also mis-states the other axis -- a label at six o'clock was overrunning the box
    bottom by 2.3 mm while the solver believed it had 1.5% of the radius to spare.

    A rotated label's far corner is its radial end plus half its own height across, so both
    terms enter each axis with the sine and cosine swapped.
    """
    figure = ax.get_figure()
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    probe = ax.text(0, 0, "", fontsize=label_pt, style="italic")
    box = ax.get_window_extent(renderer)
    radius_pixels = min(box.width, box.height) / 2
    usable = TREE_LABEL_LIMIT * radius_pixels
    scale = math.inf
    for leaf in leaves:
        probe.set_text(_tree_leaf_label(leaf))
        extent = probe.get_window_extent(renderer)
        length, half_height = extent.width, extent.height / 2.0
        along = abs(math.cos(leaf.theta)), abs(math.sin(leaf.theta))
        for reach, across in (along, along[::-1]):
            if reach <= 0.0:
                continue
            room = (usable - across * half_height) / reach - length
            scale = min(scale, room / (TREE_LABEL_RADIUS * radius_pixels))
    probe.remove()
    assert scale > 0.0, (
        f"the widest rim label leaves no radius for the tree at {TREE_LABEL_LIMIT:.3f} of the box; "
        f"shrink TREE_CAPS or give the panel more height"
    )
    return scale


def _tree_phylum_colors(root: TaxonNode) -> dict[str, str]:
    """Map each named phylum to its cool containment hue, in descending-count order."""
    named = [node.name for node in root.children if not node.pooled]
    return {phylum: TREE_PHYLUM_COLORS[index % len(TREE_PHYLUM_COLORS)] for index, phylum in enumerate(named)}


def _tree_tint_color(color: str, fraction: float) -> str:
    """Mix a clade colour toward white without changing its hue family."""
    assert fraction >= 0.0
    assert fraction < 1.0
    rgb = mpl.colors.to_rgb(color)
    return to_hex(tuple(channel + (1.0 - channel) * fraction for channel in rgb))


def _tree_node_colors(root: TaxonNode) -> dict[str, str]:
    """Give each named genus a stable tint of its phylum hue.

    Species inherit their genus tint, so the colour grouping crosses the genus-to-species
    boundary. Pooled nodes stay grey and are intentionally absent from the returned mapping.
    """
    assert root.rank == "root"
    assert len(TREE_GENUS_TINT_FRACTIONS) >= TREE_CAPS["genus"]
    phylum_colors = _tree_phylum_colors(root)
    colors: dict[str, str] = {}
    for phylum in root.children:
        if phylum.pooled:
            continue
        colors[phylum.key] = phylum_colors[phylum.name]
        genera = sorted((node for node in phylum.children if not node.pooled), key=lambda node: node.name)
        assert len(genera) <= len(TREE_GENUS_TINT_FRACTIONS)
        for genus, fraction in zip(genera, TREE_GENUS_TINT_FRACTIONS[: len(genera)], strict=True):
            shade = _tree_tint_color(phylum_colors[phylum.name], fraction)
            colors[genus.key] = shade
            colors.update({species.key: shade for species in genus.children if not species.pooled})
    named_keys = {node.key for node in _walk_tree(root) if node.rank != "root" and not node.pooled}
    assert colors.keys() == named_keys
    return colors


def _tree_scale_ticks(max_rows: int) -> list[float]:
    """Return bar-length key ticks: powers of ten, thinned so the labels never collide.

    Bars are log-scaled, so decades are the natural ruler and they land at even spacing.
    Five decades would crowd an 8 mm key box at 5 pt, so above four every other decade is
    dropped rather than shrinking the type.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figures import _tree_scale_ticks
    >>> _tree_scale_ticks(457_000)
    [10.0, 1000.0, 100000.0]
    >>> _tree_scale_ticks(12_000)
    [10.0, 100.0, 1000.0, 10000.0]
    """
    decades = [10.0**power for power in range(1, 10) if 10.0**power <= max_rows]
    if not decades:
        return [float(max_rows)]
    if len(decades) > 4:
        decades = decades[::2]
    return decades


TREE_PARENT_RANK = {"phylum": "root", "genus": "phylum", "species": "genus"}


def _tree_sector_radial_bounds(node: TaxonNode, geometry: TreeGeometry) -> tuple[float, float]:
    """Return the inner and outer radii of ``node``'s rank band."""
    assert node.rank in TREE_PARENT_RANK, f"the root has no containment band: {node.key}"
    inner = geometry.rings[TREE_PARENT_RANK[node.rank]]
    outer = geometry.rings[node.rank]
    assert inner < outer, f"{node.rank} containment band must have positive radial width"
    return inner, outer


def _draw_taxonomy_sectors(
    ax: mpl.axes.Axes,
    root: TaxonNode,
    geometry: TreeGeometry,
    color_of: Callable[[TaxonNode], str],
) -> dict[str, Patch]:
    """Draw one annular sector per displayed taxon, using descendant leaf-slot bounds."""
    patches: dict[str, Patch] = {}
    for node in _walk_tree(root):
        if node.rank == "root":
            continue
        assert node.theta_min < node.theta_max, f"{node.key} has no descendant angular span"
        inner, outer = _tree_sector_radial_bounds(node, geometry)
        patch = ax.bar(
            0.5 * (node.theta_min + node.theta_max),
            outer - inner,
            width=node.theta_max - node.theta_min,
            bottom=inner,
            align="center",
            color=color_of(node),
            alpha=TREE_SECTOR_ALPHA[node.rank],
            edgecolor=BaseColors.get("white"),
            linewidth=plot_settings.linewidths["small"],
            zorder=1,
        )[0]
        patch.set_gid(f"taxonomy-sector:{node.key}")
        patches[node.key] = patch
    return patches


def _draw_tree_bars(  # noqa: PLR0913
    ax: mpl.axes.Axes,
    leaves: list[TaxonNode],
    geometry: TreeGeometry,
    slot: float,
    color_of: Callable[[TaxonNode], str],
    max_rows: int,
) -> None:
    """Draw each leaf's count as a bar on a shared baseline, aligned by a dotted lead."""
    for leaf in leaves:
        ax.plot(
            [leaf.theta, leaf.theta],
            [leaf.radius, geometry.bar_base],
            color=color_of(leaf),
            linewidth=plot_settings.linewidths["small"],
            linestyle=(0, (1, 2.5)),
            zorder=1,
        )
        ax.bar(
            leaf.theta,
            geometry.bar_span * np.log10(1 + leaf.n_rows) / np.log10(1 + max_rows),
            width=slot * TREE_BAR_WIDTH_FRACTION,
            bottom=geometry.bar_base,
            color=color_of(leaf),
            edgecolor="none",
            zorder=3,
        )


def _label_tree_leaves(
    ax: mpl.axes.Axes,
    leaves: list[TaxonNode],
    geometry: TreeGeometry,
    label_pt: float,
) -> None:
    """Write each leaf name outside its bar, reading outward from the rim."""
    for leaf in leaves:
        degrees = np.rad2deg(leaf.theta) % 360
        flipped = 90 < degrees < 270
        ax.text(
            leaf.theta,
            geometry.label_radius,
            _tree_leaf_label(leaf),
            rotation=degrees + 180 if flipped else degrees,
            rotation_mode="anchor",
            ha="right" if flipped else "left",
            va="center",
            fontsize=label_pt,
            color=TREE_POOLED_TEXT if leaf.pooled else TREE_INK,
            style="normal" if leaf.pooled else "italic",
            clip_on=False,
        )


def _annotate_tree_ranks(ax: mpl.axes.Axes, geometry: TreeGeometry, label_pt: float) -> None:
    """Name each rank boundary in the 12 o'clock wedge, which carries no sectors."""
    for rank in TREE_RANKS:
        ax.text(
            np.deg2rad(TREE_RANK_LABEL_DEG),
            geometry.rings[rank],
            rank.capitalize(),
            ha="center",
            va="center",
            fontsize=label_pt,
            color=TREE_POOLED_TEXT,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            zorder=6,
        )


def _fit_key_box(
    fig: mpl.figure.Figure,
    box: tuple[float, float, float, float],
    label_pt: float,
) -> tuple[float, float, float, float]:
    """Shift a bar-key box left until its left-aligned title ends inside the canvas.

    The title is wider than the ruler it captions, so the box's own width does not bound it
    and a hand-placed inset near the right edge clips the string. Measuring the rendered
    text is the same discipline ``_tree_label_scale`` applies to the rim labels.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    probe = fig.text(0, 0, TREE_KEY_TITLE, fontsize=label_pt)
    width = probe.get_window_extent(renderer).width / fig.bbox.width
    probe.remove()
    left = min(box[0], 1.0 - TREE_KEY_MARGIN - width)
    assert left > 0.0, (
        f"the bar-key title needs {width:.2f} of the canvas width, leaving no room for its box; "
        f"shorten TREE_KEY_TITLE or give the figure more width"
    )
    return (left, box[1], box[2], box[3])


def _tree_bar_key(
    fig: mpl.figure.Figure,
    box: tuple[float, float, float, float],
    max_rows: int,
    label_pt: float,
) -> None:
    """Draw the bar-length key as sample bars on ONE line, caption included.

    A ruler answers "how long is this bar" by making the reader carry a length across the
    figure and lay it against a scale. Sample bars answer it by showing the bar itself, which
    is the comparison the reader is already making at the rim.

    Laid out along a single baseline, caption first, so the whole key is one row of type. That
    is what lets it sit in the title band above the tree: the band is 3.6 mm and anything taller
    has to go inside the tree's own bounding box, where a corner looks empty but is only empty
    for the rim labels you happen to have -- on the long-name fixture one reaches it.
    """
    ticks = _tree_scale_ticks(max_rows)
    ax = fig.add_axes(_fit_key_box(fig, box, label_pt))
    ax.set_gid("tree-bar-key")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()
    ax.text(0.0, 0.5, TREE_KEY_TITLE, ha="left", va="center", fontsize=label_pt, color=TREE_INK)
    slot = (1.0 - TREE_KEY_CAPTION_SHARE) / len(ticks)
    for index, value in enumerate(ticks):
        start = TREE_KEY_CAPTION_SHARE + index * slot
        length = np.log10(1 + value) / np.log10(1 + max_rows)
        ax.add_patch(
            mpl.patches.Rectangle(
                (start, 0.5 - 0.5 * TREE_KEY_BAR_H),
                length * slot * TREE_KEY_BAR_SHARE,
                TREE_KEY_BAR_H,
                facecolor=TREE_POOLED_FILL,
                edgecolor="none",
            )
        )
        ax.text(
            start + slot * TREE_KEY_BAR_SHARE + TREE_KEY_LABEL_GAP,
            0.5,
            _fmt(value),
            ha="left",
            va="center",
            fontsize=label_pt,
            color=TREE_INK,
        )


def _annotate_tree_hub(
    ax: mpl.axes.Axes,
    geometry: TreeGeometry,
    resolution: dict[str, float],
    n_microbial: int,
    label_pt: float,
) -> None:
    """Cover the band centre with the root disc and report LCA depth inside it.

    The disc is sized to the text, not the other way round. Its type is already at the
    artwork floor, so a block that does not fit cannot shrink. The header is the widest
    line and sits where the circle has the least room; the nominal root radius alone can
    let it cross the disc outline.

    A larger disc covers only the innermost part of the phylum band. The assert keeps it
    inside the phylum radius so every phylum sector remains visible.
    """
    text = f"{_fmt(n_microbial)} microbial rows\n" + "\n".join(
        f"{resolution[rank]:.0f}% → {rank}" for rank in TREE_RANKS
    )
    width_mm, height_mm = _text_extent_mm(text, label_pt, TREE_HUB_LINESPACING)
    box = ax.get_window_extent()
    mm_per_unit = 0.5 * min(box.width, box.height) * 25.4 / ax.get_figure().dpi / ax.get_ylim()[1]
    corner_mm = 0.5 * math.hypot(width_mm, height_mm) + TREE_HUB_PAD_MM
    radius = max(geometry.rings["root"], corner_mm / mm_per_unit)
    assert radius < geometry.rings["phylum"], (
        f"the hub text needs a {radius * mm_per_unit:.1f} mm disc, which reaches the phylum ring at "
        f"{geometry.rings['phylum'] * mm_per_unit:.1f} mm; shorten the header or give the tree more room"
    )
    circle = np.linspace(0, 2 * np.pi, 361)
    ax.fill(circle, np.full_like(circle, radius), color="white", edgecolor="none", zorder=5)
    ax.plot(circle, np.full_like(circle, radius), color=TREE_POOLED_FILL, linewidth=0.4, zorder=5)
    ax.text(
        0,
        0,
        text,
        ha="center",
        va="center",
        fontsize=label_pt,
        color=TREE_INK,
        linespacing=TREE_HUB_LINESPACING,
        zorder=6,
    )


def _draw_taxonomy_tree(
    ax: mpl.axes.Axes,
    root: TaxonNode,
    resolution: dict[str, float],
    n_microbial: int,
    label_pt: float | None = None,
) -> int:
    """Draw radial taxonomic containment bands in a polar axes, sized to fill it.

    `_tree_label_scale` gives a scale that is guaranteed to fit but not guaranteed to be tight:
    it constrains the binding label to `TREE_LABEL_LIMIT` of the radius, and a disc only touches
    its square box at four points, so unless a long label happens to point due north or east the
    drawn ink can stop short of the box on every side and leave unused page in the largest
    panel.

    So the scale is FITTED: draw, measure the ink against the box, grow, redraw. Growing the
    rings by f grows the ink by less than f, because a label's length is type and does not
    scale, so the loop approaches the box from below and can never step over it into a
    neighbour. It stops when the remaining headroom is under `TREE_FIT_TOLERANCE`.

    Returns
    -------
    int
        The longest leaf's prediction-row count, which sets the bar-length key.
    """
    label_pt = plot_settings.font_sizes["small"] if label_pt is None else label_pt
    leaves = _tree_leaves(root)
    colors = _tree_node_colors(root)
    max_rows = max(leaf.n_rows for leaf in leaves)

    def color_of(node: TaxonNode) -> str:
        return TREE_POOLED_FILL if node.pooled else colors[node.key]

    ax.set_rlim(0, 1.0)
    ax.set_axis_off()
    scale = _tree_label_scale(ax, leaves, label_pt)
    for _ in range(TREE_FIT_PASSES):
        ax.clear()
        ax.set_rlim(0, 1.0)
        ax.set_axis_off()
        geometry = _tree_geometry(scale)
        slot = _place_tree(root, geometry)
        _draw_taxonomy_sectors(ax, root, geometry, color_of)
        _draw_tree_bars(ax, leaves, geometry, slot, color_of, max_rows)
        _label_tree_leaves(ax, leaves, geometry, label_pt)
        _annotate_tree_ranks(ax, geometry, label_pt)
        _annotate_tree_hub(ax, geometry, resolution, n_microbial, label_pt)
        headroom = _tree_ink_headroom(ax)
        if headroom <= 1.0 + TREE_FIT_TOLERANCE:
            break
        scale *= headroom
    return max_rows


def _tree_ink_headroom(ax: mpl.axes.Axes) -> float:
    """How much the drawn tree could grow before its ink reaches its own axes box.

    Measured from the axes centre, not from the bounding box corners: the drawing is radial and
    grows about its centre, so an off-centre bbox would report headroom on the near side that
    the far side cannot spend.
    """
    figure = ax.get_figure()
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    box, ink = ax.get_window_extent(renderer), ax.get_tightbbox(renderer)
    centre_x, centre_y = 0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)
    half_x = max(abs(ink.x0 - centre_x), abs(ink.x1 - centre_x))
    half_y = max(abs(ink.y0 - centre_y), abs(ink.y1 - centre_y))
    usable_x, usable_y = 0.5 * TREE_FIT_FILL * box.width, 0.5 * TREE_FIT_FILL * box.height
    return min(usable_x / half_x, usable_y / half_y)


def _tree_phylum_handles(root: TaxonNode) -> list[Patch]:
    """Legend entries for the phylum colours shared by the Figure 5 family."""
    colors = _tree_phylum_colors(root)
    handles = [
        Patch(facecolor=colors[node.name], edgecolor="none", label=f"{_display_taxon(node.name)}  {_fmt(node.n_rows)}")
        for node in root.children
        if not node.pooled
    ]
    handles.append(Patch(facecolor=TREE_POOLED_FILL, edgecolor="none", label="pooled remainder"))
    return handles


def _source_funnel(pm: pd.DataFrame) -> dict[str, int]:
    """Count identified rows per slice; ``tree`` is the rows the producer matched to UHGP-90, panel f's population."""
    group = pm["tier"].map(TIER_GROUP)
    assert group.notna().all(), "every identified row must carry an attribution tier"
    counts = {key: int(group.eq(key).sum()) for key, _ in SOURCE_BREAKDOWN}
    return {"rows": len(pm), "tree": int(pm["microbial"].sum()), **counts}


def _share(count: int, total: int) -> str:
    """Format a share so a slice under 1% still reports a number rather than "0%".

    A tiny cRAP slice needs fractional-percent precision; rounding it to 0% would imply no
    supported rows. Below a hundredth of a percent the exact value stops being readable as a
    share, so it prints as a bound rather than in scientific notation.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figures import _share
    >>> _share(2699353, 4255981), _share(716, 4255981), _share(1, 4255981)
    ('63%', '0.017%', '<0.01%')
    """
    percent = 100.0 * count / total
    if percent >= 1.0:
        return f"{percent:.0f}%"
    return f"{percent:.2g}%" if percent >= 0.01 else "<0.01%"


def _tree_source_funnel_text(
    fig: mpl.figure.Figure, funnel: dict[str, int], anchor: tuple[float, float], label_pt: float
) -> None:
    """State the identified rows the tree's population is drawn from, hanging from ``anchor`` under the tree's title.

    The band above the tree box is the one place near the disc a rim label can never reach.
    """
    tree_share = 100.0 * funnel["tree"] / funnel["rows"]
    fig.text(
        anchor[0],
        anchor[1],
        f"{_fmt(funnel['rows'])} identified rows · {_fmt(funnel['tree'])} microbial ({tree_share:.0f}%)",
        ha="left",
        va="top",
        fontsize=label_pt,
        color=TREE_POOLED_TEXT,
        linespacing=TREE_FUNNEL_LINESPACING,
    )


def _resolution_shares(micro: pd.DataFrame) -> dict[str, float]:
    """Percent of microbial prediction rows whose LCA reaches each drawn rank."""
    return {rank: 100.0 * float(micro[rank].notna().mean()) for rank in TREE_RANKS}


def _microbial_lineages(pm: pd.DataFrame, lca: pd.DataFrame) -> pd.DataFrame:
    """Join the LCA lineage onto every microbial prediction row."""
    return pm.loc[pm["microbial"], ["norm"]].merge(lca, on="norm", how="left", validate="m:1")


EXPERIMENT_GROUPS = [
    ("TechnicalReplicates", "Technical replicates"),
    ("WorkflowReplicates", "Workflow replicates"),
    ("Intra", "Intra-individual"),
    ("Interindividual", "Inter-individual"),
    ("OnePiece", "One-piece dilution"),
    ("_DC_", "DC series"),
]
# The differential-centrifugation series is a fractionation experiment, not a stool sample.
# The one-piece series subsamples one stool specimen and uses a different instrument and
# batch, so neither belongs in the four-arm replicate layout.
EXCLUDED_ARMS = {"DC series", "One-piece dilution"}
SIMILARITY_GROUPS = [group for group in EXPERIMENT_GROUPS if group[1] not in EXCLUDED_ARMS]


def _group_of(sample: str) -> str:
    for key, label in EXPERIMENT_GROUPS:
        if key in sample:
            return label
    return "Other"


def _drop_excluded_arms(pm: pd.DataFrame) -> pd.DataFrame:
    """Restrict the prediction table to the runs the analysis covers."""
    keep = ~pm["sample"].map(_group_of).isin(EXCLUDED_ARMS)
    logger.info(
        f"excluded {int(pm.loc[~keep, 'sample'].nunique())} runs in {sorted(EXCLUDED_ARMS)} "
        f"({int((~keep).sum()):,} prediction rows); {int(pm.loc[keep, 'sample'].nunique())} runs analysed"
    )
    return pm.loc[keep].copy()


def _pooled_prediction_search_paths(output_root: Path, analysed: set[str]) -> dict[str, Path]:
    """Validate the single-FASTA search and its complete pooled mzML cohort."""
    search_root = output_root / POOLED_SUPPORT_SEARCH_RELATIVE
    paths = {
        "target_fasta": output_root / "verification" / "fasta" / f"{POOLED_SUPPORT_SPACE}.faa",
        "manifest": search_root / f"{POOLED_SUPPORT_SPACE}.fp-manifest",
        "workflow": search_root / f"{POOLED_SUPPORT_SPACE}.workflow",
        "psm": search_root / EXPERIMENT_NAME / "psm.tsv",
        "filter_log": search_root / EXPERIMENT_NAME / "filter.log",
    }
    missing = [path for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"pooled prediction search artifact missing: {missing[0]}")

    records = [line.split("\t") for line in paths["manifest"].read_text(encoding="utf-8").splitlines() if line]
    if any(len(record) != 4 or record[1] != EXPERIMENT_NAME or record[3] != "DDA" for record in records):
        raise ValueError(f"{paths['manifest']}: expected one {EXPERIMENT_NAME!r} DDA experiment")
    searched = [Path(record[0]).stem for record in records]
    if len(searched) != len(set(searched)):
        raise ValueError(f"{paths['manifest']}: duplicate mzML inputs")
    if set(searched) != analysed:
        raise ValueError(
            f"pooled prediction search cohort differs from analysed runs: "
            f"missing={sorted(analysed - set(searched))}, extra={sorted(set(searched) - analysed)}"
        )

    database_values = [
        line.split("=", 1)[1]
        for line in paths["workflow"].read_text(encoding="utf-8").splitlines()
        if line.startswith("database.db-path=")
    ]
    if len(database_values) != 1:
        raise ValueError(f"{paths['workflow']}: expected one database.db-path")
    database = Path(database_values[0])
    if not database.is_absolute():
        database = search_root / database
    if not database.is_file():
        raise FileNotFoundError(f"pooled prediction search database missing: {database}")
    paths["search_database"] = database
    return paths


def _restrict_to_pooled_search_supported(
    pm: pd.DataFrame,
    output_root: Path,
) -> pd.DataFrame:
    """Retain rows whose normalized peptide the pooled search accepted.

    Acceptance counts whichever entry FragPipe credited: a predicted sequence that the catalogue
    also carries is credited to the catalogue entry, yet the prediction was confirmed all the same.
    """
    analysed = set(pm["sample"].astype(str))
    psm_path = _pooled_prediction_search_paths(output_root, analysed)["psm"]
    supported: set[str] = set()
    for chunk in pd.read_csv(
        psm_path,
        sep="\t",
        usecols=["Peptide", "Protein"],
        chunksize=500_000,
        dtype=str,
    ):
        accepted = chunk.loc[~chunk["Protein"].fillna("").str.startswith(DECOY_PREFIX), "Peptide"]
        if accepted.isna().any():
            raise ValueError(f"{psm_path}: accepted assignment has no peptide sequence")
        supported.update(accepted.map(normalize_peptide_sequence))
    if not supported:
        raise ValueError("pooled search contains no accepted peptide")

    kept = pm.loc[pm["norm"].isin(supported)]
    if kept.empty:
        raise ValueError("no prediction row has pooled-search peptide support")
    logger.info(
        f"pooled-search peptide support retained {len(kept):,} of {len(pm):,} prediction rows "
        f"({len(kept) / len(pm):.1%}); every row carrying a supported normalized peptide is retained"
    )
    return kept.copy()


def _set_jaccard(left: set[str], right: set[str]) -> float:
    """Return Jaccard similarity between two peptide sets."""
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def _source_similarity_rows(pm: pd.DataFrame) -> pd.DataFrame:
    """Calculate descriptive within-arm Jaccards of pooled-search-supported peptide sets."""
    all_peptides = pm.groupby("sample")["norm"].agg(set)

    rows: list[dict[str, object]] = []
    for _, group in SIMILARITY_GROUPS:
        samples = sorted(sample for sample in all_peptides.index if _group_of(sample) == group)
        for sample_a, sample_b in combinations(samples, 2):
            rows.append(
                {
                    "group": group,
                    "sample_a": sample_a,
                    "sample_b": sample_b,
                    "metric": "Pooled-search-supported peptides",
                    "jaccard": _set_jaccard(all_peptides[sample_a], all_peptides[sample_b]),
                }
            )
    return pd.DataFrame(rows)


# One short tick per arm because the violin shares its row with the assignment panel and
# full wrapped names collide at this width.
SIMILARITY_TICK_LABELS = {
    "Technical replicates": "Tech.",
    "Workflow replicates": "Wflow.",
    "Intra-individual": "Intra",
    "Inter-individual": "Inter",
}
# Sized to the tallest arm with one tick step of headroom, and re-checked whenever the
# prediction set changes: a ceiling under the technical arm's spread silently clips its dots,
# which is worse than a blank band. The floor stays at zero -- a similarity read against a
# cropped baseline overstates the gap between the arms, which is the one comparison this
# panel exists for.
SIMILARITY_Y_MAX = 0.55


def _arm_tick_label(group: str) -> str:
    """Short tick for an arm, failing loudly on one the map does not know."""
    assert group in SIMILARITY_TICK_LABELS, f"no tick label for arm {group!r}"
    return SIMILARITY_TICK_LABELS[group]


# Wrap width for the FULL arm names the schematic rows and the supplement columns still carry;
# the violin's ticks use SIMILARITY_TICK_LABELS instead, because its half-row has no room.
SIMILARITY_LABEL_WRAP = 11


def _wrap_group_label(group: str) -> str:
    """Stack an arm label over two lines so it fits its vertical tick slot.

    Parameters
    ----------
    group : str
        Experimental arm label.

    Returns
    -------
    str
        The wrapped label.
    """
    return "\n".join(textwrap.wrap(group, width=SIMILARITY_LABEL_WRAP))


def _draw_source_similarity(ax: mpl.axes.Axes, similarity: pd.DataFrame) -> None:
    """Draw the descriptive within-arm Jaccard distributions into ``ax``."""
    group_order = [label for _, label in SIMILARITY_GROUPS]
    data = similarity.loc[similarity["metric"] == "Pooled-search-supported peptides"]
    sns.violinplot(
        data=data,
        x="group",
        y="jaccard",
        order=group_order,
        orient="v",
        ax=ax,
        color=SOURCE_COLORS["microbial"],
        saturation=1,
        alpha=0.18,
        inner=None,
        cut=0,
        density_norm="width",
        bw_adjust=0.7,
        linewidth=plot_settings.linewidths["small"],
        zorder=1,
    )
    sns.swarmplot(
        data=data,
        x="group",
        y="jaccard",
        order=group_order,
        orient="v",
        ax=ax,
        color=SOURCE_COLORS["microbial"],
        size=1.5,
        alpha=0.55,
        linewidth=0,
        warn_thresh=1.0,
        zorder=2,
    )
    line_color = BaseColors.get("black")
    line_width = plot_settings.linewidths["large"]
    box_data = [data.loc[data["group"].eq(group), "jaccard"].dropna().to_numpy() for group in group_order]
    ax.boxplot(
        box_data,
        positions=np.arange(len(group_order)),
        widths=0.42,
        orientation="vertical",
        manage_ticks=False,
        patch_artist=False,
        showfliers=False,
        boxprops={"color": line_color, "linewidth": line_width, "zorder": 3},
        whiskerprops={"color": line_color, "linewidth": line_width, "zorder": 3},
        capprops={"color": line_color, "linewidth": line_width, "zorder": 3},
        medianprops={"color": line_color, "linewidth": line_width, "zorder": 4},
    )
    ax.set_ylim(0, SIMILARITY_Y_MAX)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.1f}"))
    label_axes(ax, xlabel="", ylabel="Jaccard similarity")
    ax.set_xticks(ax.get_xticks(), [_arm_tick_label(group) for group in group_order])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, pad=2)
    ax.grid(axis="x", visible=False)
    ax.grid(
        axis="y",
        color=BaseColors.get("grey", lighten=0.2),
        linewidth=plot_settings.linewidths["small"],
        zorder=0,
    )
    ax.set_axisbelow(True)


# Descriptive AN- versus AN+ panel. Each accepted spectrum contributes once to its search
# arm, and each I/L-normalized peptide contributes once to that arm's sequence count.
ASSIGNMENT_ALPHANOVO_FILL = to_hex(BASELINE_COLORS["AlphaNovo"])
ASSIGNMENT_BASIS_FILL = to_hex(BaseColors.get("grey", lighten=-0.9))
ASSIGNMENT_BAR_WIDTH = 0.64
ASSIGNMENT_BAR_GAP = 0.26
# Fraction of the slot width left between the spectra and sequences axes; it holds the
# sequences axis' tick labels.
ASSIGNMENT_AXES_GAP = 0.2
ASSIGNMENT_HEADROOM = 0.6
GROUP_CAPTION_Y = 0.98
# Under each bar: whether the run's AlphaNovo sequences were appended; under each pair: the catalogue.
ASSIGNMENT_TICK_LABELS = ("\u2212", "+")
ASSIGNMENT_PAIR_LABEL = "UHGP-90"
ASSIGNMENT_PAIR_LABEL_PAD = 11.0


@dataclass(frozen=True)
class AssignmentPartition:
    """Counts from one search arm partitioned by assigned protein source."""

    basis: int
    appended: int

    @property
    def total(self) -> int:
        return self.basis + self.appended


@dataclass(frozen=True)
class SearchArmAssignments:
    """Accepted spectra and distinct normalized sequences from one search arm."""

    spectra: AssignmentPartition
    sequences: AssignmentPartition


@dataclass(frozen=True)
class SearchAssignments:
    """Provenance-bound descriptive counts for the AN- and AN+ searches."""

    an_minus: SearchArmAssignments
    an_plus: SearchArmAssignments


def _spectrum_identifier_column(psm_path: Path) -> str | None:
    """Choose the first stable spectrum identifier FragPipe published, if one exists."""
    columns = set(pd.read_csv(psm_path, sep="\t", nrows=0).columns)
    return next((column for column in SPECTRUM_IDENTIFIER_COLUMNS if column in columns), None)


def _record_spectrum_keys(
    accepted: pd.DataFrame,
    identifier: str | None,
    psm_path: Path,
    seen: set[tuple[str, str]],
) -> None:
    if identifier is None:
        return
    if accepted[identifier].isna().any() or accepted[identifier].eq("").any():
        raise ValueError(f"{psm_path}: stable spectrum identifier {identifier!r} is missing")
    keys = list(zip(accepted["Spectrum File"], accepted[identifier], strict=True))
    run_keys = {(str(spectrum_file), str(spectrum_id)) for spectrum_file, spectrum_id in keys}
    if len(run_keys) != len(keys) or seen.intersection(run_keys):
        raise ValueError(f"{psm_path}: duplicate accepted assignment for stable spectrum identifier {identifier!r}")
    seen.update(run_keys)


def _run_assignment_counts(
    run: str,
    arm: str,
    psm_path: Path,
    standard_arm: str = UHGP90_STANDARD_SEARCH_ARM,
) -> tuple[dict[str, str | int], dict[str, set[str]]]:
    """Count one run's accepted spectra and normalized sequences.

    ``standard_arm`` names the AN- search of the pair; it must hold no appended entry.
    """
    identifier = _spectrum_identifier_column(psm_path)
    if identifier is None:
        logger.warning(f"{psm_path}: no stable spectrum identifier column; counting accepted rows as spectra")
    usecols = [*PSM_COLUMNS, *([identifier] if identifier is not None else [])]
    spectra = {"basis": 0, "appended": 0}
    sequences: dict[str, set[str]] = {"basis": set(), "appended": set()}
    decoy = 0
    seen: set[tuple[str, str]] = set()
    for chunk in pd.read_csv(psm_path, sep="\t", usecols=usecols, chunksize=500_000, dtype=str):
        if chunk["Protein"].isna().any():
            raise ValueError(f"{psm_path}: accepted assignment has no assigned protein")
        is_decoy = chunk["Protein"].str.startswith(DECOY_PREFIX)
        accepted = chunk.loc[~is_decoy]
        if accepted["Peptide"].isna().any() or accepted["Peptide"].eq("").any():
            raise ValueError(f"{psm_path}: accepted assignment has no peptide sequence")
        is_appended = accepted["Protein"].str.startswith(PREDICTION_TAG)
        if arm == standard_arm and bool(is_appended.any()):
            raise ValueError(f"{psm_path}: AN- contains an appended AlphaNovo assignment")
        decoy += int(is_decoy.sum())
        for appended, source in ((False, "basis"), (True, "appended")):
            rows = accepted.loc[is_appended.eq(appended)]
            spectra[source] += len(rows)
            sequences[source].update(rows["Peptide"].map(normalize_peptide_sequence))
        _record_spectrum_keys(accepted, identifier, psm_path, seen)
    accepted_spectra = len(seen) if identifier is not None else sum(spectra.values())
    assert accepted_spectra == sum(spectra.values())
    row = {
        "sample": run,
        "search_arm": arm,
        "arm": "AN-" if arm == standard_arm else "AN+",
        "basis_spectra": spectra["basis"],
        "appended_spectra": spectra["appended"],
        "accepted_spectra": accepted_spectra,
        "basis_sequences": len(sequences["basis"]),
        "appended_sequences": len(sequences["appended"]),
        "distinct_normalized_sequences": len(sequences["basis"] | sequences["appended"]),
        "decoy_rows_excluded": decoy,
        "spectrum_identifier": identifier or "unavailable",
        "spectrum_counting_unit": f"stable {identifier}" if identifier is not None else "accepted rows",
    }
    return row, sequences


def _arm_assignment_counts(
    per_run: pd.DataFrame,
    arm: str,
    sequences: dict[str, set[str]],
) -> SearchArmAssignments:
    """Pool accepted spectra and cohort-distinct normalized sequences for one arm."""
    rows = per_run.loc[per_run["search_arm"].eq(arm)]
    return SearchArmAssignments(
        spectra=AssignmentPartition(
            basis=int(rows["basis_spectra"].sum()),
            appended=int(rows["appended_spectra"].sum()),
        ),
        sequences=AssignmentPartition(
            basis=len(sequences["basis"] - sequences["appended"]),
            appended=len(sequences["appended"]),
        ),
    )


def _search_assignment_comparison(
    output_root: Path,
    analysed: set[str],
    analysis_identity: dict,
    standard_arm: str = UHGP90_STANDARD_SEARCH_ARM,
    augmented_arm: str = UHGP90_SEARCH_ARM,
) -> tuple[SearchAssignments, pd.DataFrame]:
    """Load the complete provenance-bound AN- and AN+ cohorts of one basis and count both."""
    rows: list[dict[str, object]] = []
    cohort_sequences: dict[str, dict[str, set[str]]] = {
        arm: {"basis": set(), "appended": set()} for arm in (standard_arm, augmented_arm)
    }
    for arm in (standard_arm, augmented_arm):
        searches = validated_run_searches(
            output_root,
            arm,
            require_current_producer=False,
            analysis_identity=analysis_identity,
        )
        searched = set(searches)
        if searched != analysed:
            raise ValueError(
                f"{arm} search cohort differs from analysed runs: "
                f"missing={sorted(analysed - searched)}, extra={sorted(searched - analysed)}"
            )
        for run, search in searches.items():
            row, sequences = _run_assignment_counts(run, arm, search.psm_path, standard_arm)
            rows.append(row)
            for source in ("basis", "appended"):
                cohort_sequences[arm][source].update(sequences[source])
    per_run = pd.DataFrame(rows).sort_values(["search_arm", "sample"]).reset_index(drop=True)
    comparison = SearchAssignments(
        an_minus=_arm_assignment_counts(per_run, standard_arm, cohort_sequences[standard_arm]),
        an_plus=_arm_assignment_counts(per_run, augmented_arm, cohort_sequences[augmented_arm]),
    )
    if comparison.an_minus.spectra.appended or comparison.an_minus.sequences.appended:
        raise ValueError("AN- must contain zero appended AlphaNovo assignments")
    if comparison.an_plus.spectra.total == 0:
        raise ValueError("AN+ search contains no accepted spectra")
    logger.info(
        f"accepted descriptive search counts over {len(analysed)} runs: "
        f"AN- spectra={comparison.an_minus.spectra.total:,}, sequences={comparison.an_minus.sequences.total:,}; "
        f"AN+ spectra={comparison.an_plus.spectra.total:,}, sequences={comparison.an_plus.sequences.total:,}"
    )
    return comparison, per_run


def _compact_count(value: float, _position: float | None = None) -> str:
    """Format a count for compact axes and labels."""
    if value >= 1e6:
        return f"{value / 1e6:.3g}M"
    if value >= 1e3:
        return f"{value / 1e3:.3g}k"
    return f"{value:g}"


def _assignment_key(fig: mpl.figure.Figure, left: float, top: float, label_pt: float) -> None:
    """Draw panel b's fill key under its title, one swatch and label per row.

    Drawn from figure text and patches rather than a ``Legend`` so its height is the measured
    label stack that ``OVERVIEW_LABEL_BAND_MM`` reserves for it, not a legend's padding.
    """
    swatch_w, swatch_h = ASSIGNMENT_KEY_SWATCH_MM
    _, stack_mm = _text_extent_mm("\n".join(ASSIGNMENT_KEY_LABELS), label_pt, ASSIGNMENT_KEY_LINESPACING)
    pitch = stack_mm / len(ASSIGNMENT_KEY_LABELS) / OVERVIEW_HEIGHT_MM
    fills = (ASSIGNMENT_BASIS_FILL, ASSIGNMENT_ALPHANOVO_FILL)
    for row, (label, fill) in enumerate(zip(ASSIGNMENT_KEY_LABELS, fills, strict=True)):
        centre = top - (row + 0.5) * pitch
        fig.patches.append(
            mpl.patches.Rectangle(
                (left, centre - 0.5 * swatch_h / OVERVIEW_HEIGHT_MM),
                swatch_w / DOUBLE_COLUMN_MM,
                swatch_h / OVERVIEW_HEIGHT_MM,
                transform=fig.transFigure,
                facecolor=fill,
                edgecolor="none",
                gid=f"assignment-key-swatch:{row}",
            )
        )
        fig.text(
            left + (swatch_w + ASSIGNMENT_KEY_TEXT_GAP_MM) / DOUBLE_COLUMN_MM,
            centre,
            label,
            ha="left",
            va="center",
            fontsize=label_pt,
            color=TREE_INK,
            gid=f"assignment-key-label:{row}",
        )


def _draw_search_assignments(ax: mpl.axes.Axes, assignments: SearchAssignments) -> None:
    """Draw accepted spectra and normalized sequences for the UHGP-90 catalogue searched alone and
    with the run's AlphaNovo sequences appended; the appended share is the blue segment.

    Spectra outnumber sequences several-fold, so each measure gets its own y axis: on one shared
    axis the near-doubling of sequences would be a sliver beside the spectrum bars. ``ax`` is the
    slot the caller placed; it becomes the spectra axis and the sequences axis is set beside it.
    """
    step = ASSIGNMENT_BAR_WIDTH + ASSIGNMENT_BAR_GAP
    width = (1.0 - ASSIGNMENT_AXES_GAP) / 2
    box = ax.get_position()
    ax.set_position((box.x0, box.y0, box.width * width, box.height))
    sequences_ax = ax.inset_axes((1.0 + ASSIGNMENT_AXES_GAP / width, 0.0, 1.0, 1.0))
    positions = (0.0, step)
    for axis, caption, field_name in ((ax, "Spectra", "spectra"), (sequences_ax, "Sequences", "sequences")):
        totals: list[int] = []
        for position, arm in zip(positions, (assignments.an_minus, assignments.an_plus), strict=True):
            partition = getattr(arm, field_name)
            axis.bar(position, partition.basis, width=ASSIGNMENT_BAR_WIDTH, color=ASSIGNMENT_BASIS_FILL, zorder=2)
            axis.bar(
                position,
                partition.appended,
                bottom=partition.basis,
                width=ASSIGNMENT_BAR_WIDTH,
                color=ASSIGNMENT_ALPHANOVO_FILL,
                zorder=2,
            )
            axis.text(
                position,
                partition.total,
                _compact_count(partition.total),
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=plot_settings.font_sizes["small"],
            )
            totals.append(partition.total)
        axis.text(
            step / 2,
            GROUP_CAPTION_Y,
            caption,
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            clip_on=False,
        )
        axis.set_xlim(-ASSIGNMENT_BAR_WIDTH, step + ASSIGNMENT_BAR_WIDTH)
        axis.set_ylim(0, max(totals) / ASSIGNMENT_HEADROOM)
        axis.set_xticks(list(positions), list(ASSIGNMENT_TICK_LABELS), minor=True)
        axis.set_xticks([step / 2], [ASSIGNMENT_PAIR_LABEL])
        axis.yaxis.set_major_locator(mticker.MaxNLocator(nbins=3, integer=True))
        axis.yaxis.set_major_formatter(mticker.FuncFormatter(_compact_count))
        label_axes(axis, xlabel="", ylabel="Accepted count" if axis is ax else "")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(length=2.5, pad=2)
        axis.tick_params(axis="x", which="minor", length=2.5, pad=2)
        axis.tick_params(axis="x", which="major", length=0, pad=ASSIGNMENT_PAIR_LABEL_PAD)
        axis.grid(
            axis="y",
            color=BaseColors.get("grey", lighten=0.2),
            linewidth=plot_settings.linewidths["small"],
            zorder=0,
        )
        axis.set_axisbelow(True)


def _taxonomy_specificity_summary(lca: pd.DataFrame) -> pd.DataFrame:
    """Count distinct microbial peptides by their deepest resolved LCA rank."""
    unique_lca = lca.drop_duplicates("norm")
    deepest_rank = pd.Series("unresolved", index=unique_lca.index, dtype="object")
    for rank in reversed(TAXONOMY_SPECIFICITY_RANKS):
        deepest_rank.loc[unique_lca[rank].notna()] = rank

    category_order = [*TAXONOMY_SPECIFICITY_RANKS, "unresolved"]
    counts = deepest_rank.value_counts().reindex(category_order, fill_value=0)
    summary = counts.rename_axis("deepest_lca_rank").rename("n_peptides").reset_index()
    summary["label"] = summary["deepest_lca_rank"].map(TAXONOMY_SPECIFICITY_LABELS)
    summary["percent"] = 100 * summary["n_peptides"] / summary["n_peptides"].sum()
    # The wedge machinery draws whatever strings the frame carries, so both donuts hand it
    # display text rather than a rank it has to format. The provenance ring needs that: capitalising its
    # categories would print "cRAP" as "Crap".
    summary["display"] = summary["deepest_lca_rank"].str.capitalize()
    summary["count_text"] = summary["n_peptides"].map(lambda count: f"{count:,}")
    summary["percent_text"] = summary["percent"].map(lambda percent: f"{percent:.1f}%")
    return summary[["deepest_lca_rank", "label", "n_peptides", "percent", "display", "count_text", "percent_text"]]


def _provenance_summary(funnel: dict[str, int]) -> pd.DataFrame:
    """Panel d's wedges in the depth donut's frame shape, so both use one label machinery.

    The major slice comes first; the minor slices follow smallest first, so drawn clockwise up
    the left side their label stack reads largest at the top.
    """
    present = sorted(
        ((key, label) for key, label in SOURCE_BREAKDOWN if funnel[key] > 0), key=lambda item: funnel[item[0]]
    )
    drawn = [present[-1], *present[:-1]]
    counts = [funnel[key] for key, _ in drawn]
    total = sum(counts)
    return pd.DataFrame(
        {
            "deepest_lca_rank": [key for key, _ in drawn],
            "n_peptides": counts,
            "percent": [100.0 * count / total for count in counts],
            "display": [label for _, label in drawn],
            "count_text": [_fmt(count) for count in counts],
            "percent_text": [_share(count, total) for count in counts],
        }
    )


def _resolution_funnel(summary: pd.DataFrame) -> pd.DataFrame:
    """Turn deepest-rank counts into cumulative tiers for the nested funnel.

    ``_taxonomy_specificity_summary`` counts each peptide once, at the deepest rank its
    matched genomes agree on. A peptide resolved to species is also resolved to every rank
    above it, so each funnel tier is cumulative: the peptides resolved at least that deep.
    The tiers are monotone by construction, and the change between adjacent tiers is exactly
    the count that stops at the shallower rank.

    Returns
    -------
    pd.DataFrame
        One row per rank, shallowest first, with ``resolved``, ``share`` and ``stops``.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.figures import _resolution_funnel
    >>> summary = pd.DataFrame(
    ...     {"deepest_lca_rank": ["species", "genus", "domain", "unresolved"], "n_peptides": [5, 3, 1, 1]}
    ... )
    >>> funnel = _resolution_funnel(summary)
    >>> list(zip(funnel["deepest_lca_rank"], funnel["resolved"], funnel["stops"], strict=True))
    [('domain', 9, 1), ('genus', 8, 3), ('species', 5, 5)]
    """
    counts = summary.set_index("deepest_lca_rank")["n_peptides"]
    total = int(counts.sum())
    deepest_first = [rank for rank in TAXONOMY_SPECIFICITY_RANKS if rank in counts.index]
    resolved = counts.reindex(deepest_first).fillna(0).astype(int).cumsum()
    funnel = resolved.rename("resolved").reset_index().iloc[::-1].reset_index(drop=True)
    funnel["stops"] = counts.reindex(funnel["deepest_lca_rank"]).to_numpy()
    funnel["share"] = 100.0 * funnel["resolved"] / total
    funnel["display"] = funnel["deepest_lca_rank"].str.capitalize()
    return funnel


# The specificity funnel. Each tier is one rank and narrows to the next rank's cumulative
# share. The note beneath states the denominator. The rank column, the bars and the value
# column are solved from the measured text so the widest bar never runs under a value.
FUNNEL_ROW_MM = 3.1
FUNNEL_NOTE_MM = 3.4
FUNNEL_INSET_MM = 0.5
FUNNEL_COLUMN_GAP_MM = 1.2
FUNNEL_BAR_H = 0.58


def _specificity_colors(summary: pd.DataFrame) -> list[str]:
    """Fill funnel tiers from the ordered cool depth ramp, grey for unresolved.

    ``unresolved`` is absence rather than a shallower rank and therefore takes the neutral
    instead of the ramp.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.figures import _specificity_colors
    >>> summary = pd.DataFrame({"deepest_lca_rank": ["species", "domain", "unresolved"]})
    >>> _specificity_colors(summary)
    ['#015443', '#e0daec', '#d3d3d3']
    """
    ramp = BaseColormaps.get(TAXONOMY_SPECIFICITY_CMAP)
    ranked = np.linspace(*TAXONOMY_SPECIFICITY_CLIP, len(summary) - 1)
    return [to_hex(ramp(value)) for value in ranked] + [to_hex(plot_settings.na_color)]


def _funnel_mm(summary: pd.DataFrame) -> float:
    """Height the resolution funnel needs: one tier per rank plus its denominator note."""
    return len(_resolution_funnel(summary)) * FUNNEL_ROW_MM + FUNNEL_NOTE_MM


def _funnel_value_text(entry) -> str:  # noqa: ANN001
    return f"{entry.share:.0f}% ({entry.resolved:,})"


def _funnel_note(summary: pd.DataFrame) -> str:
    return f"n = {int(summary['n_peptides'].sum()):,} distinct peptides"


def _funnel_columns(funnel: pd.DataFrame, label_pt: float) -> tuple[float, float, float, float]:
    """``(label_x, centre_x, max_width, value_x)`` as fractions of the ladder's axes width.

    The rank column is as wide as its widest rank name and the value column as wide as its
    widest value, both measured; the bars take what is left between them.
    """
    entries = list(funnel.itertuples(index=False))
    label_mm = max(_text_extent_mm(entry.display, label_pt, 1.0)[0] for entry in entries)
    value_mm = max(_text_extent_mm(_funnel_value_text(entry), label_pt, 1.0)[0] for entry in entries)
    bar_left = FUNNEL_INSET_MM + label_mm + FUNNEL_COLUMN_GAP_MM
    bar_right = OVERVIEW_DEPTH_MM - FUNNEL_INSET_MM - value_mm - FUNNEL_COLUMN_GAP_MM
    assert bar_right > bar_left, "the ladder's text columns leave no width for its bars"
    return (
        FUNNEL_INSET_MM / OVERVIEW_DEPTH_MM,
        0.5 * (bar_left + bar_right) / OVERVIEW_DEPTH_MM,
        (bar_right - bar_left) / OVERVIEW_DEPTH_MM,
        1.0 - FUNNEL_INSET_MM / OVERVIEW_DEPTH_MM,
    )


def _draw_resolution_funnel(ax: mpl.axes.Axes, summary: pd.DataFrame, label_pt: float) -> None:
    """Draw nested taxonomic resolution as a funnel, shallowest rank at the top."""
    funnel = _resolution_funnel(summary)
    fills = dict(zip(summary["deepest_lca_rank"], _specificity_colors(summary), strict=True))
    note_rows = FUNNEL_NOTE_MM / FUNNEL_ROW_MM
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(len(funnel) - 0.5 + note_rows, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()
    entries = list(funnel.itertuples(index=False))
    label_x, centre_x, max_width, value_x = _funnel_columns(funnel, label_pt)
    widths = [max_width * entry.share / 100.0 for entry in entries]
    for row, (entry, width) in enumerate(zip(entries, widths, strict=True)):
        ax.add_patch(
            mpl.patches.Rectangle(
                (centre_x - 0.5 * width, row - 0.5 * FUNNEL_BAR_H),
                width,
                FUNNEL_BAR_H,
                facecolor=fills[entry.deepest_lca_rank],
                edgecolor=BaseColors.get("white"),
                linewidth=plot_settings.linewidths["small"],
            )
        )
        if row + 1 < len(entries):
            next_width = widths[row + 1]
            ax.add_patch(
                mpl.patches.Polygon(
                    [
                        (centre_x - 0.5 * width, row + 0.5 * FUNNEL_BAR_H),
                        (centre_x + 0.5 * width, row + 0.5 * FUNNEL_BAR_H),
                        (centre_x + 0.5 * next_width, row + 1 - 0.5 * FUNNEL_BAR_H),
                        (centre_x - 0.5 * next_width, row + 1 - 0.5 * FUNNEL_BAR_H),
                    ],
                    closed=True,
                    facecolor=fills[entry.deepest_lca_rank],
                    edgecolor="none",
                )
            )
        ax.text(
            label_x,
            row,
            entry.display,
            ha="left",
            va="center",
            fontsize=label_pt,
            color=TREE_INK,
        )
        ax.text(
            value_x,
            row,
            _funnel_value_text(entry),
            ha="right",
            va="center",
            fontsize=label_pt,
            color=TREE_INK,
        )
    note = _funnel_note(summary)
    assert _text_extent_mm(note, label_pt, 1.0)[0] <= OVERVIEW_DEPTH_MM - 2 * FUNNEL_INSET_MM
    ax.text(
        label_x,
        len(funnel) - 0.5 + 0.5 * note_rows,
        note,
        ha="left",
        va="center",
        fontsize=label_pt,
        color=TREE_INK,
    )


def _spread_provenance_labels(values: list[float], min_gap: float, limit: float) -> list[float]:
    """Spread one side's label centres without changing their wedge order."""
    assert min_gap > 0.0
    assert limit > 0.0
    if not values:
        return []
    spread = list(values)
    for index in range(1, len(spread)):
        spread[index] = min(spread[index], spread[index - 1] - min_gap)
    span = spread[0] - spread[-1]
    if span > 2.0 * limit:
        assert (len(spread) - 1) * min_gap <= 2.0 * limit
        top = 0.5 * (len(spread) - 1) * min_gap
        return [top - index * min_gap for index in range(len(spread))]
    centre = 0.5 * (spread[0] + spread[-1])
    shift = min(max(centre, -limit + 0.5 * span), limit - 0.5 * span) - centre
    return [value + shift for value in spread]


def _provenance_start_angle(summary: pd.DataFrame) -> float:
    """Rotation that centres the minor slices on nine o'clock, the side their labels sit on.

    The first row is the major slice and is labelled beneath the donut; the others are drawn
    clockwise after it and take the left-side leaders, so they are centred on 180 degrees.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.figures import _provenance_start_angle
    >>> summary = pd.DataFrame({"n_peptides": [75, 10, 10, 5]})
    >>> _provenance_start_angle(summary)
    135.0
    """
    counts = summary["n_peptides"].to_numpy(dtype=float)
    assert counts.argmax() == 0, "panel d labels its first slice beneath the donut; it must be the largest"
    major_sweep = 360.0 * counts[0] / counts.sum()
    minor_sweep = 360.0 - major_sweep
    return (180.0 + 0.5 * minor_sweep + major_sweep) % 360.0


OVERVIEW_PROVENANCE_FOOT_LEADER_MM = 1.6
OVERVIEW_PROVENANCE_FOOT_GAP_MM = 0.3


def _provenance_labels(summary: pd.DataFrame) -> list[str]:
    """The major slice's label stacks its count under its name; the minor slices run on one line."""
    rows = list(summary.itertuples(index=False))
    major = f"{rows[0].display}\n{rows[0].count_text} ({rows[0].percent_text})"
    return [major, *(f"{row.display} · {row.count_text} ({row.percent_text})" for row in rows[1:])]


def _provenance_panel_mm(summary: pd.DataFrame, label_pt: float) -> float:
    """Height panel d needs: the donut plus the major slice's label hanging beneath it."""
    _, foot = _text_extent_mm(_provenance_labels(summary)[0], label_pt, OVERVIEW_PROVENANCE_LABEL_LINESPACING)
    return OVERVIEW_PROVENANCE_DONUT_MM + OVERVIEW_PROVENANCE_FOOT_LEADER_MM + foot + OVERVIEW_PROVENANCE_FOOT_GAP_MM


def _provenance_layout(summary: pd.DataFrame, label_pt: float) -> tuple[list[dict], dict, float]:
    """Place a leader and label for every slice; return the minor entries, the major entry and the donut centre.

    Minor slices are labelled to the left of the donut, stacked in wedge order with a leader
    from each wedge's midpoint. The major slice is labelled beneath the donut with a vertical
    leader from six o'clock, which its sweep always covers. Raises when a label would leave
    the panel, so no slice is ever left to a key.
    """
    radius = 0.5 * OVERVIEW_PROVENANCE_DONUT_MM
    rows = list(summary.itertuples(index=False))
    labels = _provenance_labels(summary)
    drawn = [_text_extent_mm(label, label_pt, OVERVIEW_PROVENANCE_LABEL_LINESPACING) for label in labels]
    block_height = max(height for _, height in drawn[1:])
    label_width = max(width for width, _ in drawn[1:])
    panel_half_width = 0.5 * OVERVIEW_PROVENANCE_MM
    label_x = -panel_half_width + label_width + 1.0
    centre_x = label_x + radius + 1.2
    if centre_x + radius >= panel_half_width:
        raise RuntimeError("panel d's donut does not fit beside its minor-slice labels")
    min_gap = block_height + OVERVIEW_PROVENANCE_LABEL_GAP_MM
    limit = radius - 0.5 * block_height - 0.25
    if (len(rows) - 2) * min_gap > 2.0 * limit:
        raise RuntimeError("panel d cannot stack a direct label on every minor slice")
    total = float(summary["n_peptides"].sum())
    angle = _provenance_start_angle(summary)
    minors: list[dict] = []
    for row, label in zip(rows, labels, strict=True):
        sweep = 360.0 * row.n_peptides / total
        mid = math.radians(angle - 0.5 * sweep)
        angle -= sweep
        if row is rows[0]:
            continue
        minors.append({"row": row, "label": label, "x": math.cos(mid), "y": math.sin(mid)})
    minors.reverse()
    assert all(upper["y"] > lower["y"] for upper, lower in pairwise(minors))
    natural = [radius * 0.85 * entry["y"] for entry in minors]
    clamped = [min(max(value, -limit), limit) for value in natural]
    for entry, label_y in zip(minors, _spread_provenance_labels(clamped, min_gap, limit), strict=True):
        entry["label_y"] = label_y
        entry["label_x"] = label_x
        entry["knee_x"] = centre_x - radius - 0.7
        entry["start"] = (centre_x + 1.02 * radius * entry["x"], 1.02 * radius * entry["y"])
    foot_width, _ = drawn[0]
    if centre_x + 0.5 * foot_width >= panel_half_width or centre_x - 0.5 * foot_width <= -panel_half_width:
        raise RuntimeError("panel d's major-slice label does not fit beneath the donut")
    major = {
        "row": rows[0],
        "label": labels[0],
        "start": (centre_x, -1.02 * radius),
        "end": (centre_x, -(radius + OVERVIEW_PROVENANCE_FOOT_LEADER_MM - 0.2)),
        "label_x": centre_x,
        "label_y": -(radius + OVERVIEW_PROVENANCE_FOOT_LEADER_MM),
    }
    return minors, major, centre_x


def _draw_annotated_provenance(ax: mpl.axes.Axes, summary: pd.DataFrame, label_pt: float) -> None:
    """Draw panel d: the donut, a left-side label per minor slice, the major slice labelled beneath."""
    keys = summary["deepest_lca_rank"].tolist()
    radius = 0.5 * OVERVIEW_PROVENANCE_DONUT_MM
    panel_half_width = 0.5 * OVERVIEW_PROVENANCE_MM
    minors, major, centre_x = _provenance_layout(summary, label_pt)
    ax.pie(
        summary["n_peptides"],
        colors=[SOURCE_RING_COLORS[key] for key in keys],
        startangle=_provenance_start_angle(summary),
        counterclock=False,
        radius=radius,
        center=(centre_x, 0.0),
        wedgeprops={"width": 0.42 * radius, "edgecolor": BaseColors.get("white"), "linewidth": 0.5},
    )
    leader_style = {
        "color": TREE_POOLED_TEXT,
        "linewidth": plot_settings.linewidths["small"],
        "solid_capstyle": "butt",
        "zorder": 1,
    }
    for entry in minors:
        end_x = entry["label_x"] + 0.2
        line = ax.plot(
            [entry["start"][0], entry["knee_x"], end_x],
            [entry["start"][1], entry["label_y"], entry["label_y"]],
            **leader_style,
        )[0]
        line.set_gid(f"provenance-leader:{entry['row'].deepest_lca_rank}")
        ax.text(
            entry["label_x"],
            entry["label_y"],
            entry["label"],
            ha="right",
            va="center",
            multialignment="right",
            linespacing=OVERVIEW_PROVENANCE_LABEL_LINESPACING,
            fontsize=label_pt,
            color=TREE_INK,
            gid=f"provenance-label:{entry['row'].deepest_lca_rank}",
            zorder=2,
        )
    line = ax.plot(
        [major["start"][0], major["end"][0]],
        [major["start"][1], major["end"][1]],
        **leader_style,
    )[0]
    line.set_gid(f"provenance-leader:{major['row'].deepest_lca_rank}")
    ax.text(
        major["label_x"],
        major["label_y"],
        major["label"],
        ha="center",
        va="top",
        multialignment="center",
        linespacing=OVERVIEW_PROVENANCE_LABEL_LINESPACING,
        fontsize=label_pt,
        color=TREE_INK,
        gid=f"provenance-label:{major['row'].deepest_lca_rank}",
        zorder=2,
    )
    ax.set_xlim(-panel_half_width, panel_half_width)
    ax.set_ylim(radius - _provenance_panel_mm(summary, label_pt), radius)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_gid("provenance-panel")


def _draw_tree_phylum_key(
    fig: mpl.figure.Figure,
    root: TaxonNode,
    label_pt: float,
) -> mpl.axes.Axes:
    """Draw the taxonomy disc's phylum colours in its reserved bottom strip."""
    handles = _tree_phylum_handles(root)
    assert len(handles) <= 2 * OVERVIEW_PHYLUM_KEY_COLUMNS
    assert len(handles) > 0
    rows = math.ceil(len(handles) / OVERVIEW_PHYLUM_KEY_COLUMNS)
    ax = fig.add_axes(OVERVIEW_PHYLUM_KEY_BOX)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, rows + 0.65)
    ax.set_axis_off()
    ax.text(
        0.0,
        rows + 0.42,
        "Phylum",
        ha="left",
        va="center",
        fontsize=label_pt,
        color=TREE_INK,
        gid="tree-phylum-key-title",
    )
    cell_width = 1.0 / OVERVIEW_PHYLUM_KEY_COLUMNS
    for index, handle in enumerate(handles):
        column = index % OVERVIEW_PHYLUM_KEY_COLUMNS
        display_row = index // OVERVIEW_PHYLUM_KEY_COLUMNS
        x = column * cell_width
        y = rows - display_row - 0.5
        ax.add_patch(
            mpl.patches.Rectangle(
                (x, y - 0.16),
                0.025,
                0.32,
                facecolor=handle.get_facecolor(),
                edgecolor="none",
            )
        )
        ax.text(
            x + 0.035,
            y,
            handle.get_label(),
            ha="left",
            va="center",
            fontsize=label_pt,
            color=TREE_INK,
            gid=f"tree-phylum-key-label:{index}",
        )
    ax.set_gid("tree-phylum-key")
    return ax


@functools.cache
def _row_c_limit() -> float:
    """Right edge row c may reach: the disc's rim-label circle at row c's own top edge.

    Row c is the one row that runs under the tree, and how far it may run is a property of
    the disc, not a number: the circle's left edge at that height, which moves whenever the
    canvas height or the tree's width does.

    Conservative by construction -- it uses ``TREE_LABEL_LIMIT``, the radius the WIDEST rim
    label reaches, at every angle. Most angles carry a shorter label and leave more room.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figures import _row_c_limit
    >>> round(_row_c_limit(), 3)
    0.459
    """
    above_mm = OVERVIEW_SCHEMATIC_MM + sum(OVERVIEW_LABEL_BAND_MM["schematic"])
    above_mm += OVERVIEW_SIMILARITY_MM + sum(OVERVIEW_LABEL_BAND_MM["similarity"])
    row_top_mm = OVERVIEW_HEIGHT_MM - above_mm
    box_height_mm = OVERVIEW_TREE_BOX[3] * OVERVIEW_HEIGHT_MM
    disc_mm = min(OVERVIEW_TREE_W * DOUBLE_COLUMN_MM, box_height_mm)
    centre_y_mm = OVERVIEW_STRIP_MM + 0.5 * box_height_mm
    centre_x_mm = (OVERVIEW_TREE_X + 0.5 * OVERVIEW_TREE_W) * DOUBLE_COLUMN_MM
    label_radius_mm = TREE_LABEL_LIMIT * 0.5 * disc_mm
    rise_mm = abs(centre_y_mm - row_top_mm)
    reach_mm = math.sqrt(max(0.0, label_radius_mm**2 - rise_mm**2))
    return (centre_x_mm - reach_mm) / DOUBLE_COLUMN_MM


def _row_c_boxes(specificity: pd.DataFrame, provenance: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """``(left, width)`` in figure fractions for row c's two panels, provenance first.

    Both widths are set now that the depth summary is a ladder rather than a second donut: a
    ladder's width is its own text and bars, so there is no ring left to match. The ladder is
    still placed after the donut rather than pinned, so the two cannot run into each other.
    """
    limit = _row_c_limit()
    available_mm = (limit - OVERVIEW_PROVENANCE_X) * DOUBLE_COLUMN_MM
    provenance_mm = min(OVERVIEW_PROVENANCE_MM, available_mm - OVERVIEW_ROW_C_GAP_MM - OVERVIEW_DEPTH_MM)
    assert provenance_mm > 0, "row c has no room for the provenance panel"
    left = OVERVIEW_PROVENANCE_X + (provenance_mm + OVERVIEW_ROW_C_GAP_MM) / DOUBLE_COLUMN_MM
    right = left + OVERVIEW_DEPTH_MM / DOUBLE_COLUMN_MM
    assert right <= limit, (
        f"row c solves to {right:.3f} of the page, past the {limit:.3f} where the disc's rim "
        f"labels reach at this row's top; narrow the provenance donut or the ladder"
    )
    return {
        "provenance": (OVERVIEW_PROVENANCE_X, provenance_mm / DOUBLE_COLUMN_MM),
        "specificity": (left, OVERVIEW_DEPTH_MM / DOUBLE_COLUMN_MM),
    }


def _overview_slots(specificity: pd.DataFrame, provenance: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Vertical partition of the canvas, one slot per left-column panel, top down.

    A slot is a panel's whole footprint -- axes plus the bands it draws outside them, title
    included. The three tile the WHOLE canvas height, because the tree column spends the key
    strip out of its own: the two columns still start and end on the same lines, and nothing
    is left dead under either.

    Row c is the free one. The violin and the schematic are both set, because a diagram's
    type does not grow with the space it is given: slack spent on them is spent on nothing,
    which is how the schematic came to be the tallest panel on the page at 53.7 mm. The
    ladder's rows spread to whatever height the row has, so the slack buys something there.

    Returns
    -------
    dict[str, tuple[float, float]]
        ``(bottom, height)`` in figure fractions, keyed as OVERVIEW_COLUMN_X, top row first.
    """
    heights_mm = {
        "schematic": OVERVIEW_SCHEMATIC_MM + sum(OVERVIEW_LABEL_BAND_MM["schematic"]),
        "similarity": OVERVIEW_SIMILARITY_MM + sum(OVERVIEW_LABEL_BAND_MM["similarity"]),
    }
    heights_mm["specificity"] = OVERVIEW_HEIGHT_MM - heights_mm["schematic"] - heights_mm["similarity"]
    axes_mm = heights_mm["specificity"] - sum(OVERVIEW_LABEL_BAND_MM["specificity"])
    content_mm = _ring_band_mm(specificity, provenance)
    assert axes_mm >= content_mm, (
        f"row c is left {axes_mm:.1f} mm of axes but its ladder and donut need {content_mm:.1f} mm; "
        f"lower OVERVIEW_SCHEMATIC_MM or narrow the provenance donut"
    )
    assert OVERVIEW_SCHEMATIC_MM >= OVERVIEW_SCHEMATIC_MIN_MM, (
        f"the schematic is set to {OVERVIEW_SCHEMATIC_MM} mm, under its {OVERVIEW_SCHEMATIC_MIN_MM} mm floor"
    )
    assert OVERVIEW_SIMILARITY_MM >= OVERVIEW_SIMILARITY_MIN_MM, (
        f"the violin is set to {OVERVIEW_SIMILARITY_MM} mm, under its {OVERVIEW_SIMILARITY_MIN_MM} mm floor"
    )
    top = 1.0
    slots = {}
    for name in OVERVIEW_ROW_ORDER:
        height = heights_mm[name] / OVERVIEW_HEIGHT_MM
        top -= height
        slots[name] = (top, height)
    return slots


def _ring_band_mm(specificity: pd.DataFrame, provenance: pd.DataFrame) -> float:
    """Height of row c: whichever of its two panels needs more."""
    assert len(provenance) == len(SOURCE_BREAKDOWN)
    return max(_funnel_mm(specificity), _provenance_panel_mm(provenance, plot_settings.font_sizes["small"]))


def _ring_centre(slots: dict[str, tuple[float, float]]) -> float:
    """Figure-fraction y that both of row c's rings are centred on.

    The row's content, title band excluded: both donuts hang their labels around this line,
    so it is what makes the pair read as one comparison instead of two adjacent drawings.
    """
    bottom, height = slots["specificity"]
    below, above = (band / OVERVIEW_HEIGHT_MM for band in OVERVIEW_LABEL_BAND_MM["specificity"])
    return bottom + below + 0.5 * (height - below - above)


def _overview_column_boxes(
    slots: dict[str, tuple[float, float]], specificity: pd.DataFrame, provenance: pd.DataFrame
) -> dict[str, tuple[float, float, float, float]]:
    """Left-column axes rectangles for ``slots``, one per panel.

    Row b holds the assignment and descriptive Jaccard panels side by side. Row c holds the
    source ring and resolution ladder.

    Returns
    -------
    dict[str, tuple[float, float, float, float]]
        ``(left, bottom, width, height)`` in figure fractions, keyed as OVERVIEW_COLUMN_X.
        A panel's slot is its whole footprint; the returned box is that slot minus whatever the
        panel draws outside its own axes, so the slots -- not these boxes -- are what sum to
        the canvas height.
    """
    row_c = _row_c_boxes(specificity, provenance)
    boxes = {}
    for name, (bottom, height) in slots.items():
        for panel in ("assignment", "similarity") if name == "similarity" else (name,):
            below, above = (band / OVERVIEW_HEIGHT_MM for band in OVERVIEW_LABEL_BAND_MM[panel])
            left, width = row_c[panel] if panel in row_c else OVERVIEW_COLUMN_X[panel]
            box_bottom, box_height = bottom + below, height - below - above
            if panel == "specificity":
                ladder = _funnel_mm(specificity) / OVERVIEW_HEIGHT_MM
                box_bottom, box_height = _ring_centre(slots) - 0.5 * ladder, ladder
            boxes[panel] = (left, box_bottom, width, box_height)
    return boxes


def _panel_titles(
    fig: mpl.figure.Figure,
    slots: dict[str, tuple[float, float]],
    row_c: dict[str, tuple[float, float]],
) -> None:
    """Stamp each composite panel letter and title in reading order."""
    similarity_top = sum(slots["similarity"])
    specificity_top = sum(slots["specificity"])
    anchors = [
        ("schematic", OVERVIEW_TITLE_X, sum(slots["schematic"])),
        ("assignment", OVERVIEW_TITLE_X, similarity_top),
        ("similarity", OVERVIEW_ROW_B_SPLIT, similarity_top),
        ("provenance", row_c["provenance"][0], specificity_top),
        ("specificity", row_c["specificity"][0], specificity_top),
        ("tree", OVERVIEW_TREE_TITLE_X, 1.0),
    ]
    drop = OVERVIEW_TITLE_DROP_MM / OVERVIEW_HEIGHT_MM
    letter_inset = OVERVIEW_PANEL_LETTER_INSET_MM / DOUBLE_COLUMN_MM
    title_offset = OVERVIEW_PANEL_TITLE_OFFSET_MM / DOUBLE_COLUMN_MM
    for name, x, top in anchors:
        y = top - drop
        letter = OVERVIEW_PANEL_LETTERS[name]
        fig.text(
            x + letter_inset,
            y,
            letter,
            fontsize=plot_settings.panel_label["size"],
            fontweight=plot_settings.panel_label["weight"],
            style=plot_settings.panel_label["style"],
            color=TREE_INK,
            ha="left",
            va="top",
            gid=f"panel-letter:{letter}",
        )
        fig.text(
            x + title_offset,
            y,
            OVERVIEW_TITLES[name],
            fontsize=BODY_PT,
            color=TREE_INK,
            ha="left",
            va="top",
            gid=f"panel-title:{name}",
        )


def _icon_donor(ax: mpl.axes.Axes, x: float, y: float, rx: float, ry: float) -> None:
    """Head over shoulders: the person a stool sample came from."""
    ax.add_patch(
        Ellipse((x, y + 0.55 * ry), 0.80 * rx, 0.80 * ry, facecolor="white", edgecolor=TREE_INK, linewidth=0.5)
    )
    ax.add_patch(
        Arc(
            (x, y - 0.75 * ry),
            1.9 * rx,
            1.4 * ry,
            theta1=25.0,
            theta2=155.0,
            edgecolor=TREE_INK,
            linewidth=0.5,
        )
    )


def _icon_stool(ax: mpl.axes.Axes, x: float, y: float, rx: float, ry: float) -> None:
    """A stool sample, drawn as the blob this literature has settled on."""
    ax.add_patch(Ellipse((x, y), 1.9 * rx, 1.0 * ry, facecolor=SCHEMATIC_STOOL_FILL, edgecolor=TREE_INK, linewidth=0.5))


def _icon_tube(ax: mpl.axes.Axes, x: float, y: float, rx: float, ry: float) -> None:
    """A microcentrifuge tube: one independent extraction and digestion."""
    half, lid, top, taper, tip = 0.34 * rx, y + 0.95 * ry, y + 0.72 * ry, y - 0.15 * ry, y - 0.95 * ry
    ax.add_patch(
        Polygon(
            [(x - half, top), (x + half, top), (x + half, taper), (x, tip), (x - half, taper)],
            closed=True,
            facecolor="white",
            edgecolor=TREE_INK,
            linewidth=0.5,
        )
    )
    ax.plot([x - 1.25 * half, x + 1.25 * half], [lid, lid], color=TREE_INK, linewidth=0.5)
    ax.plot([x - half, x - half], [top, lid], color=TREE_INK, linewidth=0.5)
    ax.plot([x + half, x + half], [top, lid], color=TREE_INK, linewidth=0.5)


def _icon_spectrum(ax: mpl.axes.Axes, x: float, y: float, rx: float, ry: float) -> None:
    """A stick spectrum: one LC-MS/MS acquisition."""
    heights = (0.55, 1.30, 0.35, 0.95, 0.50)
    base = y - 0.75 * ry
    for offset, height in zip(np.linspace(-0.70 * rx, 0.70 * rx, len(heights)), heights, strict=True):
        ax.plot(
            [x + offset, x + offset], [base, base + height * ry], color=TREE_INK, linewidth=0.5, solid_capstyle="butt"
        )
    ax.plot([x - rx, x + rx], [base, base], color=TREE_INK, linewidth=0.5)


SCHEMATIC_ICONS = (_icon_donor, _icon_stool, _icon_tube, _icon_spectrum)


def _schematic_offsets(stage: int, branch: int) -> tuple[float, ...]:
    """Vertical offsets of a stage's drawn copies: one before the branch, two from it on."""
    if stage < branch:
        return (0.0,)
    return (SCHEMATIC_BRANCH_DY, -SCHEMATIC_BRANCH_DY)


def _draw_schematic_row(  # noqa: PLR0913
    ax: mpl.axes.Axes,
    y: float,
    label: str,
    runs: int,
    radii: tuple[float, float],
    label_pt: float,
) -> None:
    """Draw one arm: its icons, the connectors between stages, and the branch fan."""
    branch = SCHEMATIC_BRANCH[label]
    rx, ry = radii
    band_left = SCHEMATIC_STAGE_X[branch] - rx - SCHEMATIC_BAND_PAD_X
    band_right = SCHEMATIC_STAGE_X[-1] + rx + SCHEMATIC_BAND_PAD_X
    band_half_height = SCHEMATIC_BRANCH_DY + ry + SCHEMATIC_BAND_PAD_Y
    ax.add_patch(
        FancyBboxPatch(
            (band_left, y - band_half_height),
            band_right - band_left,
            2 * band_half_height,
            boxstyle=f"round,pad=0,rounding_size={0.55 * ry}",
            facecolor=SCHEMATIC_VARIANT_COLOR,
            edgecolor="none",
            alpha=SCHEMATIC_VARIANT_ALPHA,
            zorder=0,
        )
    )
    ax.text(
        SCHEMATIC_LABEL_X,
        y,
        _wrap_group_label(label),
        ha="right",
        va="center",
        fontsize=label_pt,
        color=TREE_INK,
        linespacing=1.15,
    )
    ax.text(SCHEMATIC_COUNT_X, y, f"n = {runs}", ha="left", va="center", fontsize=label_pt, color=TREE_POOLED_TEXT)
    for stage, (x, icon) in enumerate(zip(SCHEMATIC_STAGE_X, SCHEMATIC_ICONS, strict=True)):
        offsets = _schematic_offsets(stage, branch)
        if stage:
            previous = _schematic_offsets(stage - 1, branch)
            for start in previous:
                for end in offsets:
                    # Fan out only at the branch itself. Once both stages carry two copies the
                    # lineages are already separate, so a cross-link would be a lie.
                    if len(previous) > 1 and start != end:
                        continue
                    ax.plot(
                        [SCHEMATIC_STAGE_X[stage - 1] + rx, x - rx],
                        [y + start, y + end],
                        color=SCHEMATIC_VARIANT_COLOR if stage >= branch else TREE_POOLED_FILL,
                        linewidth=SCHEMATIC_VARIANT_LINEWIDTH if stage >= branch else SCHEMATIC_SHARED_LINEWIDTH,
                        zorder=1,
                    )
        for offset in offsets:
            icon(ax, x, y + offset, rx, ry)


def _draw_design_schematic(ax: mpl.axes.Axes, runs: dict[str, int], label_pt: float | None = None) -> None:
    """Draw the replicate-hierarchy schematic: what each arm holds fixed and what it varies.

    Icon radii are corrected for the axes' own aspect so a head stays a circle: the data range
    is the unit square either way, but the panel is roughly twice as wide as it is tall, and an
    uncorrected radius draws every circle as a lens.
    """
    label_pt = plot_settings.font_sizes["small"] if label_pt is None else label_pt
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()
    figure = ax.get_figure()
    figure.canvas.draw()
    box = ax.get_window_extent(figure.canvas.get_renderer())
    radii = (SCHEMATIC_ICON_R * box.height / box.width, SCHEMATIC_ICON_R)
    for x, stage in zip(SCHEMATIC_STAGE_X, SCHEMATIC_STAGES, strict=True):
        ax.text(x, 0.995, stage, ha="center", va="top", fontsize=label_pt, color=TREE_POOLED_TEXT)
    for y, (_, label) in zip(SCHEMATIC_ROW_Y, SIMILARITY_GROUPS, strict=True):
        _draw_schematic_row(ax, y, label, runs[label], radii, label_pt)


def _arm_run_counts(pm: pd.DataFrame) -> dict[str, int]:
    """Runs contributing to each arm the similarity panel shows."""
    arms = pm.assign(group=pm["sample"].map(_group_of))
    counts = arms.groupby("group")["sample"].nunique()
    return {label: int(counts.get(label, 0)) for _, label in SIMILARITY_GROUPS}


def _assert_slots_hold(
    fig: mpl.figure.Figure,
    drawn: dict[str, mpl.axes.Axes],
    slots: dict[str, tuple[float, float]],
) -> None:
    """Fail if any left-column panel draws outside the slot it was allotted.

    OVERVIEW_LABEL_BAND_MM is a measurement, and a measurement taken at one type size is a
    guess at another. The slots tile with no gap between them, so a panel that overruns its own
    slot lands on its neighbour's content. This is what turns a silently overlapping figure
    into a refused one.

    The tolerance is renderer rounding, not slack: a panel whose axes box IS its slot reports a
    tight bbox a fraction of a pixel outside it. It stays well under the thinnest stroke the
    artwork spec allows, so nothing it admits is visible.
    """
    renderer = fig.canvas.get_renderer()
    for name, ax in drawn.items():
        bottom, height = slots[name]
        box = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        overrun = max(bottom - box.y0, box.y1 - bottom - height) * OVERVIEW_HEIGHT_MM
        assert overrun <= OVERVIEW_SLOT_TOLERANCE_MM, (
            f"panel {name} draws {overrun:.2f} mm outside its slot and onto its neighbour; "
            f"raise OVERVIEW_LABEL_BAND_MM[{name!r}] from {OVERVIEW_LABEL_BAND_MM[name]}"
        )


def _taxonomy_overview_figure(  # noqa: PLR0913
    schematic_runs: dict[str, int],
    assignments: SearchAssignments,
    similarity: pd.DataFrame,
    specificity: pd.DataFrame,
    micro: pd.DataFrame,
    funnel: dict[str, int],
) -> mpl.figure.Figure:
    """Compose assignment, descriptive replicate, source, resolution and taxonomy panels."""
    root = _build_taxonomy_tree(micro)
    provenance = _provenance_summary(funnel)
    slots = _overview_slots(specificity, provenance)
    row_c = _row_c_boxes(specificity, provenance)
    boxes = _overview_column_boxes(slots, specificity, provenance)
    label_pt = plot_settings.font_sizes["small"]
    with _manuscript_style():
        fig = plt.figure(figsize=publication_figure_size(DOUBLE_COLUMN_MM, OVERVIEW_HEIGHT_MM))
        drawn = {name: fig.add_axes(box) for name, box in boxes.items()}
        _draw_design_schematic(drawn["schematic"], schematic_runs, label_pt)
        _draw_search_assignments(drawn["assignment"], assignments)
        _draw_source_similarity(drawn["similarity"], similarity)
        _draw_resolution_funnel(drawn["specificity"], specificity, label_pt)
        # Panel d is self-contained: the smaller donut leaves room for direct labels.
        left, width = row_c["provenance"]
        tall = _provenance_panel_mm(provenance, label_pt) / OVERVIEW_HEIGHT_MM
        bottom = _ring_centre(slots) - 0.5 * tall
        provenance_ax = fig.add_axes((left, bottom, width, tall))
        _draw_annotated_provenance(provenance_ax, provenance, label_pt)
        tree_ax = fig.add_axes(OVERVIEW_TREE_BOX, projection="polar")
        max_rows = _draw_taxonomy_tree(tree_ax, root, _resolution_shares(micro), len(micro), label_pt)
        _tree_bar_key(fig, OVERVIEW_KEY_BOX, max_rows, label_pt)
        _draw_tree_phylum_key(fig, root, label_pt)
        _tree_source_funnel_text(
            fig,
            funnel,
            (
                OVERVIEW_TREE_TITLE_X + OVERVIEW_PANEL_TITLE_OFFSET_MM / DOUBLE_COLUMN_MM,
                1.0 - OVERVIEW_TITLE_MM / OVERVIEW_HEIGHT_MM,
            ),
            label_pt,
        )
        _panel_titles(fig, slots, row_c)
        _assignment_key(
            fig,
            OVERVIEW_TITLE_X + OVERVIEW_PANEL_TITLE_OFFSET_MM / DOUBLE_COLUMN_MM,
            sum(slots["similarity"]) - OVERVIEW_TITLE_MM / OVERVIEW_HEIGHT_MM,
            label_pt,
        )
        panel_slots = {**slots, "assignment": slots["similarity"]}
        _assert_slots_hold(fig, drawn, panel_slots)
    return fig


def _taxonomy_overview(
    pm: pd.DataFrame,
    assignments: SearchAssignments,
    lca: pd.DataFrame,
    out_stem: Path,
) -> None:
    """Export the lettered composite with descriptive replicate distributions."""
    similarity = _source_similarity_rows(pm)
    fig = _taxonomy_overview_figure(
        _arm_run_counts(pm),
        assignments,
        similarity,
        _taxonomy_specificity_summary(lca),
        _microbial_lineages(pm, lca),
        _source_funnel(pm),
    )
    preview = out_stem.with_name(f"{out_stem.name}_preview.png")
    paths = export_matplotlib_publication_figure(fig, out_stem, preview=preview)
    plt.close(fig)
    logger.info(f"Wrote {preview}")
    for path in paths.values():
        logger.info(f"Wrote {path}")


type SpeciesMatrix = tuple[pd.DataFrame, pd.Series, pd.Series, int]


def _species_by_sample_matrix(micro: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, int]:
    """Distinct species-resolved peptides per (sample, species), capped and pooled.

    A peptide is counted once per sample with run-level support, so the drawn rows plus the
    pooled tail sum to that run's species-resolved peptide count exactly.

    The tail is returned separately rather than as a last heatmap row. It sums 2,399 species,
    so it runs an order of magnitude above any single one and saturates every cell it occupies:
    a solid black stripe carrying no per-sample signal, while its magnitude drags the ramp and
    flattens the rows the panel exists to show. It belongs on the marginal bar, where a
    magnitude comparison is what the reader is doing anyway.

    Returns
    -------
    tuple
        ``(matrix, pooled, phylum_of, n_pooled)``. ``matrix`` is drawn species x sample counts,
        ``pooled`` is the tail's per-sample total, ``phylum_of`` maps each drawn species to its
        phylum, and ``n_pooled`` is how many species the tail holds.
    """
    resolved = micro.loc[micro["species"].notna(), ["sample", "norm", "phylum", "species"]]
    cells = resolved.drop_duplicates(["sample", "species", "norm"])
    matrix = cells.pivot_table(index="species", columns="sample", values="norm", aggfunc="size", fill_value=0)
    ranked = matrix.sum(axis=1).sort_values(ascending=False)
    drawn = list(ranked.head(SPECIES_BY_SAMPLE_CAP).index)
    tail = [species for species in ranked.index if species not in set(drawn)]
    pooled = matrix.loc[tail].sum(axis=0) if tail else pd.Series(0, index=matrix.columns)
    phylum_of = resolved.drop_duplicates("species").set_index("species")["phylum"]
    return matrix.loc[drawn], pooled, phylum_of, len(tail)


def _species_by_sample_columns(matrix: pd.DataFrame) -> list[tuple[str, list[str]]]:
    """Order the sample columns by arm, in the arm order every other panel uses."""
    arms = [label for _, label in EXPERIMENT_GROUPS if label not in EXCLUDED_ARMS]
    grouped = [(arm, sorted(s for s in matrix.columns if _group_of(s) == arm)) for arm in arms]
    placed = [(arm, samples) for arm, samples in grouped if samples]
    missing = sorted(set(matrix.columns) - {s for _, samples in placed for s in samples})
    assert not missing, f"{len(missing)} samples match no arm and would be dropped: {missing[:3]}"
    return placed


def _draw_species_depth(
    ax: mpl.axes.Axes,
    matrix: pd.DataFrame,
    pooled: pd.Series,
    order: list[str],
    label_pt: float,
) -> None:
    """Per-sample species-resolved peptide totals, split into the drawn rows and the tail.

    Depth spans a factor of three across these runs, so a heatmap cell cannot be read across
    columns without it. Stacking the split here does two jobs at once: it states the
    denominator the cells sit in, and it shows how much of each run the drawn rows account for,
    which is the question the cap raises and the heatmap cannot answer.
    """
    drawn = matrix[order].sum(axis=0).to_numpy() / 1000.0
    tail = pooled[order].to_numpy() / 1000.0
    positions = range(len(order))
    ax.bar(positions, drawn, width=0.8, color=SPECIES_DEPTH_FILL, linewidth=0)
    ax.bar(
        positions,
        tail,
        width=0.8,
        bottom=drawn,
        color=SPECIES_TAIL_FILL,
        linewidth=0,
    )
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_xticks([])
    ax.set_ylabel("Species-resolved\npeptides (thousands)", fontsize=label_pt)
    ax.tick_params(labelsize=label_pt, length=2, pad=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.margins(y=0)


def _draw_species_heatmap(
    ax: mpl.axes.Axes,
    matrix: pd.DataFrame,
    order: list[str],
    columns: list[tuple[str, list[str]]],
    label_pt: float,
) -> mpl.image.AxesImage:
    """Draw the species x sample counts, log-scaled, with an absent cell left blank.

    The scale is set by the NAMED rows. The pooled row sums 2,399 species, so it runs an order
    of magnitude above any one of them; letting it set the maximum pushes every species row
    into the middle of the ramp and throws away the contrast the panel exists to show. It
    saturates instead, which the colour bar's arrow declares.
    """
    values = matrix[order].to_numpy(dtype=float)
    named = [row for row, name in enumerate(matrix.index) if not _is_pooled_row(name)]
    masked = np.ma.masked_where(values == 0, values)
    base = BaseColormaps.get(SPECIES_BY_SAMPLE_CMAP)
    ramp = mpl.colors.LinearSegmentedColormap.from_list(
        f"{SPECIES_BY_SAMPLE_CMAP}_clipped", base(np.linspace(*SPECIES_BY_SAMPLE_CLIP, base.N))
    )
    ramp.set_bad(SPECIES_ABSENT_FILL)
    image = ax.imshow(
        masked,
        aspect="auto",
        cmap=ramp,
        norm=mpl.colors.LogNorm(vmin=1, vmax=values[named].max()),
        interpolation="nearest",
    )
    ax.set_yticks(range(len(matrix)), [_species_row_label(name) for name in matrix.index])
    ax.set_xticks([])
    for text, name in zip(ax.get_yticklabels(), matrix.index, strict=True):
        text.set_style("normal" if _is_pooled_row(name) else "italic")
    # The pad clears the phylum track, which sits between the labels and the cells.
    ax.tick_params(labelsize=label_pt, length=0, pad=SPECIES_LABEL_PAD_PT)
    # Arm boundaries are drawn on the cells rather than left as gaps: a gap costs a column's
    # width per arm, and with 58 columns in 146 mm that is a column the reader could have had.
    edge = 0
    for _, samples in columns[:-1]:
        edge += len(samples)
        ax.axvline(edge - 0.5, color="white", linewidth=plot_settings.linewidths["large"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def _annotate_species_arms(
    ax: mpl.axes.Axes,
    columns: list[tuple[str, list[str]]],
    label_pt: float,
) -> None:
    """Name each arm under the block of columns it owns, with its run count."""
    start = 0
    for arm, samples in columns:
        centre = start + (len(samples) - 1) / 2.0
        ax.annotate(
            f"{_wrap_group_label(arm)}\nn = {len(samples)}",
            xy=(centre, 1.0),
            xytext=(centre, -0.012),
            xycoords=("data", "axes fraction"),
            textcoords=("data", "axes fraction"),
            ha="center",
            va="top",
            fontsize=label_pt,
            linespacing=1.2,
        )
        start += len(samples)


def _is_pooled_row(name: str) -> bool:
    """A pooled row's name is a count of taxa, so it starts with a digit and no binomial does."""
    return name[:1].isdigit()


def _species_row_label(name: str) -> str:
    """Abbreviate a binomial to its genus initial, as the containment panel's rim labels do.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figures import _species_row_label
    >>> _species_row_label("Blautia_A wexlerae_A")
    'B. wexlerae A'
    >>> _species_row_label("2399 more species")
    '2399 more species'
    """
    if _is_pooled_row(name):
        return name
    genus, _, epithet = name.partition(" ")
    return _display_taxon(name) if not epithet else f"{genus[0]}. {_display_taxon(epithet)}"


def _draw_species_phyla(
    ax: mpl.axes.Axes,
    matrix: pd.DataFrame,
    phylum_of: pd.Series,
    colors: dict[str, str],
) -> None:
    """Colour each species row by its phylum, using Figure 5's clade colours.

    A categorical track rather than tinted row labels: the cells already carry a sequential
    ramp, and a hue inside the plot area would have to be read against it. Phyla the
    containment hierarchy does not name take the same grey as its pooled sibling, so the
    two figures agree on what grey means.
    """
    strip = [[0.0] if name in phylum_of.index else [1.0] for name in matrix.index]
    fills = [colors.get(phylum_of.get(name), TREE_POOLED_FILL) for name in matrix.index]
    ax.imshow(np.zeros((len(strip), 1)), aspect="auto", cmap=mpl.colors.ListedColormap(["none"]))
    for row, fill in enumerate(fills):
        ax.add_patch(mpl.patches.Rectangle((-0.5, row - 0.5), 1, 1, facecolor=fill, edgecolor="none"))
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(len(matrix) - 0.5, -0.5)
    ax.set_axis_off()


def _species_by_sample_figure(
    micro: pd.DataFrame,
    root: TaxonNode,
    *,
    species_data: SpeciesMatrix | None = None,
) -> tuple[mpl.figure.Figure, pd.DataFrame]:
    """Supplementary panel: species-resolved peptides per species per sample.
    Figure 5 pools every run into one containment hierarchy, which cannot show whether a
    clade is carried by every run or by one deep run. This is that check: rows are the
    species carrying most of the signal, columns are runs grouped by arm, and the marginal
    bar is each run's depth.
    """
    matrix, pooled, phylum_of, n_pooled = species_data or _species_by_sample_matrix(micro)
    columns = _species_by_sample_columns(matrix)
    order = [sample for _, samples in columns for sample in samples]
    label_pt = plot_settings.font_sizes["small"]
    height_mm = SPECIES_BY_SAMPLE_MARGIN_MM + len(matrix) * SPECIES_ROW_MM
    assert height_mm <= MAX_FIGURE_HEIGHT_MM, (
        f"the panel solves to {height_mm:.0f} mm, over the {MAX_FIGURE_HEIGHT_MM} mm artwork ceiling; "
        f"lower SPECIES_BY_SAMPLE_CAP from {SPECIES_BY_SAMPLE_CAP}"
    )
    with _manuscript_style():
        fig = plt.figure(figsize=publication_figure_size(DOUBLE_COLUMN_MM, height_mm))
        heat = fig.add_axes(SPECIES_HEATMAP_BOX)
        image = _draw_species_heatmap(heat, matrix, order, columns, label_pt)
        _annotate_species_arms(heat, columns, label_pt)
        _draw_species_phyla(fig.add_axes(SPECIES_PHYLUM_BOX), matrix, phylum_of, _tree_phylum_colors(root))
        depth = fig.add_axes((SPECIES_HEATMAP_BOX[0], SPECIES_DEPTH_BOTTOM, SPECIES_HEATMAP_BOX[2], SPECIES_DEPTH_H))
        _draw_species_depth(depth, matrix, pooled, order, label_pt)
        bar = fig.colorbar(image, cax=fig.add_axes(SPECIES_COLORBAR_BOX), extend="max")
        bar.set_label("Distinct peptides in that run", fontsize=label_pt)
        bar.ax.tick_params(labelsize=label_pt, length=2, pad=1)
        bar.outline.set_visible(False)
    table = pd.concat([matrix, pooled.rename(_pooled_name(n_pooled, "species")).to_frame().T])
    return fig, table


def _species_by_sample(
    micro: pd.DataFrame,
    root: TaxonNode,
    out_png: Path,
    *,
    species_data: SpeciesMatrix | None = None,
) -> None:
    """Export the supplementary species-by-sample panel and the matrix behind it."""
    fig, table = _species_by_sample_figure(micro, root, species_data=species_data)
    table_path = out_png.with_suffix(".csv")
    table.to_csv(table_path)
    stem = out_png.with_suffix("").with_name(f"{out_png.stem}_nbt")
    paths = export_matplotlib_publication_figure(fig, stem, preview=out_png)
    plt.close(fig)
    logger.info(f"Wrote {table_path}")
    for path in paths.values():
        logger.info(f"Wrote {path}")


def _species_dot_areas(values: np.ndarray, max_count: float) -> np.ndarray:
    """Marker area per count: the log of the count maps to the dot's RADIUS.

    Mapping it to the area instead is the textbook advice and it fails here. Counts run over
    three orders of magnitude, so the log already compresses them, and compressing again into
    an area leaves 100 and 500 peptides differing by 15% of a diameter -- invisible at 2.6 mm.
    Radius doubles that separation, which is what makes the high end of the matrix readable.

    The ceiling is the grid cell: a dot wider than its column overlaps its neighbour and stops
    being a per-cell reading at all.
    """
    scaled = np.log10(1.0 + values) / np.log10(1.0 + max_count)
    radius = SPECIES_DOT_RADIUS_MIN + (SPECIES_DOT_RADIUS_MAX - SPECIES_DOT_RADIUS_MIN) * scaled
    return radius**2


def _draw_species_dots(  # noqa: PLR0913
    ax: mpl.axes.Axes,
    matrix: pd.DataFrame,
    order: list[str],
    columns: list[tuple[str, list[str]]],
    phylum_of: pd.Series,
    colors: dict[str, str],
    label_pt: float,
) -> None:
    """Draw each (species, run) count as a dot sized by count and coloured by phylum.

    The heatmap variant spends colour on the count and has to carry the clade in a separate
    track. Here the two swap: area carries the count and colour carries the clade, so the
    phylum structure reads straight off the plot and the track is redundant.
    """
    values = matrix[order].to_numpy(dtype=float)
    rows, cols = np.nonzero(values)
    fills = [colors.get(phylum_of.get(matrix.index[row]), TREE_POOLED_FILL) for row in rows]
    for row in range(len(matrix)):
        ax.axhline(row, color=SPECIES_DOT_GUIDE, linewidth=0.25, zorder=0)
    ax.scatter(
        cols,
        rows,
        s=_species_dot_areas(values[rows, cols], values.max()),
        c=fills,
        linewidths=0,
        zorder=2,
    )
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylim(len(matrix) - 0.5, -0.5)
    ax.set_yticks(range(len(matrix)), [_species_row_label(name) for name in matrix.index])
    ax.set_xticks([])
    for text in ax.get_yticklabels():
        text.set_style("italic")
    ax.tick_params(labelsize=label_pt, length=0, pad=2)
    edge = 0
    for _, samples in columns[:-1]:
        edge += len(samples)
        ax.axvline(edge - 0.5, color=SPECIES_DOT_GUIDE, linewidth=0.6, zorder=1)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _species_dot_size_handles(max_count: float) -> list[mpl.lines.Line2D]:
    """Reference dots for the area scale; a log area scale is unreadable without one."""
    ticks = [tick for tick in SPECIES_DOT_KEY_TICKS if tick <= max_count]
    return [
        mpl.lines.Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=float(np.sqrt(_species_dot_areas(np.array([tick]), max_count)[0])),
            color=TREE_POOLED_TEXT,
            label=_fmt(tick),
        )
        for tick in ticks
    ]


def _species_dotplot_figure(
    micro: pd.DataFrame,
    root: TaxonNode,
    *,
    species_data: SpeciesMatrix | None = None,
) -> mpl.figure.Figure:
    """The species-by-sample supplement drawn as dots: area is count, colour is clade."""
    matrix, pooled, phylum_of, _ = species_data or _species_by_sample_matrix(micro)
    columns = _species_by_sample_columns(matrix)
    order = [sample for _, samples in columns for sample in samples]
    label_pt = plot_settings.font_sizes["small"]
    height_mm = SPECIES_BY_SAMPLE_MARGIN_MM + len(matrix) * SPECIES_ROW_MM
    with _manuscript_style():
        fig = plt.figure(figsize=publication_figure_size(DOUBLE_COLUMN_MM, height_mm))
        dots = fig.add_axes(SPECIES_DOT_BOX)
        _draw_species_dots(dots, matrix, order, columns, phylum_of, _tree_phylum_colors(root), label_pt)
        _annotate_species_arms(dots, columns, label_pt)
        depth = fig.add_axes((SPECIES_DOT_BOX[0], SPECIES_DEPTH_BOTTOM, SPECIES_DOT_BOX[2], SPECIES_DEPTH_H))
        _draw_species_depth(depth, matrix, pooled, order, label_pt)
    return fig


def _species_dotplot(
    micro: pd.DataFrame,
    root: TaxonNode,
    out_png: Path,
    *,
    species_data: SpeciesMatrix | None = None,
) -> None:
    """Export the dot-plot variant of the species-by-sample supplement."""
    fig = _species_dotplot_figure(micro, root, species_data=species_data)
    stem = out_png.with_suffix("").with_name(f"{out_png.stem}_nbt")
    paths = export_matplotlib_publication_figure(fig, stem, preview=out_png)
    plt.close(fig)
    for path in paths.values():
        logger.info(f"Wrote {path}")


def _species_by_sample_legend_figure(
    micro: pd.DataFrame,
    *,
    species_data: SpeciesMatrix | None = None,
) -> mpl.figure.Figure:
    """Build the standalone depth-fill and dot-size legend for both species panels."""
    matrix, _, _, n_pooled = species_data or _species_by_sample_matrix(micro)
    max_count = float(matrix.to_numpy().max())
    label_pt = plot_settings.font_sizes["small"]
    with _manuscript_style():
        fig = plt.figure(figsize=publication_figure_size(SPECIES_LEGEND_WIDTH_MM, SPECIES_LEGEND_HEIGHT_MM))
        depth_handles = [
            Patch(facecolor=SPECIES_DEPTH_FILL, edgecolor="none", label=f"{len(matrix)} drawn species"),
            Patch(
                facecolor=SPECIES_TAIL_FILL,
                edgecolor="none",
                label=f"Sparse tail ({_pooled_name(n_pooled, 'species')})",
            ),
        ]
        fig.legend(
            handles=depth_handles,
            loc="upper left",
            bbox_to_anchor=(0.0, 1.3),
            frameon=False,
            fontsize=label_pt,
            title="Per-run species-resolved depth",
            title_fontsize=label_pt,
            ncol=2,
        )
        dot_handles = _species_dot_size_handles(max_count)
        fig.legend(
            handles=dot_handles,
            loc="upper left",
            bbox_to_anchor=(0.60, 1.3),
            frameon=False,
            fontsize=label_pt,
            title="Dot area: distinct peptides in that run",
            title_fontsize=label_pt,
            ncol=len(dot_handles),
            handletextpad=0.2,
            columnspacing=0.9,
        )
    return fig


def _species_by_sample_legend(
    micro: pd.DataFrame,
    out_stem: Path,
    *,
    species_data: SpeciesMatrix | None = None,
) -> None:
    """Export one standalone legend artifact family shared by both species panels."""
    fig = _species_by_sample_legend_figure(micro, species_data=species_data)
    paths = export_matplotlib_publication_figure(fig, out_stem)
    plt.close(fig)
    for path in paths.values():
        logger.info(f"Wrote {path}")


# Supplementary conversion panel: of the prediction entries appended to each per-run search,
# the share with accepted run-level peptide support. The rate is descriptive, not precision.
#
# The two arms have different denominators. The preds arm appends every score-passing
# prediction over cRAP; the uhgp90 arm appends the floor-passing predictions not explained by
# the UHGP-90 + human + cRAP catalogue.
CONVERSION_ARMS = (
    (PREDS_SEARCH_ARM, "All predictions\nover cRAP"),
    (UHGP90_SEARCH_ARM, "Novel predictions\nover UHGP-90"),
)
CONVERSION_BAR_WIDTH = 0.5
CONVERSION_PANEL_MM = (plot_settings.preset_sizes["0.4"], 44.0)
CONVERSION_DOT_JITTER = 0.10
CONVERSION_DOT_SEED = 20260826


def _appended_entry_count(path: Path) -> int:
    with path.open() as handle:
        return sum(1 for line in handle if line.startswith(f">{PREDICTION_TAG}"))


def _supported_entry_count(path: Path) -> int:
    proteins: set[str] = set()
    for chunk in pd.read_csv(path, sep="\t", usecols=["Protein"], chunksize=500_000, dtype=str):
        tagged = chunk["Protein"].fillna("")
        proteins.update(tagged[tagged.str.startswith(PREDICTION_TAG)])
    return len(proteins)


def _conversion_rows(output_root: Path, analysed: set[str], analysis_identity: dict) -> pd.DataFrame:
    """Per arm and run, count appended entries and entries with run-level support."""
    rows = []
    for arm, _ in CONVERSION_ARMS:
        searches = validated_run_searches(
            output_root,
            arm,
            require_current_producer=False,
            analysis_identity=analysis_identity,
        )
        if set(searches) != analysed:
            raise ValueError(f"{arm} conversion cohort differs from the analysed cohort")
        for run, search in searches.items():
            appended = _appended_entry_count(search.search_fasta_path)
            supported = _supported_entry_count(search.psm_path)
            if supported > appended:
                raise ValueError(f"{arm}/{run}: more supported entries than appended entries")
            rows.append({"arm": arm, "sample": run, "appended": appended, "supported": supported})
    return pd.DataFrame(rows)


def _draw_conversion(ax: mpl.axes.Axes, table: pd.DataFrame, label_pt: float) -> None:
    """One pooled-rate bar per arm, its denominator on the bar, per-run rates as dots."""
    rng = np.random.default_rng(CONVERSION_DOT_SEED)
    for x, (arm, _label) in enumerate(CONVERSION_ARMS):
        rows = table[table["arm"] == arm]
        appended, supported = int(rows["appended"].sum()), int(rows["supported"].sum())
        pooled = supported / appended
        ax.bar(x, pooled, width=CONVERSION_BAR_WIDTH, color=ASSIGNMENT_ALPHANOVO_FILL, zorder=2)
        jitter = rng.uniform(-CONVERSION_DOT_JITTER, CONVERSION_DOT_JITTER, len(rows))
        ax.scatter(x + jitter, rows["supported"] / rows["appended"], s=2.5, color=TREE_INK, zorder=3, linewidths=0)
        ax.annotate(
            f"{pooled:.1%}\n{_fmt(supported)} of {_fmt(appended)}",
            xy=(x, pooled),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=label_pt,
        )
    ax.set_xticks(range(len(CONVERSION_ARMS)), [label for _, label in CONVERSION_ARMS])
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    label_axes(ax, xlabel="", ylabel="Appended entries with support")
    ax.tick_params(labelsize=label_pt)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="y", linewidth=plot_settings.linewidths["small"], alpha=0.35, zorder=0)
    ax.set_axisbelow(True)


def _prediction_conversion(
    output_root: Path,
    analysed: set[str],
    out_png: Path,
    analysis_identity: dict,
) -> None:
    """Export the conversion supplement and the per-run table behind it."""
    table = _conversion_rows(output_root, analysed, analysis_identity)
    table.to_csv(out_png.with_suffix(".csv"), index=False)
    label_pt = plot_settings.font_sizes["small"]
    with _manuscript_style():
        fig = plt.figure(figsize=publication_figure_size(*CONVERSION_PANEL_MM))
        ax = fig.add_axes((0.16, 0.14, 0.82, 0.80))
        _draw_conversion(ax, table, label_pt)
    stem = out_png.with_suffix("").with_name(f"{out_png.stem}_nbt")
    paths = export_matplotlib_publication_figure(fig, stem, preview=out_png)
    plt.close(fig)
    logger.info(f"Wrote {out_png.with_suffix('.csv')}")
    for path in paths.values():
        logger.info(f"Wrote {path}")


def _required_bag_hits(output_root: Path, pm: pd.DataFrame) -> Path | None:
    """The bag rescue's genome hits, or ``None`` when no row was rescued by a bag.

    A folded parquet and a missing hit table would otherwise leave every rescued peptide
    without a genome, which counts as taxonomically unresolved rather than as absent input
    and quietly deflates the resolution the figure reports.
    """
    if not bool((pm["matched_by"] == "bag").any()):
        return None
    hits = output_root / "matches" / "anchor_bag" / "microbial_bag_genome_hits.tsv"
    if not hits.exists():
        raise FileNotFoundError(f"{pm['matched_by'].eq('bag').sum():,} rows are bag-rescued but {hits} is missing")
    return hits


def _recorded_analysis_runs(provenance: dict) -> pd.DataFrame:
    """Read the run manifest already validated through root provenance."""
    identity = provenance.get("summary_outputs", {}).get("analysis_runs")
    if identity is None:
        raise ValueError("root provenance records no analysis run manifest")
    runs = pd.read_csv(identity["path"], usecols=["sample", "total"], dtype={"sample": str})
    if runs["sample"].duplicated().any():
        raise ValueError("recorded analysis run manifest contains duplicate samples")
    cohort = provenance["cohort"]
    if sorted(runs["sample"]) != sorted(str(sample) for sample in cohort["samples"]):
        raise ValueError("recorded analysis runs differ from the root-provenance cohort")
    if len(runs) != int(cohort["run_count"]) or int(runs["total"].sum()) != int(cohort["filtered_prediction_rows"]):
        raise ValueError("recorded analysis run totals differ from root provenance")
    return runs.sort_values("sample").reset_index(drop=True)


def _figure_search_inputs(
    output_root: Path,
    analysed: set[str],
    analysis_identity: dict,
) -> dict[str, dict[str, dict]]:
    """Validate and retain every completed DDA search payload consumed by the figures."""
    inputs: dict[str, dict[str, dict]] = {}
    for arm in FIGURE_SEARCH_ARMS:
        searches = validated_run_searches(
            output_root,
            arm,
            require_current_producer=False,
            analysis_identity=analysis_identity,
        )
        if set(searches) != analysed:
            raise ValueError(f"{arm} figure inputs differ from the analysed cohort")
        inputs[arm] = {sample: searches[sample].completion for sample in sorted(searches)}
    return inputs


def _pooled_prediction_search_inputs(output_root: Path, analysed: set[str]) -> dict[str, dict]:
    """Bind the pooled search database, parameters, cohort, and accepted results."""
    return {name: _file_identity(path) for name, path in _pooled_prediction_search_paths(output_root, analysed).items()}


def _validate_pooled_prediction_search_inputs(
    output_root: Path,
    provenance_path: Path,
    analysed: set[str],
    recorded: object,
    current: dict[str, dict] | None,
) -> None:
    """Require the recorded pooled search to equal its current file identities."""
    if current is None:
        current = _pooled_prediction_search_inputs(output_root, analysed)
    if recorded != current:
        raise ValueError(f"{provenance_path}: pooled prediction search inputs changed")


def _write_figures_provenance(
    output_root: Path,
    root_provenance: dict,
    analysed: set[str],
    analysis_identity: dict,
) -> dict:
    """Bind every figure artifact to its code, root analysis, taxonomy and DDA inputs."""
    summary = output_root / "summary"
    outputs = {name: _file_identity(summary / name) for name in FIGURE_OUTPUT_NAMES}
    manifest = {
        "schema": FIGURES_PROVENANCE_SCHEMA,
        "producer_digest": _sha256(Path(__file__)),
        "root_provenance": _file_identity(output_root / "PROVENANCE.json"),
        "operating_point": root_provenance["selected_operating_point"],
        "lineage_metadata": _file_identity(output_root / "reference" / "genomes-all_metadata.tsv"),
        "dda_searches": _figure_search_inputs(output_root, analysed, analysis_identity),
        "pooled_prediction_search": _pooled_prediction_search_inputs(output_root, analysed),
        "outputs": outputs,
    }
    _write_json_atomic(summary / FIGURES_PROVENANCE_NAME, manifest)
    return manifest


def validate_figures_provenance(
    output_root: Path,
    *,
    analysis_identity: dict | None = None,
    dda_searches: dict[str, dict[str, dict]] | None = None,
    pooled_prediction_search: dict[str, dict] | None = None,
) -> dict:
    """Validate the Figure 5 manifest and every input and output identity it binds."""
    path = output_root / "summary" / FIGURES_PROVENANCE_NAME
    if not path.is_file():
        raise FileNotFoundError(f"missing figure provenance: {path}; rerun figures")
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != FIGURES_PROVENANCE_SCHEMA:
        raise ValueError(f"unsupported figure provenance schema in {path}")
    if manifest.get("producer_digest") != _sha256(Path(__file__)):
        raise ValueError(f"{path}: figure producer code changed")
    if analysis_identity is None:
        analysis_identity = validated_analysis_identity(output_root, require_current_producer=False)
    recorded = manifest.get("dda_searches")
    if not isinstance(recorded, dict) or set(recorded) != set(FIGURE_SEARCH_ARMS):
        raise ValueError(f"{path}: figure DDA search arms changed")
    analysed = set(recorded[PREDS_SEARCH_ARM])
    if dda_searches is None:
        dda_searches = _figure_search_inputs(output_root, analysed, analysis_identity)
    if dda_searches != recorded:
        raise ValueError(f"{path}: figure DDA completion payloads changed")
    _validate_pooled_prediction_search_inputs(
        output_root,
        path,
        analysed,
        manifest.get("pooled_prediction_search"),
        pooled_prediction_search,
    )
    for identity in _frozen_file_identities(manifest):
        _validate_file_identity(identity, str(identity["path"]))
    return manifest


def _prune_unprovenanced_summary(output_root: Path, root_provenance: dict, figure_provenance: dict) -> list[Path]:
    """Delete summary files not bound by root or figure provenance."""
    summary = (output_root / "summary").resolve()
    allowed = {summary / FIGURES_PROVENANCE_NAME}
    for manifest in (root_provenance.get("summary_outputs", {}), figure_provenance["outputs"]):
        allowed.update(Path(str(identity["path"])).resolve() for identity in manifest.values())
    entries = list(summary.iterdir())
    if len(entries) > 1_000:
        raise ValueError(f"refusing to prune unexpectedly large summary directory: {summary}")
    directories = [path for path in entries if path.is_dir()]
    if directories:
        raise ValueError(f"summary provenance expects a flat directory; found {directories}")
    removed = []
    for path in entries:
        if path.resolve() not in allowed:
            path.unlink()
            removed.append(path)
            logger.info(f"Removed unprovenanced summary file {path}")
    return removed


def _publish_figures_provenance(
    output_root: Path,
    root_provenance: dict,
    analysed: set[str],
    analysis_identity: dict,
    *,
    prune_unprovenanced: bool,
) -> None:
    """Write and validate figure provenance, then optionally remove unbound summary files."""
    manifest = _write_figures_provenance(output_root, root_provenance, analysed, analysis_identity)
    validate_figures_provenance(
        output_root,
        analysis_identity=analysis_identity,
        dda_searches=manifest["dda_searches"],
        pooled_prediction_search=manifest["pooled_prediction_search"],
    )
    if prune_unprovenanced:
        _prune_unprovenanced_summary(output_root, root_provenance, manifest)
    logger.info(f"Wrote {output_root / 'summary' / FIGURES_PROVENANCE_NAME}")


def _pooled_assignment_table(assignments: SearchAssignments, standard_arm: str, augmented_arm: str) -> pd.DataFrame:
    """Tabulate the pooled AN- and AN+ counts; ``_read_search_assignments`` is its inverse."""
    rows = []
    for label, search_arm, arm_counts in (
        ("AN-", standard_arm, assignments.an_minus),
        ("AN+", augmented_arm, assignments.an_plus),
    ):
        rows.append(
            {
                "arm": label,
                "search_arm": search_arm,
                "basis_spectra": arm_counts.spectra.basis,
                "appended_spectra": arm_counts.spectra.appended,
                "accepted_spectra": arm_counts.spectra.total,
                "basis_sequences": arm_counts.sequences.basis,
                "appended_sequences": arm_counts.sequences.appended,
                "distinct_normalized_sequences": arm_counts.sequences.total,
            }
        )
    return pd.DataFrame(rows)


def _read_search_assignments(path: Path) -> SearchAssignments:
    """Load pooled AN- and AN+ counts from a table written by ``_pooled_assignment_table``."""
    table = pd.read_csv(path).set_index("arm")

    def arm(label: str) -> SearchArmAssignments:
        row = table.loc[label]
        return SearchArmAssignments(
            spectra=AssignmentPartition(basis=int(row["basis_spectra"]), appended=int(row["appended_spectra"])),
            sequences=AssignmentPartition(basis=int(row["basis_sequences"]), appended=int(row["appended_sequences"])),
        )

    return SearchAssignments(an_minus=arm("AN-"), an_plus=arm("AN+"))


def _write_search_assignment_tables(  # noqa: PLR0913
    output_root: Path,
    analysed: set[str],
    analysis_identity: dict,
    standard_arm: str,
    augmented_arm: str,
    stem: str,
) -> SearchAssignments:
    """Write the pooled and per-run AN-/AN+ assignment tables for one basis."""
    assignments, assignments_by_run = _search_assignment_comparison(
        output_root,
        analysed,
        analysis_identity,
        standard_arm,
        augmented_arm,
    )
    summary = output_root / "summary"
    assignments_by_run.to_csv(summary / f"{stem}_by_run.csv", index=False)
    _pooled_assignment_table(assignments, standard_arm, augmented_arm).to_csv(summary / f"{stem}.csv", index=False)
    logger.info(f"Wrote {summary / f'{stem}.csv'}")
    return assignments


@app.command("search-assignments")
def search_assignments(
    space: str = typer.Option(
        ..., help="Search space whose <space>_standard (AN-) and <space> (AN+) arms are counted."
    ),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> None:
    """Write fig5_search_assignments-style AN-/AN+ tables for one complete per-run basis.

    Counts the completed ``<space>_standard`` and ``<space>`` cohorts the same way Figure 5
    counts the UHGP-90 basis, into ``summary/fig5_search_assignments_<space>{,_by_run}.csv``.
    """
    provenance = validate_frozen_root_provenance(output_root)
    analysis_identity = validated_analysis_identity(
        output_root,
        require_current_producer=False,
        frozen_provenance=provenance,
    )
    analysed = set(_recorded_analysis_runs(provenance)["sample"].astype(str))
    _write_search_assignment_tables(
        output_root,
        analysed,
        analysis_identity,
        f"{space}_standard",
        space,
        f"fig5_search_assignments_{space}",
    )


@app.command()
def taxonomy(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    prune_unprovenanced: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Delete summary files not bound by root or figure provenance.",
    ),
) -> None:
    """Build Figure 5 from provenance-bound upstream and DDA artifacts."""
    provenance = validate_frozen_root_provenance(output_root)
    analysis_identity = validated_analysis_identity(
        output_root,
        require_current_producer=False,
        frozen_provenance=provenance,
    )
    analysis_runs = _recorded_analysis_runs(provenance)
    pm_all = pd.read_parquet(output_root / "matches" / "peptide_matches.parquet")
    pm_all["sample"] = pm_all["sample"].astype(str)
    actual_runs = pm_all.groupby("sample", sort=True).size().astype(int).to_dict()
    recorded_runs = analysis_runs.set_index("sample")["total"].astype(int).to_dict()
    if actual_runs != recorded_runs:
        raise ValueError("figure match table does not equal the provenance-bound run manifest")
    microbial_methods = set(pm_all.loc[pm_all["microbial"], "matched_by"].dropna())
    if not microbial_methods.issubset({"exact", "bag", "mass"}):
        raise ValueError(f"microbial taxonomy contains unsupported match paths: {sorted(microbial_methods)}")

    analysed = set(analysis_runs["sample"].astype(str))
    assignments = _write_search_assignment_tables(
        output_root,
        analysed,
        analysis_identity,
        UHGP90_STANDARD_SEARCH_ARM,
        UHGP90_SEARCH_ARM,
        UHGP90_ASSIGNMENTS_STEM,
    )
    summary = output_root / "summary"

    pm = _restrict_to_pooled_search_supported(_drop_excluded_arms(pm_all), output_root)
    hits = load_reference_hits(output_root)
    pm["tier"] = attribute_rows(pm, hits)
    tier_controls(pm, hits).to_csv(summary / ATTRIBUTION_CONTROLS_NAME, index=False)
    tier_table(pm["tier"]).to_csv(summary / ATTRIBUTION_TIERS_NAME, index=False)
    logger.info("attribution tiers: " + ", ".join(f"{key}={n:,}" for key, n in pm["tier"].value_counts().items()))
    microbial_norms = set(pm.loc[pm["microbial"], "norm"])
    lineages = _load_lineages(output_root / "reference" / "genomes-all_metadata.tsv")
    lca = _peptide_lca(
        output_root / "matches" / "rust" / "microbial_hits.tsv",
        _required_bag_hits(output_root, pm_all),
        lineages,
        peptide_universe=microbial_norms,
    )
    resolved = {rank: int(lca[rank].notna().sum()) for rank in TREE_RANKS}
    logger.info("peptides resolved per rank: " + ", ".join(f"{rank}={n:,}" for rank, n in resolved.items()))
    pm.to_parquet(summary / SUPPORTED_ROWS_NAME, index=False)
    lca.to_parquet(summary / PEPTIDE_LCA_NAME, index=False)

    root = _draw_composite(pm, assignments, lca, summary)
    per_sample = pm.loc[pm["microbial"], ["sample", "norm"]].merge(lca, on="norm", how="left", validate="m:1")
    species_data = _species_by_sample_matrix(per_sample)
    _species_by_sample(per_sample, root, summary / "species_by_sample.png", species_data=species_data)
    _species_dotplot(per_sample, root, summary / "species_by_sample_dots.png", species_data=species_data)
    _species_by_sample_legend(per_sample, summary / "species_by_sample_legend", species_data=species_data)
    _prediction_conversion(output_root, analysed, summary / "prediction_conversion.png", analysis_identity)
    _publish_figures_provenance(
        output_root,
        provenance,
        analysed,
        analysis_identity,
        prune_unprovenanced=prune_unprovenanced,
    )


@app.command()
def redraw(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    prune_unprovenanced: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Delete summary files not bound by root or figure provenance.",
    ),
) -> None:
    """Redraw the Figure 5 composite from the frames the last ``taxonomy`` run wrote.

    Support filtering and taxonomy are not recomputed, so a layout change takes a minute instead
    of a cluster job. The attribution tiers are recomputed from the stored reference scans, so
    a change to the tier rules needs no rerun either. The figure provenance is republished
    because the outputs change.
    """
    provenance = validate_frozen_root_provenance(output_root)
    analysis_identity = validated_analysis_identity(
        output_root,
        require_current_producer=False,
        frozen_provenance=provenance,
    )
    analysed = set(_recorded_analysis_runs(provenance)["sample"].astype(str))
    summary = output_root / "summary"
    pm = pd.read_parquet(summary / SUPPORTED_ROWS_NAME)
    lca = pd.read_parquet(summary / PEPTIDE_LCA_NAME)
    assignments = _read_search_assignments(summary / f"{UHGP90_ASSIGNMENTS_STEM}.csv")
    hits = load_reference_hits(output_root)
    pm["tier"] = attribute_rows(pm, hits)
    tier_controls(pm, hits).to_csv(summary / ATTRIBUTION_CONTROLS_NAME, index=False)
    tier_table(pm["tier"]).to_csv(summary / ATTRIBUTION_TIERS_NAME, index=False)
    pm.to_parquet(summary / SUPPORTED_ROWS_NAME, index=False)
    _draw_composite(pm, assignments, lca, summary)
    _publish_figures_provenance(
        output_root,
        provenance,
        analysed,
        analysis_identity,
        prune_unprovenanced=prune_unprovenanced,
    )


def _draw_composite(pm: pd.DataFrame, assignments: SearchAssignments, lca: pd.DataFrame, summary: Path) -> TaxonNode:
    """Draw the composite; return the drawn taxonomy tree."""
    _taxonomy_overview(pm, assignments, lca, summary / COMPOSITE_STEM)
    return _build_taxonomy_tree(_microbial_lineages(pm, lca))


if __name__ == "__main__":
    app()
