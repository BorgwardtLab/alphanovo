"""Taxonomy figures for the matched microbial peptides.

Maps every matched microbial peptide to its UHGP genome (the ``MGYG...`` prefix of the
protein id, or the genome the anchor-bag rescue recorded), then to the MGnify GTDB lineage,
and assigns each unique peptide to the lowest common ancestor (LCA) of all genomes it hits --
so a peptide shared across genera is only placed as deep as those genomes agree.

Produces:
  summary/fig5.pdf / .svg / .png     the composite: design, reproducibility, provenance,
                                     LCA depth and the radial taxonomy tree
  summary/fig5_preview.png           the same drawing at screen resolution
  summary/species_by_sample_nbt.*    supplement: distinct peptides per species per run
  summary/species_by_sample_dots_nbt.*  the same matrix drawn as dots
  summary/taxonomy_sankey_nbt.*      supplement: the tree as conserved linear flows, with
                                     a grey sink per rank carrying the resolution loss
  summary/prediction_conversion_nbt.*  supplement: share of appended search-space entries
                                     confirmed per arm, with the per-run spread
  summary/species_by_sample.csv      the matrix behind both supplements
  summary/analysis_runs.csv          the runs analysed; dda_verification.py reads this
"""

import functools
import math
import textwrap
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import typer
from loguru import logger
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex
from matplotlib.patches import Arc, Ellipse, FancyBboxPatch, Patch, Polygon
from scipy.stats import mannwhitneyu

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import BaseColormaps, BaseColors, BasePalettes
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import label_axes
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence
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

DEFAULT_OUTPUT_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations")
# Filename stem of the composite, which is the manuscript's figure number rather than a
# description of the contents: the artwork ships under the name the submission cites, so
# nothing is renamed between regeneration and submission. The supplements keep descriptive
# names because they are cited as supplementary items, not by number.
COMPOSITE_STEM = "fig5"


RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]
# Every figure is built from the prediction rows a search engine independently confirmed,
# not from the raw confident predictions. The confirming search is ``preds``: each run's own
# de novo peptides over a cRAP background, searched against that run's spectra by
# MSFragger/FragPipe at 1% FDR (``dda_verification.py per-run``).
#
# Read the retained fraction with the search's construction in mind. The database holds the
# predictions and 116 contaminants, so nothing from a real proteome competes for a spectrum,
# and a peptide predicted from a given spectrum is confirmed by that same spectrum. The
# filter therefore removes predictions no search would recover at all; it is not independent
# corroboration, and the surviving count is not a precision estimate. The reversed-decoy
# rate (recorded per run in verification/summary_preds_perrun.csv) is what bounds chance
# matching.
PREDS_SEARCH_DIR = ("verification", "perrun", "preds")
PREDS_PSM_COLUMNS = ["Spectrum File", "Peptide", "Protein"]
# extend_fasta writes appended entries as ">a|{prefix}_{n}|{prefix}_{n}"; a PSM on anything
# else is a contaminant hit and confirms no prediction.
PREDS_PREDICTION_TAG = "a|alphanovo"
# The additions comparison's two arms, both searched per run by the same engine at the same
# FDR: the basis alone (human.faa + contaminant.faa, dda_verification --no-augmented), and the
# same basis with that run's de novo predictions appended. Their difference is what AlphaNovo
# adds over the conventional search a metaproteomics lab would run first.
HUMAN_SEARCH_DIR = ("verification", "perrun", "human")
HUMAN_STANDARD_SEARCH_DIR = ("verification", "perrun", "human_standard")
TREE_RANKS = ["phylum", "genus", "species"]
TAXONOMY_SPECIFICITY_RANKS = ["species", "genus", "family", "order", "class", "phylum", "domain"]
TAXONOMY_SPECIFICITY_LABELS = {rank: f"{rank.capitalize()}-level LCA" for rank in TAXONOMY_SPECIFICITY_RANKS}
TAXONOMY_SPECIFICITY_LABELS["unresolved"] = "Unresolved"
# The figure carries two colour schemes and they are deliberately different KINDS. Taxonomic
# depth is an ordered ladder, so it takes a sequential ramp; clades are named, unordered
# categories, so they take a qualitative palette (TREE_PHYLUM_COLOR_INDICES). Their hue
# families are held disjoint -- the ramp runs purple through magenta to pale pink, every clade
# is navy, green, gold, blue or teal -- because a reader who has learnt that dark blue means
# Firmicutes A must not meet the same dark blue meaning "resolved to species" one panel away.
# Grey belongs to neither scheme and means the same thing in both: the category with no name
# (an unresolved lineage here, a pooled tail in the tree).
#
# RdPu is reversed so the deepest rank is darkest, and clipped off both ends: its palest tint
# is indistinguishable from the white wedge edges and its darkest is near-black at print size.
TAXONOMY_SPECIFICITY_CMAP = "RdPu_r"
TAXONOMY_SPECIFICITY_CLIP = (0.05, 0.82)
# Radial taxonomy tree: the microbial LCA tree drawn outward from a central hub, one ring
# per rank. Each parent keeps its top-N children and pools the rest into one sibling, so a
# parent's drawn children sum to the parent.
TREE_CAPS = {"phylum": 5, "genus": 4, "species": 3}
# Below the phylum ring a named child must also hold this share of its parent. Without a
# floor, taxa carrying a handful of rows claim a full angular slot and a rim label.
TREE_MIN_PARENT_SHARE = 0.02
# Ring radius per rank, in axis units with rmax = 1. ``root`` is also the hub disc radius:
# branches start at the disc edge so the disc reads as the root and can hold the LCA-depth
# text. The remaining radius is split between the leaf bar track and the rim labels, whose
# longest binomial needs roughly a quarter of the radius.
TREE_RING_RADII = {"root": 0.175, "phylum": 0.255, "genus": 0.46, "species": 0.615}
TREE_BAR_BASE = 0.635
TREE_BAR_SPAN = 0.115
TREE_BAR_WIDTH_FRACTION = 0.68
TREE_LABEL_RADIUS = 0.765
TREE_NODE_MARKER_PT = {"phylum": 2.4, "genus": 1.3}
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
# Wedge left empty at 12 o'clock, carrying the rank names instead of branches.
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
# Qualitative-palette indices chosen for separation at the branch line weight; the light
# olive and pink entries of that palette wash out at fractions of a point. The hue family is
# constrained by TAXONOMY_SPECIFICITY_CMAP; see the note there.
TREE_PHYLUM_COLOR_INDICES = [0, 1, 7, 3, 6]
TREE_POOLED_FILL = to_hex(BaseColors.get("grey", lighten=-0.55))
TREE_POOLED_TEXT = to_hex(BaseColors.get("grey", lighten=-1.9))
TREE_INK = to_hex(BaseColors.get("black"))
# Composite overview: two columns of the same height over one key strip. The left column stacks
# the design schematic, the reproducibility violin and the LCA donut; the tree takes the right
# column; the strip beneath both carries the tree's two keys and the source funnel.
#
# The keys are at the foot of the tree because that is where they belong, and the strip is what
# buys the room. A disc inscribed in its own column has no corner big enough for them: solving
# the corner geometry against rim labels that start at 0.685 of the radius, the bottom-right
# corner clears a block of about 33 by 6 mm, which fits the funnel and nothing else. The other
# three corners are worse.
#
# The canvas height is SOLVED, not chosen. A disc inscribed in a column takes the smaller of
# that column's two dimensions, so a canvas shorter than the column is wide leaves the unused
# millimetres as blank page beside the circle -- 113 mm left 11 mm of the tree column dead and
# charged the shortfall to the violin. Setting the height so the disc becomes width-bound
# spends those millimetres twice over: the disc grows to the full column width, and the left
# column gets the same 11 mm for panels b and c.
# Every panel carries one line of title at body size, so each slot reserves a band for it. One
# 5 pt line sets in a 2.4 mm ascender-to-descender box; 3.6 mm leaves the panel below it a
# millimetre of air without opening a gap the eye reads as a break.
OVERVIEW_TITLE_MM = 3.6
OVERVIEW_TREE_X = 0.405
OVERVIEW_TREE_W = 0.585
# Once the disc is width-bound the strip is FREE: a taller strip grows the canvas instead of
# shrinking the circle, and hands the left column the same millimetres. This is the opposite
# of the first full-width strip, which grew the canvas AND squeezed the panels; the difference
# is that the disc no longer has height to lose. So the strip is sized to its job rather than
# shaved: it has to clear the 11.5 mm two-column legend AND the rim labels, which overrun the
# axes box by 2.26 mm on the disc's centre line (measured; see the six o'clock note below).
OVERVIEW_STRIP_MM = 14.5
# The tree's title band comes out of the canvas too, for the same reason as the strip: taking it
# out of the tree box instead would make the disc height-bound again and shrink it by the very
# millimetres the solved height just bought.
OVERVIEW_HEIGHT_MM = OVERVIEW_TREE_W * DOUBLE_COLUMN_MM + OVERVIEW_STRIP_MM + OVERVIEW_TITLE_MM
OVERVIEW_STRIP_FRACTION = OVERVIEW_STRIP_MM / OVERVIEW_HEIGHT_MM
OVERVIEW_TREE_BOX = (
    OVERVIEW_TREE_X,
    OVERVIEW_STRIP_FRACTION,
    OVERVIEW_TREE_W,
    1.0 - OVERVIEW_STRIP_FRACTION - OVERVIEW_TITLE_MM / OVERVIEW_HEIGHT_MM,
)
# The strip runs under the TREE column only, and the source funnel takes the disc's top-left
# corner instead: at 22 by 6 mm it is the one block a corner can hold. The left column
# therefore keeps the full canvas height and nothing is left dead beneath it.
#
# The phylum legend sits at the strip's right, where the reader leaves the circle. The bar key
# cannot join it there: `_tree_label_scale` sizes the disc so the WIDEST rim label ends inside
# the axes, and the polar box is square, so a near-vertical label at six o'clock of the same
# length overruns the radius by a few percent and dips into the strip on the centre line. The
# key therefore sits in the strip, in the gap row c leaves: right of row c, which now reaches
# 0.519, and left of the phylum legend at 0.77. Its top stays under 10.7 mm, which is how far
# down the six o'clock rim labels reach.
#
# The disc's top-right corner was tried and is clean on this cohort, but the corner is inside
# the tree's own box: on the long-name fixture a rim label reaches it. A corner of a circle's
# bounding box is only empty for the names you happen to have.
#
# Two legend columns leave enough room for the bar key between the legend and row c;
# adding another column widens the legend into the key.
OVERVIEW_FUNNEL_ANCHOR = (OVERVIEW_TREE_X + 0.006, 0.966)
OVERVIEW_LEGEND_ANCHOR = (0.994, 0.006)
OVERVIEW_LEGEND_NCOL = 2
OVERVIEW_KEY_BOX = (0.700, 0.974, 0.294, 0.024)
# The three panels tile the WHOLE canvas height. The tree column spends 11.5 mm of its own on
# the key strip, so the two columns still start and end on the same lines; the tree's share of
# that height is just split between its disc and its keys.
#
# Only ONE of the three heights is a free choice, and the donut is not it: it is an equal-aspect
# drawing, so once the column width is fixed its height follows from the wedge axis limits and
# choosing it separately just buys an empty band. It is derived in `_overview_slots`.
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
    # Row b holds two panels, so each title must end inside its own half: the yield title
    # before the violin's letter at the split, the violin's before the tree disc's rim.
    "yield": "AlphaNovo gain over human+cRAP",
    "similarity": "Identification reproducibility",
    # The provenance title sits over a narrow ring and must end before the ladder's letter,
    # which is about 16 characters of body type. Its legend names the four sources underneath.
    "provenance": "PSM provenance",
    # Names the cumulative reading, because that is what the bars are: each is the peptides
    # resolved AT LEAST that deep, so each is a subset of the one above it. Short, because it
    # sits under the tree's bottom-left rim labels, which on long GTDB names reach further
    # down-left than the disc does.
    "specificity": "Taxonomic resolution reached",
    "tree": "Microbial taxonomy of the matched peptides",
}
# Millimetres each panel draws outside its own axes, as (below, above). This comes out of that
# panel's own slot, so the slots still tile and its neighbours stay clear of it. Every panel
# pays its title out of the band above. Row b's two panels share one band shape so their axes
# start and end on the same lines: below, one line of tick labels plus the yield panel's group
# captions; above, the title plus the line each writes over its top spine (the violin's
# significance key, the yield panel's segment key). Measured at the composite's type size.
OVERVIEW_LABEL_BAND_MM = {
    "schematic": (0.0, OVERVIEW_TITLE_MM),
    "yield": (6.0, 3.4 + OVERVIEW_TITLE_MM),
    "similarity": (6.0, 3.4 + OVERVIEW_TITLE_MM),
    "specificity": (0.0, OVERVIEW_TITLE_MM),
}
# Renderer rounding allowed when checking a panel against its slot, in millimetres. A quarter
# of the thinnest stroke the artwork spec permits, so nothing it admits can be seen.
OVERVIEW_SLOT_TOLERANCE_MM = 0.05
# (left, width) per left-column panel. The schematic is inset only far enough to clear the
# panel letter, and each of row b's panels leaves room for its own y-axis furniture inside its
# half. The rows end on the same line, 0.391, which is the gutter before the tree box. Row c
# starts at 0 and runs past that line, under the disc: a circle's bounding box is empty in the
# corners, and that is where the row's width is.
#
# Row b's budget is split IN TWO at OVERVIEW_ROW_B_SPLIT: the yield panel owns the left half
# and the violin the right, equal shares of the same 0.391, so neither panel is the other's
# margin. Each half then pays its own y-label inset out of its own share.
OVERVIEW_ROW_B_SPLIT = 0.1955
OVERVIEW_YIELD_INSET = 0.052
OVERVIEW_SIMILARITY_INSET = 0.055
OVERVIEW_COLUMN_X = {
    "schematic": (0.014, 0.377),
    "yield": (OVERVIEW_YIELD_INSET, OVERVIEW_ROW_B_SPLIT - OVERVIEW_YIELD_INSET),
    "similarity": (
        OVERVIEW_ROW_B_SPLIT + OVERVIEW_SIMILARITY_INSET,
        0.391 - OVERVIEW_ROW_B_SPLIT - OVERVIEW_SIMILARITY_INSET,
    ),
}
# The left column's rows, top down. Explicit because row c's boxes are solved rather than
# listed above, so the column's order can no longer be read off OVERVIEW_COLUMN_X.
OVERVIEW_ROW_ORDER = ("schematic", "similarity", "specificity")
# Row c's widths. The provenance panel is a donut and the specificity panel a ladder, so there
# is no ring to match
# between them any more: each takes a set width, and the pair has to fit the row's budget.
# That budget is NOT a constant here -- see _row_c_limit, which derives it from where the
# disc actually is. A literal was wrong twice, once per geometry change, and each time the
# symptom was a rim label landing inside the ladder on the long-name fixture.
#
# The pair is sized to spend that budget: the donut takes the width its ring rewards most and
# the ladder the rest, and the schematic's height above is what BUYS the budget, because a
# deeper row-c top sits further from the disc's centre and the rim-label circle has curved
# away. The donut's solved label spread must still clear the row's axes height; the slot
# assert refuses the render when a label change spends that slack.
OVERVIEW_PROVENANCE_MM = 48.0
OVERVIEW_DEPTH_MM = 35.0
OVERVIEW_ROW_C_GAP_MM = 3.0
# Row c is the one row wider than the others: it runs into the blank corner under the tree,
# and the circle's left edge at row c's TOP is how far it may go. That bound tightens as the
# row's top rises, which is why the schematic's height above is part of this row's geometry.
#
# The stop is not the circle itself but the tree's own rim labels, which reach further
# down-left than the disc does; _row_c_limit uses the radius the widest rim label reaches, at
# every angle, so it is conservative. Only ink can collide, and the boxes overlapping the
# tree column's left edge is fine -- at the donut's own height the circle has curved away.
OVERVIEW_PROVENANCE_X = 0.000
# Panel letters sit at the top-left of each panel, outside its content: the left column's
# letters go in the margin its axis labels leave, and the tree's in the corner the circle
# cannot reach. Nature sets them bold lowercase, one size up from the body text.
#
# The drop is cap-height clearance, not a margin. A letter is anchored by its top and the top
# slot starts at the canvas edge, so an anchor exactly on the slot top has the renderer shave
# the ascender against the page; the letters occupy margin the panels do not use, so paying it
# out of their own position costs the figure nothing.
OVERVIEW_LETTER_X = 0.004
OVERVIEW_TREE_LETTER_X = OVERVIEW_TREE_X
# Distance from a panel letter's anchor to where its title starts. A bold 6 pt letter plus a
# word space is about 1.8 mm, so a title set any nearer runs into it -- which is exactly what
# the provenance panel does, since its column starts at the page edge and its letter sits in
# the margin.
OVERVIEW_TITLE_INDENT = 0.010
OVERVIEW_LETTER_DROP_MM = 0.4
OVERVIEW_PANEL_LETTER_PT = plot_settings.font_sizes["medium"]
# Design schematic for Figure 1's four arms. Each arm holds every upstream stage fixed and
# replicates from one stage onward, so the branch point walking leftwards down the rows IS
# the design. A pale AlphaNovo-blue band and stronger blue connectors mark the stages that
# vary; the shared prefix stays neutral.
# One word per stage. Two-line headers cost the panel a whole row's worth of height for no
# extra meaning: in a diagram whose columns are icons, "Stool" and "Digest" are unambiguous.
SCHEMATIC_STAGES = ("Donor", "Stool", "Digest", "LC-MS/MS")
# Index of the first stage that varies within each arm, keyed by the arm label the violin
# panel uses. The arms and their order come from SIMILARITY_GROUPS at draw time so the two
# panels can never disagree about which arms Figure 1 shows.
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

# Supplementary species-by-sample panel. Figure 1 pools all 58 runs into one tree, so it cannot
# say whether a clade is carried by every run or by one deep one; this panel is that check.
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
# read at all. It sits a millimetre from the phylum track carrying Figure 1's clade hues, and
# the only place their hues meet is its palest cream against the gold clade -- where lightness
# separates them completely. Clipped off both ends so the smallest count still reads as a value
# rather than as an absent cell, and the largest is not flat black.
SPECIES_BY_SAMPLE_CMAP = "magma_r"
SPECIES_BY_SAMPLE_CLIP = (0.06, 0.94)
SPECIES_ABSENT_FILL = "#FFFFFF"
SPECIES_DEPTH_FILL = to_hex(BaseColors.get("grey", lighten=-0.9))
SPECIES_TAIL_FILL = to_hex(BaseColors.get("grey", lighten=0.35))
# The panel's height is content-driven: a row has to hold one line of 5 pt type, and the margin
# is the depth bar, the arm labels and the key. Widening the cap grows the canvas rather than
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
SPECIES_LEGEND_ANCHOR = (0.006, 0.004)
SPECIES_LEGEND_NCOL = 3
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
SPECIES_DOT_KEY_ANCHOR = (0.560, 0.004)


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


def _peptide_lca(exact_hits: Path, bag_hits: Path | None, lineages: pd.DataFrame) -> pd.DataFrame:
    """Assign each normalized peptide to the LCA lineage of the genomes it hits.

    A rescued peptide enters on the same footing as an exact one, so its genome set has to be
    complete: a truncated set agrees at ranks the full set would not, and that reads as
    better taxonomic resolution rather than as missing data.

    Grouping happens on the NORMALIZED peptide, the key every downstream join uses. The hit
    tables carry raw spellings, so two spellings of one normalized peptide would otherwise
    each get an LCA over half the genome set -- both over-resolved -- and the joins on
    ``norm`` would then duplicate every prediction row that matched both spellings. One row
    per ``norm``, over the union of the spellings' genomes, is the correct reading.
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
    return first.where(resolved).reset_index()


# The source ring's slices, in the order they are drawn. A partition of every confirmed hit,
# so the labels name what a reader would call them rather than the column names: cRAP is the
# contaminant database by its own name, and "unmapped" is the third of the data that matched
# no reference at all -- the quantity the old three-line funnel text never showed. The key
# names match CLASS_COLORS so cli.py's per-sample bars and this ring name the same things.
SOURCE_BREAKDOWN = (
    ("microbial", "Microbial"),
    ("human", "Human"),
    ("unmatched", "Unmatched"),
    ("contaminant", "cRAP"),
)
# Alternating large and small slices separates the smallest categories and reduces label
# displacement. The labels carry the counts, so explicit size order is unnecessary.
#
# Microbial stays first because it is the wedge the rest of the figure is about.
#
# The rotation places the contaminant sliver where its label needs the least displacement.
# Rotation alone cannot separate adjacent slivers; the alternating order does that.
SOURCE_START_ANGLE = 60.0
# This ring may not borrow SOURCE_COLORS because that map overlaps the clade legend. Nor may
# it borrow the depth ramp beside it: two panels sharing a colour say their categories match.
#
# These are named categories, not an ordered ladder, so they take a discrete palette. The
# microbial and unmatched classes use distinct palette hues. Human uses the toolkit red
# because a tint of either palette hue would read as a related category.
#
# cRAP takes a dark neutral instead of another hue because contamination is not a biological
# source. The dark neutral also stays separate from the tree's pooled grey.
#
# The colour tests pin both within-ring separation and separation from every other panel.
SOURCE_RING_IDENTIFIED_INDEX = 4
SOURCE_RING_UNIDENTIFIED_INDEX = 2
SOURCE_RING_CONTAMINANT_GREY = 0.40
SOURCE_RING_COLORS = {
    "microbial": to_hex(BaseColors.get(tuple(BasePalettes.get("qualitative", n=9)[SOURCE_RING_IDENTIFIED_INDEX]))),
    "human": to_hex(BaseColors.get("red")),
    "unmatched": to_hex(BaseColors.get(tuple(BasePalettes.get("qualitative", n=9)[SOURCE_RING_UNIDENTIFIED_INDEX]))),
    "contaminant": to_hex(BaseColors.get("black", lighten=SOURCE_RING_CONTAMINANT_GREY)),
}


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
    """One drawn node of the radial taxonomy tree.

    ``theta`` and ``radius`` are filled in by :func:`_place_tree`; until then they are
    zero and the node carries only its identity, its prediction-row count and its
    children.
    """

    key: str
    name: str
    rank: str
    n_rows: int
    phylum: str | None
    pooled: bool = False
    children: list["TaxonNode"] = field(default_factory=list)
    theta: float = 0.0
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
    """Build the phylum -> genus -> species tree drawn by the radial taxonomy figure.

    Every node's count is prediction rows whose LCA reaches that taxon. Each rank keeps its
    top :data:`TREE_CAPS` children and folds the rest into one pooled sibling, so a parent's
    drawn children sum to the rows that reach the next rank -- not to the parent, because
    lineages that stop at the parent's rank have no child to sit under. That shortfall is
    the resolution the hub text reports. Bar lengths are log10 of prediction rows: counts span
    five orders of magnitude here, so a proportional bar leaves most leaves below the visible
    floor while the pooled sibling takes the whole span. Lengths are therefore not additive.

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
    # No share floor at the phylum ring: the cap already holds it to a handful of branches,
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
    """Ring radii, bar track and label radius, all in axis units with rmax = 1."""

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
    """Assign every node an angle and a ring radius, and return the leaf slot width.

    Leaves take equal angular slots rather than slots proportional to their counts: two
    sectors hold most of the signal, so proportional slots would crush every deep branch
    into an unlabellable sliver. Magnitude is carried by the leaf bars instead. Internal
    nodes sit at the mean angle of their children, which is what makes the branches read
    as a tree.

    Returns
    -------
    float
        The angular width of one leaf slot, in radians.
    """
    leaves = _tree_leaves(root)
    slot = (360.0 - TREE_GAP_DEG) / len(leaves)
    first = 90.0 - TREE_GAP_DEG / 2.0
    for index, leaf in enumerate(leaves):
        leaf.theta = np.deg2rad(first - (index + 0.5) * slot)

    def place(node: TaxonNode) -> None:
        node.radius = geometry.rings[node.rank]
        if node.children:
            for child in node.children:
                place(child)
            node.theta = float(np.mean([child.theta for child in node.children]))

    place(root)
    return np.deg2rad(slot)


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
    """Map each named phylum to its branch colour, in descending-count order."""
    palette = BasePalettes.get("qualitative", n=max(TREE_PHYLUM_COLOR_INDICES) + 1)
    named = [node.name for node in root.children if not node.pooled]
    return {
        phylum: to_hex(palette[TREE_PHYLUM_COLOR_INDICES[index % len(TREE_PHYLUM_COLOR_INDICES)]])
        for index, phylum in enumerate(named)
    }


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


def _draw_tree_branches(ax: mpl.axes.Axes, root: TaxonNode, color_of: Callable[[TaxonNode], str]) -> None:
    """Stroke every parent-child link as a radial spoke plus an arc across the children.

    The hub gets no arc: a near-complete circle at the innermost ring would read as a
    ring rather than as the root the branches radiate from.
    """
    segments: list[list[tuple[float, float]]] = []
    colors: list[str] = []
    for node in _walk_tree(root):
        if not node.children:
            continue
        for child in node.children:
            segments.append([(child.theta, node.radius), (child.theta, child.radius)])
            colors.append(color_of(child))
        if node.rank != "root":
            thetas = np.linspace(
                min(child.theta for child in node.children), max(child.theta for child in node.children), 160
            )
            segments.append(list(zip(thetas, np.full_like(thetas, node.radius), strict=True)))
            colors.append(color_of(node))
    ax.add_collection(
        LineCollection(
            segments,
            colors=colors,
            linewidths=plot_settings.linewidths["large"],
            capstyle="round",
            zorder=2,
        )
    )
    for node in _walk_tree(root):
        if node.rank in ("phylum", "genus"):
            ax.plot(
                [node.theta],
                [node.radius],
                "o",
                markersize=TREE_NODE_MARKER_PT[node.rank],
                color=color_of(node),
                markeredgecolor="none",
                zorder=4,
            )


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
    """Name each ring in the 12 o'clock wedge, which carries no branches."""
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
    """Mask the branch convergence with the root disc and report the LCA depth inside it.

    The disc is sized to the text, not the other way round. Its type is already at the
    artwork floor, so a block that does not fit cannot shrink. The header is the widest
    line and sits where the circle has the least room; the nominal ring alone lets it
    cross the disc outline.

    Growing the disc is free: branches stop at the phylum ring, so the annulus between the
    two is blank. The assert is there because that is what the disc must not eat.
    """
    text = f"{_fmt(n_microbial)} microbial PSMs\n" + "\n".join(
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
    """Draw the radial taxonomy tree into a polar axes, sized to fill it.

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
    colors = _tree_phylum_colors(root)
    max_rows = max(leaf.n_rows for leaf in leaves)

    def color_of(node: TaxonNode) -> str:
        return TREE_POOLED_FILL if node.pooled or node.phylum is None else colors[node.phylum]

    ax.set_rlim(0, 1.0)
    ax.set_axis_off()
    scale = _tree_label_scale(ax, leaves, label_pt)
    for _ in range(TREE_FIT_PASSES):
        ax.clear()
        ax.set_rlim(0, 1.0)
        ax.set_axis_off()
        geometry = _tree_geometry(scale)
        slot = _place_tree(root, geometry)
        _draw_tree_branches(ax, root, color_of)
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


def _tree_phylum_legend(  # noqa: PLR0913
    fig: mpl.figure.Figure,
    root: TaxonNode,
    anchor: tuple[float, float],
    label_pt: float,
    loc: str = "lower left",
    ncol: int = 1,
) -> None:
    """Name the phylum branches by colour; there is no radial room for inline labels.

    ``ncol`` trades width for height. Once the tree's circle spans the full canvas height its
    corners are too small to hold this legend, so the composite parks it in the left column
    where a wide, short block fits and a tall one does not.
    """
    colors = _tree_phylum_colors(root)
    handles = [
        Patch(facecolor=colors[node.name], edgecolor="none", label=f"{_display_taxon(node.name)}  {_fmt(node.n_rows)}")
        for node in root.children
        if not node.pooled
    ]
    handles.append(Patch(facecolor=TREE_POOLED_FILL, edgecolor="none", label="pooled remainder"))
    fig.legend(
        handles=handles,
        loc=loc,
        bbox_to_anchor=anchor,
        frameon=False,
        fontsize=label_pt,
        handlelength=1.1,
        handleheight=0.8,
        labelspacing=0.4,
        ncol=ncol,
        columnspacing=1.0,
        title="Phylum (PSMs)",
        title_fontsize=label_pt,
        alignment="left",
    )


def _source_funnel(pm: pd.DataFrame) -> dict[str, int]:
    """Count confident prediction hits per source category, plus the mapped subtotal.

    The categories are a PARTITION, assigned by precedence rather than by the overlapping
    boolean columns: a peptide can match a human protein and a cRAP entry at once, and counting
    it twice would make the shares sum past the total.

    Order: microbial, then cRAP, then human. Microbial first because it is the claim the figure
    is about. cRAP before human is the proteomics convention: a contaminant database flags a
    hit as contamination whatever organism the protein belongs to. Contaminant hits can also
    match human proteins, so scoring human first would absorb them into the human slice.
    The precedence preserves that label even when the contaminant share is small.

    There is no virus slice. The reference is UHGP/GTDB plus the human proteome plus cRAP, so
    the search has nothing viral to match and an empty slice would assert a negative it never
    tested.
    """
    microbial = pm["microbial"]
    contaminant = pm["contaminant"] & ~microbial
    human = pm["human"] & ~microbial & ~contaminant
    counts = {
        "microbial": int(microbial.sum()),
        "human": int(human.sum()),
        "contaminant": int(contaminant.sum()),
    }
    counts["unmatched"] = len(pm) - sum(counts.values())
    return {"rows": len(pm), "mapped": len(pm) - counts["unmatched"], **counts}


def _share(count: int, total: int) -> str:
    """Format a share so a slice under 1% still reports a number rather than "0%".

    cRAP is 0.02% of confirmed hits. Rounded to whole percent that prints as 0%, which reads as
    "none" when the honest statement is "716, which is almost none".

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figures import _share
    >>> _share(2699353, 4255981), _share(716, 4255981)
    ('63%', '0.017%')
    """
    percent = 100.0 * count / total
    return f"{percent:.0f}%" if percent >= 1.0 else f"{percent:.2g}%"


def _tree_source_funnel_text(  # noqa: PLR0913
    fig: mpl.figure.Figure,
    funnel: dict[str, int],
    anchor: tuple[float, float],
    label_pt: float,
    ha: str = "right",
    va: str = "bottom",
) -> None:
    """State the pooled prediction -> reference -> microbial counts the tree starts from.

    ``ha``/``va`` name the corner it hangs from. It is the narrowest of the tree's three text
    blocks, which is why it gets a corner of the disc's bounding box while the two keys take
    the furniture strip: solving the rim-label geometry leaves a corner clearing only a few
    lines of body type, and the keys are wider than that.
    """
    mapped_share = 100.0 * funnel["mapped"] / funnel["rows"]
    microbial_share = 100.0 * funnel["microbial"] / funnel["mapped"]
    fig.text(
        anchor[0],
        anchor[1],
        f"{_fmt(funnel['rows'])} PSMs\n"
        f"{_fmt(funnel['mapped'])} mapped ({mapped_share:.0f}%)\n"
        f"{_fmt(funnel['microbial'])} microbial ({microbial_share:.0f}%)",
        ha=ha,
        va=va,
        multialignment=ha,
        fontsize=label_pt,
        color=TREE_POOLED_TEXT,
        linespacing=1.35,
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
# Arms dropped everywhere: every figure, the run counts, and the taxonomy inputs.
#
# The differential-centrifugation series is a fractionation experiment, not a stool sample in
# its own right.
#
# The one-piece "finest cut" series subsamples a single stool specimen rather than taking
# independent stool samples, so it measures within-specimen heterogeneity while the four
# retained arms form a hierarchy of between-sample variance. Measured on the 2026-07-03
# predictions its within-arm Jaccard is statistically indistinguishable from intra-individual
# (measured on run means; two-sided Mann-Whitney), so pooling it into that arm
# would silently merge two different variance sources, and reporting it beside them invites the
# reader to compare a within-specimen spread against between-specimen ones. It is also a
# different instrument and batch (Qx7, January) from intra-individual (QX4, May).
#
# EXPERIMENT_GROUPS order is the figure arm order (inter-individual last).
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


def _confirmed_pairs(search_root: Path) -> set[tuple[str, str]]:
    """Load the ``(sample, peptide)`` pairs the per-run ``preds`` searches confirmed.

    The sample comes from each PSM's own spectrum file rather than from the directory it was
    found in, so a mis-filed manifest cannot silently credit one run's spectra to another.
    """
    tables = sorted(search_root.glob("*/stool/psm.tsv"))
    assert tables, f"no per-run preds psm.tsv under {search_root}; run dda_verification per-run first"
    pairs: set[tuple[str, str]] = set()
    for table in tables:
        for chunk in pd.read_csv(table, sep="\t", usecols=PREDS_PSM_COLUMNS, chunksize=500_000, dtype=str):
            hits = chunk[chunk["Protein"].fillna("").str.startswith(PREDS_PREDICTION_TAG)]
            samples = (
                hits["Spectrum File"]
                .str.replace(r"^interact-", "", regex=True)
                .str.replace(r"\.pep\.xml$", "", regex=True)
            )
            pairs.update(zip(samples, hits["Peptide"], strict=True))
    logger.info(f"{len(tables)} per-run searches confirmed {len(pairs):,} (sample, peptide) pairs")
    return pairs


def _restrict_to_confirmed(pm: pd.DataFrame, search_root: Path) -> pd.DataFrame:
    """Keep only prediction rows whose peptide the run's own search confirmed.

    Peptides shorter than the prediction table's floor are absent here by construction: the
    search space was built with a score threshold but no length floor, so it contains short
    peptides this frame never carried. The join is therefore one-directional -- it can only
    remove rows, never introduce them.

    Every analysed run must have been searched. A run whose search is missing contributes no
    confirmed pair, so it does not fail here: it silently loses every row and leaves the
    figures describing a smaller cohort than their run count claims.
    """
    pairs = _confirmed_pairs(search_root)
    analysed = set(pm["sample"].unique())
    searched = {sample for sample, _ in pairs}
    unsearched = sorted(analysed - searched)
    assert not unsearched, f"{len(unsearched)} analysed runs have no confirmed PSM under {search_root}: {unsearched}"
    keep = pd.Series(list(zip(pm["sample"], pm["norm"], strict=True)), index=pm.index).isin(pairs)
    kept = pm.loc[keep]
    assert not kept.empty, f"no prediction row survived confirmation against {search_root}"
    logger.info(
        f"search confirmation kept {len(kept):,} of {len(pm):,} prediction rows "
        f"({len(kept) / len(pm):.1%}) and {kept['norm'].nunique():,} of {pm['norm'].nunique():,} peptides "
        f"({kept['norm'].nunique() / pm['norm'].nunique():.1%}) over {len(searched & analysed)} searched runs"
    )
    return kept.copy()


def _set_jaccard(left: set[str], right: set[str]) -> float:
    """Return Jaccard similarity between two peptide sets."""
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def _run_mean_jaccards(group_similarity: pd.DataFrame) -> np.ndarray:
    """Return each run's mean pairwise Jaccard to the other runs in its arm.

    Parameters
    ----------
    group_similarity : pd.DataFrame
        Within-arm pairwise Jaccard rows with ``sample_a``, ``sample_b`` and ``jaccard``
        columns.

    Returns
    -------
    np.ndarray
        One mean pairwise Jaccard per run, ordered by sorted run name.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.figures import _run_mean_jaccards
    >>> similarity = pd.DataFrame(
    ...     {"sample_a": ["A", "A", "B"], "sample_b": ["B", "C", "C"], "jaccard": [0.2, 0.4, 0.6]}
    ... )
    >>> _run_mean_jaccards(similarity)
    array([0.3, 0.4, 0.5])
    """
    samples = sorted(set(group_similarity["sample_a"]) | set(group_similarity["sample_b"]))
    matrix = pd.DataFrame(np.nan, index=samples, columns=samples)
    for row in group_similarity.itertuples(index=False):
        matrix.loc[row.sample_a, row.sample_b] = row.jaccard
        matrix.loc[row.sample_b, row.sample_a] = row.jaccard
    return matrix.mean(axis=1).to_numpy()


def _holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Return Holm-adjusted p-values in their original order."""
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def _source_similarity_statistics(similarity: pd.DataFrame) -> pd.DataFrame:
    """Test whether each arm is less self-similar than the technical replicates.

    The run-level unit is each run's mean pairwise Jaccard to the other runs in its arm.
    Every comparison arm is contrasted with the technical-replicate arm using a one-sided
    Mann-Whitney U test (the arm is less self-similar), and the raw p-values are
    Holm-adjusted across arms. The test is deterministic, so no random seed is needed.

    Parameters
    ----------
    similarity : pd.DataFrame
        Within-arm pairwise Jaccard rows with a ``group`` label and ``sample_a``,
        ``sample_b`` and ``jaccard`` columns.

    Returns
    -------
    pd.DataFrame
        One row per comparison arm with the run counts, mean Jaccards, U-statistic, and
        raw and Holm-adjusted one-sided p-values.
    """
    technical_group = "Technical replicates"
    comparison_groups = [label for _, label in SIMILARITY_GROUPS if label != technical_group]
    required_groups = [technical_group, *comparison_groups]
    missing = [group for group in required_groups if group not in set(similarity["group"])]
    if missing:
        raise ValueError(f"similarity table is missing required group(s): {', '.join(missing)}")

    technical_values = _run_mean_jaccards(similarity.loc[similarity["group"] == technical_group])
    technical_mean = float(technical_values.mean())
    rows: list[dict[str, object]] = []
    for group in comparison_groups:
        group_values = _run_mean_jaccards(similarity.loc[similarity["group"] == group])
        group_mean = float(group_values.mean())
        test = mannwhitneyu(group_values, technical_values, alternative="less")
        rows.append(
            {
                "contrast": f"{group} vs technical",
                "group": group,
                "technical_group": technical_group,
                "alternative": "group < technical",
                "n_group": len(group_values),
                "n_technical": len(technical_values),
                "mean_jaccard_group": group_mean,
                "mean_jaccard_technical": technical_mean,
                "difference": group_mean - technical_mean,
                "u_statistic": float(test.statistic),
                "p_raw": float(test.pvalue),
            }
        )

    result = pd.DataFrame(rows)
    result["p_holm"] = _holm_adjust(result["p_raw"].to_numpy())
    return result


def _source_similarity_rows(pm: pd.DataFrame) -> pd.DataFrame:
    """Calculate within-arm Jaccard similarity of search-confirmed peptide sets."""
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
                    "metric": "All search-confirmed peptides",
                    "jaccard": _set_jaccard(all_peptides[sample_a], all_peptides[sample_b]),
                }
            )
    return pd.DataFrame(rows)


# One short tick per arm, because the violin now shares its row with the search-yield panel
# and owns a fraction of its axes width: at the drawn tick pitch the wrapped full names
# collide. The schematic spells the same arms out in the same order, so the ticks only have
# to index into it.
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
SIMILARITY_STAR_LEVELS = ((0.001, "***"), (0.01, "**"), (0.05, "*"))
# Axes fraction for the star row: above the highest whisker, below the axes top.
SIMILARITY_STAR_Y = 0.93


def _significance_stars(p_value: float) -> str:
    """Return the conventional star code for a Holm-adjusted p-value.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figures import _significance_stars
    >>> _significance_stars(2e-6), _significance_stars(0.03), _significance_stars(0.4)
    ('***', '*', 'ns')
    """
    for threshold, stars in SIMILARITY_STAR_LEVELS:
        if p_value < threshold:
            return stars
    return "ns"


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


def _draw_source_similarity(
    ax: mpl.axes.Axes,
    similarity: pd.DataFrame,
    statistics: pd.DataFrame,
) -> None:
    """Draw the within-arm confident-peptide Jaccard violins into ``ax``."""
    group_order = [label for _, label in SIMILARITY_GROUPS]
    data = similarity.loc[similarity["metric"] == "All search-confirmed peptides"]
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
    stars_by_group = {row["group"]: _significance_stars(float(row["p_holm"])) for _, row in statistics.iterrows()}
    for index, group in enumerate(group_order):
        if group not in stars_by_group:
            continue
        ax.text(
            index,
            SIMILARITY_STAR_Y,
            stars_by_group[group],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=plot_settings.axes["tick_size"],
        )
    ax.text(
        1,
        1.015,
        "vs Tech.: * <.05  ** <.01  *** <.001",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=plot_settings.font_sizes["small"],
    )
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


# Search-yield panel (b): what appending AlphaNovo predictions adds to the conventional
# human+cRAP search. Encoding ported from the benchmarking figure's search-hits panel: the
# before arm is one flat bar, the after arm stacks the AlphaNovo increment ON TOP of the
# basis hits, so the increment is readable as a bar segment rather than as a difference the
# reader has to compute. PSMs and peptide classes differ by an order of magnitude, so the
# class bars are rescaled into the PSM axis and carry their own printed totals instead of a
# second axis; a shared scale would flatten one group into unreadability.
#
# The AlphaNovo segment takes the model's registry colour so it means AlphaNovo here and in
# every benchmark figure; the basis segment is a dark grey no other panel uses for a named
# category -- grey in this figure means "not the thing being measured".
YIELD_ALPHANOVO_FILL = to_hex(BASELINE_COLORS["AlphaNovo"])
YIELD_BASIS_FILL = to_hex(BaseColors.get("grey", lighten=-0.9))
YIELD_BAR_WIDTH = 0.52
YIELD_PSM_X = (0.0, 1.0)
YIELD_CLASS_X = (2.05, 3.05)
YIELD_XLIM = (-0.45, 3.5)
# Tallest total sits at this share of the axes, leaving headroom for its own label.
YIELD_HEADROOM = 0.78
# Axes-fraction y of the group captions, one line under the tick labels.
YIELD_GROUP_CAPTION_Y = -0.115
YIELD_TICKS = ("No AN", "With AN")
YIELD_GROUP_CAPTIONS = ("PSMs", "Peptide classes")
YIELD_LEGEND_LABELS = ("human+cRAP", "AlphaNovo")


@dataclass(frozen=True)
class SearchYield:
    """Pooled per-run search yield of the additions comparison.

    ``standard`` is the basis-only search (human.faa + contaminant.faa, no de novo peptide in
    the database); ``augmented`` is the same basis with each run's own predictions appended.
    ``*_psms`` are non-decoy PSM rows summed over runs. ``*_classes`` are mass-equivalence
    classes of the distinct confirmed peptides pooled over runs, so an AlphaNovo peptide the
    basis already explains at the same nominal mass is never counted as an addition;
    ``augmented_prediction_classes`` is the prediction-only set difference against the
    augmented basis classes.
    """

    standard_psms: int
    augmented_basis_psms: int
    augmented_prediction_psms: int
    standard_classes: int
    augmented_basis_classes: int
    augmented_prediction_classes: int


def _arm_psm_provenance(search_root: Path, analysed: set[str]) -> tuple[pd.DataFrame, set[str], set[str]]:
    """Stream one search arm's per-run PSM tables into provenance counts and peptide sets.

    The sample comes from each PSM's own spectrum file rather than from the directory it was
    found in, the same guard the confirmation filter uses. The searched runs must equal the
    analysed runs exactly: a missing run would silently shrink the comparison's cohort, and an
    extra one means a stale search directory is leaking into the figure.
    """
    tables = sorted(search_root.glob("*/stool/psm.tsv"))
    assert tables, f"no per-run psm.tsv under {search_root}; run dda_verification per-run first"
    counts: dict[str, dict[str, int]] = {}
    basis_peptides: set[str] = set()
    prediction_peptides: set[str] = set()
    for table in tables:
        for chunk in pd.read_csv(table, sep="\t", usecols=PREDS_PSM_COLUMNS, chunksize=500_000, dtype=str):
            protein = chunk["Protein"].fillna("")
            is_decoy = protein.str.startswith("rev_")
            is_prediction = protein.str.startswith(PREDS_PREDICTION_TAG)
            samples = (
                chunk["Spectrum File"]
                .str.replace(r"^interact-", "", regex=True)
                .str.replace(r"\.pep\.xml$", "", regex=True)
            )
            frame = pd.DataFrame({"sample": samples, "decoy": is_decoy, "prediction": is_prediction})
            for sample, group in frame.groupby("sample"):
                row = counts.setdefault(str(sample), {"basis_psms": 0, "prediction_psms": 0, "decoy_psms": 0})
                row["decoy_psms"] += int(group["decoy"].sum())
                row["prediction_psms"] += int((group["prediction"] & ~group["decoy"]).sum())
                row["basis_psms"] += int((~group["prediction"] & ~group["decoy"]).sum())
            kept = chunk.loc[~is_decoy]
            peptides = kept["Peptide"].dropna().map(normalize_peptide_sequence)
            prediction_peptides.update(peptides[is_prediction.loc[kept.index]])
            basis_peptides.update(peptides[~is_prediction.loc[kept.index]])
    searched = set(counts)
    assert searched == analysed, (
        f"{search_root} searches disagree with the analysed cohort: "
        f"missing {sorted(analysed - searched)}, extra {sorted(searched - analysed)}"
    )
    table_out = pd.DataFrame.from_dict(counts, orient="index").rename_axis("sample").reset_index()
    return table_out.sort_values("sample").reset_index(drop=True), basis_peptides, prediction_peptides


def _mass_equivalence_class_ids(sequences: set[str]) -> dict[str, int]:
    """Union-find the peptides into mass-equivalence classes over single swaps.

    Two peptides land in one class when one is a single mass-equivalent substitution of the
    other (N <-> GG and kin, I/L already normalized away), transitively. Counting classes
    instead of strings keeps an isobaric re-spelling of a basis peptide from being sold as an
    AlphaNovo addition.
    """
    normalized = sorted(sequences)
    assert normalized, "cannot class an empty peptide set"
    index_of = {sequence: index for index, sequence in enumerate(normalized)}
    parents = list(range(len(normalized)))
    sizes = [1] * len(normalized)

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    table = build_swap_table()
    for index, sequence in enumerate(normalized):
        for variant in generate_variants(sequence, table):
            other = index_of.get(variant)
            if other is None or other <= index:
                continue
            left, right = root(index), root(other)
            if left == right:
                continue
            if sizes[left] < sizes[right]:
                left, right = right, left
            parents[right] = left
            sizes[left] += sizes[right]
    return {sequence: root(index) for sequence, index in index_of.items()}


def _search_yield(output_root: Path, analysed: set[str]) -> tuple[SearchYield, pd.DataFrame]:
    """Load both additions arms and pool them into the yield panel's six counts.

    Returns the pooled counts and the per-run PSM provenance table behind them, one row per
    run with both arms' splits, which is what the summary CSV records.
    """
    standard, standard_basis, standard_predictions = _arm_psm_provenance(
        output_root.joinpath(*HUMAN_STANDARD_SEARCH_DIR), analysed
    )
    assert int(standard["prediction_psms"].sum()) == 0, (
        "the basis-only search space holds no prediction, so a prediction PSM there is a wiring bug"
    )
    assert not standard_predictions
    augmented, augmented_basis, augmented_predictions = _arm_psm_provenance(
        output_root.joinpath(*HUMAN_SEARCH_DIR), analysed
    )
    assert augmented_predictions, "the augmented search confirmed no prediction at all"

    classes = _mass_equivalence_class_ids(standard_basis | augmented_basis | augmented_predictions)
    standard_classes = {classes[peptide] for peptide in standard_basis}
    basis_classes = {classes[peptide] for peptide in augmented_basis}
    prediction_classes = {classes[peptide] for peptide in augmented_predictions}
    prediction_only = prediction_classes - basis_classes
    assert len(basis_classes) + len(prediction_only) == len(basis_classes | prediction_classes), (
        "augmented class provenance does not reconcile"
    )

    per_run = standard.merge(augmented, on="sample", suffixes=("_standard", "_augmented"), validate="1:1")
    pooled = SearchYield(
        standard_psms=int(standard["basis_psms"].sum()),
        augmented_basis_psms=int(augmented["basis_psms"].sum()),
        augmented_prediction_psms=int(augmented["prediction_psms"].sum()),
        standard_classes=len(standard_classes),
        augmented_basis_classes=len(basis_classes),
        augmented_prediction_classes=len(prediction_only),
    )
    logger.info(
        f"search yield over {len(analysed)} runs: PSMs {pooled.standard_psms:,} -> "
        f"{pooled.augmented_basis_psms:,}+{pooled.augmented_prediction_psms:,}, classes "
        f"{pooled.standard_classes:,} -> {pooled.augmented_basis_classes:,}+{pooled.augmented_prediction_classes:,}"
    )
    return pooled, per_run


def _compact_count(value: float, _position: float | None = None) -> str:
    """Format a count for a tick or bar label: 27519 -> '27.5k', 2500000 -> '2.5M'.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figures import _compact_count
    >>> _compact_count(27519), _compact_count(2500000), _compact_count(950)
    ('27.5k', '2.5M', '950')
    """
    if value >= 1e6:
        return f"{value / 1e6:.3g}M"
    if value >= 1e3:
        return f"{value / 1e3:.3g}k"
    return f"{value:g}"


def _draw_yield_bar(  # noqa: PLR0913
    ax: mpl.axes.Axes,
    x: float,
    basis: float,
    increment: float,
    scale: float,
    total: int,
) -> None:
    """One yield bar: the basis segment, the AlphaNovo increment on top, and its total."""
    assert basis > 0, "a search arm with no basis hit at all is a broken input, not a zero bar"
    assert increment >= 0
    ax.bar(x, basis * scale, width=YIELD_BAR_WIDTH, color=YIELD_BASIS_FILL, zorder=2)
    if increment:
        ax.bar(
            x,
            increment * scale,
            bottom=basis * scale,
            width=YIELD_BAR_WIDTH,
            color=YIELD_ALPHANOVO_FILL,
            zorder=2,
        )
    ax.text(
        x,
        (basis + increment) * scale,
        _compact_count(total),
        ha="center",
        va="bottom",
        fontsize=plot_settings.font_sizes["small"],
    )


def _draw_search_yield(ax: mpl.axes.Axes, yield_counts: SearchYield) -> None:
    """Draw the additions comparison: basis-only vs prediction-augmented, PSMs and classes."""
    psm_totals = (
        yield_counts.standard_psms,
        yield_counts.augmented_basis_psms + yield_counts.augmented_prediction_psms,
    )
    class_totals = (
        yield_counts.standard_classes,
        yield_counts.augmented_basis_classes + yield_counts.augmented_prediction_classes,
    )
    psm_limit = max(psm_totals) / YIELD_HEADROOM
    class_scale = psm_limit * YIELD_HEADROOM / max(class_totals)
    _draw_yield_bar(ax, YIELD_PSM_X[0], yield_counts.standard_psms, 0, 1.0, psm_totals[0])
    _draw_yield_bar(
        ax,
        YIELD_PSM_X[1],
        yield_counts.augmented_basis_psms,
        yield_counts.augmented_prediction_psms,
        1.0,
        psm_totals[1],
    )
    _draw_yield_bar(ax, YIELD_CLASS_X[0], yield_counts.standard_classes, 0, class_scale, class_totals[0])
    _draw_yield_bar(
        ax,
        YIELD_CLASS_X[1],
        yield_counts.augmented_basis_classes,
        yield_counts.augmented_prediction_classes,
        class_scale,
        class_totals[1],
    )
    ax.set_xlim(*YIELD_XLIM)
    ax.set_ylim(0, psm_limit)
    ax.set_xticks([*YIELD_PSM_X, *YIELD_CLASS_X], YIELD_TICKS * 2)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=3, integer=True))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_compact_count))
    label_axes(ax, xlabel="", ylabel="PSMs")
    for caption, pair in zip(YIELD_GROUP_CAPTIONS, (YIELD_PSM_X, YIELD_CLASS_X), strict=True):
        ax.text(
            sum(pair) / 2.0,
            YIELD_GROUP_CAPTION_Y,
            caption,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=plot_settings.font_sizes["small"],
        )
    ax.legend(
        handles=[
            Patch(facecolor=YIELD_BASIS_FILL, label=YIELD_LEGEND_LABELS[0]),
            Patch(facecolor=YIELD_ALPHANOVO_FILL, label=YIELD_LEGEND_LABELS[1]),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncols=2,
        frameon=False,
        borderpad=0,
        borderaxespad=0,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=0.8,
        fontsize=plot_settings.font_sizes["small"],
    )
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
    """The provenance ring's wedges, shaped like the depth donut's were so both use one label machinery.

    Counts run to millions here where the depth summary's run to tens of thousands, so they are
    abbreviated; and cRAP is 0.02%, so its share needs two significant figures rather than
    the one decimal that would print it as 0.0%.
    """
    counts = [funnel[key] for key, _ in SOURCE_BREAKDOWN]
    total = sum(counts)
    return pd.DataFrame(
        {
            "deepest_lca_rank": [key for key, _ in SOURCE_BREAKDOWN],
            "n_peptides": counts,
            "percent": [100.0 * count / total for count in counts],
            "display": [label for _, label in SOURCE_BREAKDOWN],
            "count_text": [_fmt(count) for count in counts],
            "percent_text": [_share(count, total) for count in counts],
        }
    )


def _resolution_ladder(summary: pd.DataFrame) -> pd.DataFrame:
    """Turn the deepest-rank counts into the nested ladder they actually are.

    ``_taxonomy_specificity_summary`` counts each peptide once, at the deepest rank its matched
    genomes agree on. Those counts are exclusive, which a donut then draws as eight unrelated
    categories -- but the ranks are not unrelated. A peptide pinned to a species is also pinned
    to its genus, its family and its domain, so the categories NEST, and the reading a reader
    wants is "how far down did it get".

    So each row here is cumulative: the peptides resolved at least as deep as that rank. That
    makes the series monotone by construction, deepest smallest, and the step between two rows
    is exactly the count that stops in between.

    Returns
    -------
    pd.DataFrame
        One row per rank, shallowest first, with ``resolved``, ``share`` and ``stops``.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.figures import _resolution_ladder
    >>> summary = pd.DataFrame(
    ...     {"deepest_lca_rank": ["species", "genus", "domain", "unresolved"], "n_peptides": [5, 3, 1, 1]}
    ... )
    >>> ladder = _resolution_ladder(summary)
    >>> list(zip(ladder["deepest_lca_rank"], ladder["resolved"], ladder["stops"], strict=True))
    [('domain', 9, 1), ('genus', 8, 3), ('species', 5, 5)]
    """
    counts = summary.set_index("deepest_lca_rank")["n_peptides"]
    total = int(counts.sum())
    deepest_first = [rank for rank in TAXONOMY_SPECIFICITY_RANKS if rank in counts.index]
    resolved = counts.reindex(deepest_first).fillna(0).astype(int).cumsum()
    ladder = resolved.rename("resolved").reset_index().iloc[::-1].reset_index(drop=True)
    ladder["stops"] = counts.reindex(ladder["deepest_lca_rank"]).to_numpy()
    ladder["share"] = 100.0 * ladder["resolved"] / total
    ladder["display"] = ladder["deepest_lca_rank"].str.capitalize()
    return ladder


# Labels sit in one straight column per side, each at its own wedge's height, joined to its
# wedge by a leader from the rim: the column keeps the two labels of a side aligned, and the
# leader carries the pointing whenever spreading moves a label off its wedge's height -- the
# slivers, whose labels a straight column cannot leave where their wedges are. The column is
# anchored well inside the ring's radius because its vertical spread is what sets this
# panel's height.
#
# The labels stay STACKED over two lines. One line is half as tall and would shorten the
# panel further, but it is also about twice as wide, and in the composite this panel shares a
# row: solving the equal-aspect geometry, a one-line column needs roughly half the box width,
# which leaves almost no ring. The spare width measured on the standalone panel does not
# exist in the column layout, so height comes from the label spread instead, and is solved
# rather than chosen.
WEDGE_LABEL_RADIUS = 0.85
# Where each side's label column sits, in ring radii. Far enough out that a label block's
# inner edge never reaches the rim at any height, close enough that the column still reads
# as belonging to the ring it annotates.
WEDGE_LABEL_COLUMN_X = 1.12
# Where a donut's first wedge starts, clockwise. Twelve o'clock unless a panel names its own.
WEDGE_START_ANGLE = 90.0
# The specificity ladder. One row per rank, and the row pitch is what sets the panel's
# height: 3.1 mm holds one line of 5 pt type with a bar between the lines rather than on them.
LADDER_ROW_MM = 3.1
# A line for the denominator under the bars, which the artwork rules require wherever a rate
# is plotted, plus the unresolved count that the ladder itself cannot show.
LADDER_NOTE_MM = 3.4
# Left to right inside the panel: rank names end here, bars run between these, and the shares
# are right-aligned at 1.0 so they read as a column rather than tracking the bar ends.
LADDER_LABEL_X = 0.24
LADDER_BAR_X = 0.27
LADDER_BAR_END = 0.86
LADDER_BAR_H = 0.60
# The 100% track. Pale enough that the bar reads as the figure and the track as its frame.
LADDER_TRACK_FILL = to_hex(BaseColors.get("grey", lighten=0.72))
# Bisection bounds and steps for solving a panel's width from a wanted ring. The bracket is
# wide enough for any donut this composite draws; the steps take it to a micron.
WEDGE_PANEL_SEARCH_MM = (10.0, 120.0)
WEDGE_PANEL_SEARCH_STEPS = 32
# Default panel width for a donut whose caller does not name one. Every caller in the
# composite passes its own, since the provenance panel's width is solved.
WEDGE_PANEL_MM = OVERVIEW_DEPTH_MM
# The label stack is drawn at this linespacing, so it is also measured at it: solving the
# column against the rcParams default and drawing 4% looser spends the difference out of the
# clearance between two labels, which is the one gap that has none to give.
WEDGE_LABEL_LINESPACING = 1.25
# Two different clearances, because they hold off two different things. On x a label only has
# to stop short of the page, so half a millimetre reads as a deliberate edge. On y it has to
# stop short of the NEXT label, and two blocks 0.5 mm apart read as one eight-line paragraph:
# the gap has to be wider than the leading inside a block, or the block stops being a unit.
WEDGE_LABEL_EDGE_MM = 0.5
WEDGE_LABEL_GAP_MM = 1.5
# ``WEDGE_AXIS_LIMIT_X`` and ``WEDGE_LABEL_MIN_GAP`` used to be written here as 2.85 and 0.52.
# Both are consequences of how wide and how tall the label text actually sets, so both are now
# solved by ``_wedge_geometry``: the hand-set pair left the label columns 3 mm of slack each
# and charged it to the ring, which drew 24 mm across in a 68 mm panel.
#
# The headroom is the limit the spread runs against -- large enough never to clamp, so a
# crowded column grows the panel instead of being squeezed into it -- and the margin is the
# clearance kept outside the outermost label's ink, in axis units.
WEDGE_SPREAD_HEADROOM = 100.0
WEDGE_AXIS_MARGIN = 0.03
# Agreement tolerance between the solved wedge angles and matplotlib's, in degrees. Both walk
# the same cumulative sum in floating point, so they differ by rounding, not by construction;
# at the drawn radius this is under a nanometre and still catches a real divergence.
WEDGE_ANGLE_TOLERANCE_DEG = 1e-3
# Halo around a wedge label, in points. Enough to keep a leader off the glyphs without the
# white block reading as a box; the label spacing already reserves more than this.
WEDGE_LABEL_HALO_PT = 0.6
# Where a leader leaves the ring, in ring radii; just outside the rim so it visibly starts
# at the wedge without touching the wedge's own edge stroke.
WEDGE_LABEL_ANCHOR_RADIUS = 1.02
# Where a leader is walked around the rim rather than drawn straight, and how finely. The
# knee sits between the ring and the label column; the tolerance is the slack allowed before
# a chord counts as entering the ring, so a leader grazing the rim is not re-routed for
# nothing.
WEDGE_LEADER_KNEE = 1.04
WEDGE_LEADER_STEPS = 24
WEDGE_LEADER_TOLERANCE = 0.005
WEDGE_LEADER_LINEWIDTH = 0.4
WEDGE_LEADER_COLOR = BaseColors.get("grey", lighten=-1.65)


def _wedge_label(row: object) -> str:
    """Rank over its count and share, stacked so each label column stays narrow.

    The bare rank, not the full ``...-level LCA`` label: every wedge is an LCA rank, so
    the suffix only repeats what the caption already says. See WEDGE_LABEL_RADIUS for why
    the stack stays two lines rather than one.
    """
    return f"{row.display}\n{row.count_text} ({row.percent_text})"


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


@dataclass(frozen=True)
class WedgeGeometry:
    """The donut's shape, solved from the labels it will draw. Axis units unless named ``_mm``."""

    ring_mm: float
    limit_x: float
    limit_y: float
    min_gap: float


def _wedge_geometry(
    summary: pd.DataFrame, panel_mm: float | None = None, start_angle: float = WEDGE_START_ANGLE
) -> WedgeGeometry:
    """Solve the ring against what its labels actually cost in width.

    Labels sit in a straight column on each side, so the panel pays ``column + widest label``
    per side and the ring takes what is left: a closed formula, not a fit. The column price is
    charged in ring radii, which is what makes the ring the unknown.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figures import _provenance_summary, _wedge_geometry
    >>> funnel = {"microbial": 60, "unmatched": 20, "human": 14, "contaminant": 6}
    >>> round(_wedge_geometry(_provenance_summary(funnel), 44.0).limit_x, 3)
    1.964
    """
    panel_mm = WEDGE_PANEL_MM if panel_mm is None else panel_mm
    extents = {
        _wedge_label(row): _text_extent_mm(_wedge_label(row), BODY_PT, WEDGE_LABEL_LINESPACING)
        for row in summary.itertuples(index=False)
    }
    widest = max(width for width, _ in extents.values())
    tallest = max(height for _, height in extents.values())
    half_mm = 0.5 * panel_mm
    usable = half_mm - WEDGE_LABEL_EDGE_MM
    ring_mm = (usable - widest) / WEDGE_LABEL_COLUMN_X
    assert ring_mm > 0.0, (
        f"the widest wedge label sets {widest:.1f} mm, leaving no ring inside the "
        f"{panel_mm:.1f} mm panel; shorten the label or widen the column"
    )
    min_gap = (tallest + WEDGE_LABEL_GAP_MM) / ring_mm
    return WedgeGeometry(
        ring_mm=float(ring_mm),
        limit_x=float(half_mm / ring_mm),
        limit_y=float(_wedge_axis_limit_y(summary, min_gap, start_angle)),
        min_gap=float(min_gap),
    )


def _spread_descending(values: list[float], min_gap: float, limit: float) -> list[float]:
    """Push values apart, top-down, until consecutive ones differ by ``min_gap``.

    ``values`` must be sorted descending. Spreading alone only ever moves labels downwards,
    so a side whose wedges cluster near the top runs its last label off the bottom of the
    axes -- which is what happens as soon as the wedge sizes change. The spread column is
    therefore clamped inside ``+/-limit`` as one block, preserving both order and gaps, and
    it moves only when it would otherwise overflow.
    """
    if not values:
        return []
    spread = list(values)
    for index in range(1, len(spread)):
        spread[index] = min(spread[index], spread[index - 1] - min_gap)
    span = spread[0] - spread[-1]
    assert span <= 2 * limit, (
        f"{len(spread)} labels at a {min_gap} gap span {span:.2f} data units, more than the "
        f"{2 * limit:.2f} this axes allows; reduce WEDGE_LABEL_MIN_GAP or grow the panel"
    )
    centre = 0.5 * (spread[0] + spread[-1])
    shift = min(max(centre, -limit + span / 2), limit - span / 2) - centre
    return [value + shift for value in spread]


def _balance_label_sides(sides: dict[str, list[dict]], min_gap: float) -> None:
    """Even out the two label columns, because the taller one alone sets the panel's height.

    Assigning a label to the half of the ring its wedge sits in puts six of the depth
    donut's eight labels on the left, and six stacked labels are taller than the ring they
    annotate. Wedges nearest the vertical axis move across first: their leader has the least
    horizontal distance to cover.

    Balancing on COUNTS, not on how tall each column comes out. Measured both ways on both
    donuts: counts give a worst label-to-wedge swing of 46 degrees on the depth donut and 64
    on provenance, where stopping as soon as a column fits the ring gives 84 and 81. Letting
    a column keep one more label spreads that column further, which moves its labels further
    from the wedges they point at -- the opposite of the intent.
    """
    limit = (len(sides["left"]) + len(sides["right"]) + 1) // 2
    for source, target in (("left", "right"), ("right", "left")):
        while len(sides[source]) > limit:
            movable = min(sides[source], key=lambda entry: abs(entry["x"]))
            sides[source].remove(movable)
            sides[target].append(movable)


def _wedge_label_columns(
    summary: pd.DataFrame, min_gap: float, start_angle: float = WEDGE_START_ANGLE
) -> dict[str, list[dict]]:
    """Assign every wedge label to a column and spread it vertically. Pure geometry.

    Reproduces the pie's own construction (``startangle=90``, clockwise) rather than reading
    the drawn wedges, so the panel's height can be solved before an axes exists. The composite
    allocates the donut's slot from this and the donut then draws into exactly that slot.

    Spreading only ever moves labels downwards, so a column left where it lands hangs from its
    topmost wedge and reaches further below the ring than above it. On a symmetric axis that
    asymmetry is paid for twice, so the column is shifted back towards the axis -- but only as
    far as that actually buys height. Below the ring's own radius the panel's height is set by
    the ring, so any further shift is free of charge and costs correspondence: it slides every
    label away from the wedge it points at. Centring unconditionally is what collapsed the
    provenance ring's four labels into an equatorial pair while the old depth donut's eight
    wrapped the ring.
    """
    total = float(summary["n_peptides"].sum())
    sides: dict[str, list[dict]] = {"right": [], "left": []}
    start = start_angle
    for row in summary.itertuples(index=False):
        sweep = 360.0 * row.n_peptides / total
        mid = np.deg2rad(start - sweep / 2.0)
        start -= sweep
        x, y = float(np.cos(mid)), float(np.sin(mid))
        sides["right" if x >= 0 else "left"].append({"row": row, "x": x, "y": y})
    _balance_label_sides(sides, min_gap)
    for entries in sides.values():
        entries.sort(key=lambda entry: -entry["y"])
        spread = _spread_descending(
            [entry["y"] * WEDGE_LABEL_RADIUS for entry in entries],
            min_gap,
            WEDGE_SPREAD_HEADROOM,
        )
        target = max(1.0, 0.5 * (spread[0] - spread[-1]))
        shift = min(max(0.0, spread[0] - target), spread[-1] + target)
        for entry, label_y in zip(entries, spread, strict=True):
            entry["label_y"] = label_y - shift
    for side, entries in sides.items():
        for entry in entries:
            # One straight column per side: every label shares the same |x|, so a side's two
            # labels align with each other and adjacency joins each label to its wedge.
            #
            # Signed by the COLUMN the label ended up in, not by the wedge it points at.
            # `_balance_label_sides` moves wedges across to even the two columns, and the text's
            # alignment follows that column -- so signing from the wedge puts the anchor on one
            # side and runs the string back across the ring.
            entry["label_x"] = WEDGE_LABEL_COLUMN_X if side == "right" else -WEDGE_LABEL_COLUMN_X
    return sides


def _wedge_axis_limit_y(summary: pd.DataFrame, min_gap: float, start_angle: float = WEDGE_START_ANGLE) -> float:
    """Half the donut's data range: the ring, or the taller label column when that is taller.

    Measured from the spread the panel will actually draw, so the panel is never taller than
    its own content. A constant here was 40% over what eight labels need and printed as a 5 mm
    empty band above the ring -- on a tiled column that band is dead page, not margin.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.figures import _wedge_axis_limit_y
    >>> summary = pd.DataFrame({"deepest_lca_rank": ["species", "domain"], "n_peptides": [1, 1]})
    >>> round(_wedge_axis_limit_y(summary, 0.52), 4)
    1.03
    """
    columns = _wedge_label_columns(summary, min_gap, start_angle)
    reach = max(abs(entry["label_y"]) for entries in columns.values() for entry in entries)
    return max(1.0, reach + min_gap / 2.0) + WEDGE_AXIS_MARGIN


def _segment_min_radius(start: tuple[float, float], end: tuple[float, float]) -> float:
    """Closest the segment ``start``-``end`` comes to the origin, endpoints included."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = dx * dx + dy * dy
    ends = min(math.hypot(*start), math.hypot(*end))
    if length == 0.0:
        return ends
    along = -(start[0] * dx + start[1] * dy) / length
    if not 0.0 < along < 1.0:
        return ends
    return abs(start[0] * end[1] - end[0] * start[1]) / math.sqrt(length)


def _leader_path(entry: dict) -> tuple[list[float], list[float]]:
    """Points of one leader, routed so it never enters the ring it points at.

    Straight where straight is safe. A chord between two points just outside the rim dips
    INSIDE it once the angle it spans is wide enough -- ``cos`` of half the span times the
    radius -- which is exactly what a sliver's label produces once spreading moves it away
    from its wedge. Those are walked around the rim instead: an arc at the knee, then a hop
    out to the label. Only the ones that need it, because arcing every leader makes each
    cover the angle its label was spread through, and together they abut into what reads as
    a second outline circle around the ring.
    """
    start = (WEDGE_LABEL_ANCHOR_RADIUS * entry["x"], WEDGE_LABEL_ANCHOR_RADIUS * entry["y"])
    end = (entry["label_x"], entry["label_y"])
    if _segment_min_radius(start, end) >= WEDGE_LABEL_ANCHOR_RADIUS - WEDGE_LEADER_TOLERANCE:
        return [start[0], end[0]], [start[1], end[1]]
    sweep = np.linspace(math.atan2(*start[::-1]), math.atan2(*end[::-1]), WEDGE_LEADER_STEPS)
    return (
        [*(WEDGE_LEADER_KNEE * np.cos(sweep)), end[0]],
        [*(WEDGE_LEADER_KNEE * np.sin(sweep)), end[1]],
    )


def _draw_wedge_leader(ax: mpl.axes.Axes, entry: dict) -> None:
    """Draw one leader, from the wedge's rim to its label's near edge, under every label."""
    xs, ys = _leader_path(entry)
    ax.plot(
        xs,
        ys,
        color=WEDGE_LEADER_COLOR,
        linewidth=WEDGE_LEADER_LINEWIDTH,
        solid_capstyle="butt",
        zorder=1,
    )


def _annotate_wedges(
    ax: mpl.axes.Axes, summary: pd.DataFrame, geometry: WedgeGeometry, start_angle: float = WEDGE_START_ANGLE
) -> None:
    """Label every wedge outside the ring with its rank, count and share.

    Labels replace the legend, so each one has to sit beside the wedge it describes: one
    straight column per side, each label at its own wedge's height, spread apart only when
    neighbouring wedges -- the slivers worst -- would put two labels on top of each other.
    Spreading is what breaks adjacency, so a leader joins every label to its wedge's rim.

    A spread label's leader can run diagonally across the band the other labels occupy, and
    pushing the labels further out does not fix it -- the crossing is angular, not radial, so
    it survives every column offset and only costs ring. Leaders are therefore drawn first
    and every label carries an opaque halo over them.
    """
    for side, entries in _wedge_label_columns(summary, geometry.min_gap, start_angle).items():
        anchor = "left" if side == "right" else "right"
        for entry in entries:
            _draw_wedge_leader(ax, entry)
            ax.text(
                entry["label_x"],
                entry["label_y"],
                _wedge_label(entry["row"]),
                ha=anchor,
                va="center",
                multialignment=anchor,
                linespacing=WEDGE_LABEL_LINESPACING,
                fontsize=BODY_PT,
                # The halo is the same device the tree's rank labels use, and it makes the
                # guarantee unconditional: text is opaque and every leader is drawn beneath it.
                bbox={"facecolor": "white", "edgecolor": "none", "pad": WEDGE_LABEL_HALO_PT},
                zorder=3,
            )
    ax.set_xlim(-geometry.limit_x, geometry.limit_x)
    ax.set_ylim(-geometry.limit_y, geometry.limit_y)


def _specificity_colors(summary: pd.DataFrame) -> list[str]:
    """Fill per LCA-depth wedge: the sequential ramp over the ranks, grey for unresolved.

    The ranks are an ordered ladder, so the ramp carries that order and the reader gets depth
    from lightness alone. ``unresolved`` sits outside the ladder -- it is not shallower than
    domain, it is absent -- so it takes the neutral instead of the ramp's pale end.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.figures import _specificity_colors
    >>> summary = pd.DataFrame({"deepest_lca_rank": ["species", "domain", "unresolved"]})
    >>> _specificity_colors(summary)
    ['#5b006f', '#fdd4d0', '#d3d3d3']
    """
    ramp = BaseColormaps.get(TAXONOMY_SPECIFICITY_CMAP)
    ranked = np.linspace(*TAXONOMY_SPECIFICITY_CLIP, len(summary) - 1)
    return [to_hex(ramp(value)) for value in ranked] + [to_hex(plot_settings.na_color)]


def _assert_wedge_geometry(wedges: list, summary: pd.DataFrame, start_angle: float = WEDGE_START_ANGLE) -> None:
    """Fail if the solved wedge angles disagree with the ones matplotlib drew.

    ``_wedge_label_columns`` reproduces the pie's construction so the panel's height can be
    solved before the pie exists. That is a duplicated assumption, and this is what stops it
    from drifting into leaders that point at the wrong wedge.
    """
    total = float(summary["n_peptides"].sum())
    start = start_angle
    for wedge, rows in zip(wedges, summary["n_peptides"], strict=True):
        sweep = 360.0 * rows / total
        solved, drawn = start - sweep / 2.0, 0.5 * (wedge.theta1 + wedge.theta2)
        start -= sweep
        assert abs((solved - drawn + 180.0) % 360.0 - 180.0) < WEDGE_ANGLE_TOLERANCE_DEG, (
            f"the solved wedge mid-angle {solved:.6f} deg disagrees with the drawn {drawn:.6f} deg; "
            f"_wedge_label_columns no longer reproduces ax.pie's geometry"
        )


def _ladder_mm(summary: pd.DataFrame) -> float:
    """Height the resolution ladder needs: one row per rank plus its denominator note."""
    return len(_resolution_ladder(summary)) * LADDER_ROW_MM + LADDER_NOTE_MM


def _draw_resolution_ladder(ax: mpl.axes.Axes, summary: pd.DataFrame, label_pt: float) -> None:
    """Draw taxonomic resolution as a nested ladder, shallowest rank at the top.

    This was a donut, and a donut was the wrong shape for it. The deepest-rank counts are
    exclusive, so a pie draws eight unrelated wedges -- but the ranks are a ladder: a peptide
    pinned to a species is also pinned to its genus and its domain. Nothing in a ring says
    that, and the reading a reader wants is how far down the peptides got.

    Each bar is therefore cumulative, the peptides resolved at least that deep, so the series
    is monotone by construction and each bar is a subset of the one above it. The staircase IS
    the containment, and the step between two bars is the count that stops in between.

    The pale track behind each bar is the denominator, drawn rather than stated: the domain bar
    stopping short of it is the unresolved fraction, which is otherwise invisible in a ladder
    that only shows what resolved.
    """
    ladder = _resolution_ladder(summary)
    fills = dict(zip(summary["deepest_lca_rank"], _specificity_colors(summary), strict=True))
    span = LADDER_BAR_END - LADDER_BAR_X
    ax.set_xlim(0.0, 1.0)
    # The note lives inside the axes, so the data span is the rows PLUS its own height: one
    # row of data is one row of millimetres, which is what keeps `_ladder_mm` and this in step.
    note_rows = LADDER_NOTE_MM / LADDER_ROW_MM
    ax.set_ylim(len(ladder) - 0.5 + note_rows, -0.5)
    # Cleared, not just hidden: `set_axis_off` leaves the tick labels alive as text at their
    # old positions, which is invisible on the page but real to anything that walks the
    # figure's artists -- the collision check among them.
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()
    for row, entry in enumerate(ladder.itertuples(index=False)):
        ax.add_patch(
            mpl.patches.Rectangle(
                (LADDER_BAR_X, row - 0.5 * LADDER_BAR_H),
                span,
                LADDER_BAR_H,
                facecolor=LADDER_TRACK_FILL,
                edgecolor="none",
            )
        )
        ax.add_patch(
            mpl.patches.Rectangle(
                (LADDER_BAR_X, row - 0.5 * LADDER_BAR_H),
                span * entry.share / 100.0,
                LADDER_BAR_H,
                facecolor=fills[entry.deepest_lca_rank],
                edgecolor="none",
            )
        )
        ax.text(LADDER_LABEL_X, row, entry.display, ha="right", va="center", fontsize=label_pt, color=TREE_INK)
        ax.text(
            1.0,
            row,
            f"{entry.share:.0f}%",
            ha="right",
            va="center",
            fontsize=label_pt,
            color=TREE_INK,
        )
    total = int(summary["n_peptides"].sum())
    stranded = total - int(ladder["resolved"].iloc[0])
    ax.text(
        LADDER_BAR_X,
        len(ladder) - 0.5 + 0.5 * note_rows,
        f"of {total:,} distinct peptides; {stranded:,} ({100.0 * stranded / total:.1f}%) unresolved",
        ha="left",
        va="center",
        fontsize=label_pt,
        color=TREE_POOLED_TEXT,
    )


def _draw_wedge_donut(
    ax: mpl.axes.Axes,
    summary: pd.DataFrame,
    colors: list[str],
    panel_mm: float,
    start_angle: float = WEDGE_START_ANGLE,
) -> None:
    """Draw one labelled donut: wedges, then a leader and a haloed label for each.

    Shared by panels c and d. They differ only in what the wedges mean and how wide a panel
    they get, and both are the same drawing solved against their own labels -- which is what
    keeps the two rings the same size when they are handed panels sized to make them so.
    """
    wedges = ax.pie(
        summary["n_peptides"],
        colors=colors,
        startangle=start_angle,
        counterclock=False,
        radius=1,
        wedgeprops={"width": 0.42, "edgecolor": BaseColors.get("white"), "linewidth": 0.5},
    )[0]
    _assert_wedge_geometry(wedges, summary, start_angle)
    ax.set_aspect("equal")
    _annotate_wedges(ax, summary, _wedge_geometry(summary, panel_mm, start_angle), start_angle)


def _matched_panel_mm(summary: pd.DataFrame, ring_mm: float, start_angle: float = WEDGE_START_ANGLE) -> float:
    """Width the panel needs for ``summary`` to draw a ring of exactly ``ring_mm``.

    A donut panel is sized from its wanted ring rather than tuned beside its neighbour. Two
    donuts spread their labels through different angles, so the same width gives them
    different rings, and a pair of constants that happen to match on one cohort will not
    match on another.

    Bisection because `_wedge_geometry` is itself a fixed point and has no inverse. It is
    monotone in the width, which is what makes this well posed.
    """
    low, high = WEDGE_PANEL_SEARCH_MM
    for _ in range(WEDGE_PANEL_SEARCH_STEPS):
        middle = 0.5 * (low + high)
        if _wedge_geometry(summary, middle, start_angle).ring_mm < ring_mm:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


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
    0.471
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
    provenance_mm = OVERVIEW_PROVENANCE_MM
    left = OVERVIEW_PROVENANCE_X + (provenance_mm + OVERVIEW_ROW_C_GAP_MM) / DOUBLE_COLUMN_MM
    right = left + OVERVIEW_DEPTH_MM / DOUBLE_COLUMN_MM
    limit = _row_c_limit()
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


def _donut_mm(summary: pd.DataFrame, panel_mm: float, start_angle: float = WEDGE_START_ANGLE) -> float:
    """Height one labelled donut needs: its own spread label column, in millimetres."""
    geometry = _wedge_geometry(summary, panel_mm, start_angle)
    return 2.0 * geometry.limit_y * geometry.ring_mm


def _ring_band_mm(specificity: pd.DataFrame, provenance: pd.DataFrame) -> float:
    """Height of row c: whichever of its two panels needs more, the ladder or the donut."""
    boxes = _row_c_boxes(specificity, provenance)
    return max(
        _ladder_mm(specificity),
        _donut_mm(provenance, boxes["provenance"][1] * DOUBLE_COLUMN_MM, SOURCE_START_ANGLE),
    )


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

    Two rows hold pairs. Row b's slot is shared by the yield panel and the violin, side by
    side with identical bands, so the pair's axes start and end on the same lines. Row c holds
    two rings and its height is whichever needs more, which is the provenance ring once its
    key is paid for. Handing the depth donut the whole row would stretch its axes over space
    its drawing cannot use and print a band of empty page inside it, so the donut gets exactly
    its solved height, centred on the row it shares.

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
        for panel in ("yield", "similarity") if name == "similarity" else (name,):
            below, above = (band / OVERVIEW_HEIGHT_MM for band in OVERVIEW_LABEL_BAND_MM[panel])
            left, width = row_c[panel] if panel in row_c else OVERVIEW_COLUMN_X[panel]
            box_bottom, box_height = bottom + below, height - below - above
            if panel == "specificity":
                ladder = _ladder_mm(specificity) / OVERVIEW_HEIGHT_MM
                box_bottom, box_height = _ring_centre(slots) - 0.5 * ladder, ladder
            boxes[panel] = (left, box_bottom, width, box_height)
    return boxes


def _panel_anchors(
    slots: dict[str, tuple[float, float]], row_c: dict[str, tuple[float, float]]
) -> list[tuple[str, float, float]]:
    """``(key, x, top)`` for every lettered panel, in reading order.

    Six panels in four rows: row b's pair and row c's pair each share a top, side by side, so
    their letters sit on one line. The second panel of each pair takes its own left edge -- the
    violin's letter sits at the split, in the margin its y-axis furniture leaves. Built once
    and consumed by both the letter and the title pass, because a letter that steps
    independently of its title is worse than either being wrong.
    """
    anchors = []
    for name, (bottom, height) in slots.items():
        top = bottom + height
        if name == "similarity":
            anchors.append(("yield", OVERVIEW_LETTER_X, top))
            anchors.append(("similarity", OVERVIEW_ROW_B_SPLIT, top))
            continue
        if name == "specificity":
            anchors.append(("provenance", row_c["provenance"][0], top))
        anchors.append((name, row_c[name][0] if name in row_c else OVERVIEW_LETTER_X, top))
    anchors.append(("tree", OVERVIEW_TREE_LETTER_X, 1.0))
    return anchors


def _panel_letters(
    fig: mpl.figure.Figure, slots: dict[str, tuple[float, float]], row_c: dict[str, tuple[float, float]]
) -> None:
    """Letter the composite's panels for the caption to reference.

    A letter marks the top of its panel's slot rather than of its axes, so the column's letters
    step down by the same rows the panels tile and never drift when a height is re-solved.
    """
    drop = OVERVIEW_LETTER_DROP_MM / OVERVIEW_HEIGHT_MM
    for letter, (_, x, top) in zip("abcdef", _panel_anchors(slots, row_c), strict=True):
        fig.text(
            x,
            top - drop,
            letter,
            fontsize=OVERVIEW_PANEL_LETTER_PT,
            fontweight="bold",
            color=TREE_INK,
            ha="left",
            va="top",
        )


def _panel_titles(
    fig: mpl.figure.Figure, slots: dict[str, tuple[float, float]], row_c: dict[str, tuple[float, float]]
) -> None:
    """Title every panel on one line, in the band its slot reserves for it.

    A title starts a fixed indent right of its own letter. For the stacked rows that puts all
    three on one line; for the two rings, which share a row, it puts each over the ring it
    describes. Letting a title start at its panel's own left edge instead would step them in
    and out by 14 mm, because the violin reserves a y-label margin and the donut does not.
    """
    drop = OVERVIEW_LETTER_DROP_MM / OVERVIEW_HEIGHT_MM
    for name, x, top in _panel_anchors(slots, row_c):
        fig.text(
            x + OVERVIEW_TITLE_INDENT,
            top - drop,
            OVERVIEW_TITLES[name],
            fontsize=BODY_PT,
            color=TREE_INK,
            ha="left",
            va="top",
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
    search_yield: SearchYield,
    similarity: pd.DataFrame,
    statistics: pd.DataFrame,
    specificity: pd.DataFrame,
    micro: pd.DataFrame,
    funnel: dict[str, int],
) -> mpl.figure.Figure:
    """Compose the design, search yield, reproducibility, LCA depth, and taxonomy tree.

    The panels answer the same question at widening scope: what each arm actually varies, what
    the predictions add over the conventional host search, whether repeat acquisitions of a
    stool sample recover the same peptides, how deep the reference places those peptides, and
    which clades they land in. Panel boxes are solved rather than laid out by a gridspec
    because the tree is a circle inscribed in its box, so its usable size is set by the box
    height and has to be traded against the left column directly; the left column then tiles
    exactly the extent the tree ends up with.
    """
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
        _draw_search_yield(drawn["yield"], search_yield)
        _draw_source_similarity(drawn["similarity"], similarity, statistics)
        _draw_resolution_ladder(drawn["specificity"], specificity, label_pt)
        # The provenance donut, centred on the ladder's line so the pair reads as one comparison.
        left, width = row_c["provenance"]
        tall = _donut_mm(provenance, width * DOUBLE_COLUMN_MM, SOURCE_START_ANGLE) / OVERVIEW_HEIGHT_MM
        provenance_ax = fig.add_axes((left, _ring_centre(slots) - 0.5 * tall, width, tall))
        _draw_wedge_donut(
            provenance_ax,
            provenance,
            [SOURCE_RING_COLORS[key] for key in provenance["deepest_lca_rank"]],
            width * DOUBLE_COLUMN_MM,
            SOURCE_START_ANGLE,
        )
        tree_ax = fig.add_axes(OVERVIEW_TREE_BOX, projection="polar")
        max_rows = _draw_taxonomy_tree(tree_ax, root, _resolution_shares(micro), len(micro), label_pt)
        _tree_phylum_legend(fig, root, OVERVIEW_LEGEND_ANCHOR, label_pt, loc="lower right", ncol=OVERVIEW_LEGEND_NCOL)
        _tree_bar_key(fig, OVERVIEW_KEY_BOX, max_rows, label_pt)
        _tree_source_funnel_text(fig, funnel, OVERVIEW_FUNNEL_ANCHOR, label_pt, ha="left", va="top")
        _panel_letters(fig, slots, row_c)
        _panel_titles(fig, slots, row_c)
        # The yield panel shares row b's slot with the violin, so it is policed against it.
        panel_slots = {**slots, "yield": slots["similarity"]}
        _assert_slots_hold(fig, drawn, panel_slots)
    return fig


def _taxonomy_overview(pm: pd.DataFrame, search_yield: SearchYield, lca: pd.DataFrame, out_stem: Path) -> None:
    """Export the composite reproducibility, resolution and taxonomy-tree figure.

    ``out_stem`` carries the manuscript's figure number, so the artwork lands under the name
    the submission references and needs no renaming between regeneration and submission. The
    screen preview takes a distinct name because the publication PNG is the 600 dpi one.
    """
    similarity = _source_similarity_rows(pm)
    fig = _taxonomy_overview_figure(
        _arm_run_counts(pm),
        search_yield,
        similarity,
        _source_similarity_statistics(similarity),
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


def _species_by_sample_matrix(micro: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, int]:
    """Distinct species-resolved peptides per (sample, species), capped and pooled.

    A peptide is counted once per sample it was confirmed in, so the drawn rows plus the pooled
    tail sum to that run's species-resolved peptide count exactly.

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


def _draw_species_depth(  # noqa: PLR0913
    ax: mpl.axes.Axes,
    matrix: pd.DataFrame,
    pooled: pd.Series,
    order: list[str],
    n_pooled: int,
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
    ax.bar(positions, drawn, width=0.8, color=SPECIES_DEPTH_FILL, linewidth=0, label=f"{len(matrix)} drawn species")
    ax.bar(
        positions,
        tail,
        width=0.8,
        bottom=drawn,
        color=SPECIES_TAIL_FILL,
        linewidth=0,
        label=_pooled_name(n_pooled, "species"),
    )
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_xticks([])
    ax.set_ylabel("Species-resolved\npeptides (thousands)", fontsize=label_pt)
    ax.tick_params(labelsize=label_pt, length=2, pad=1)
    ax.legend(
        loc="upper left", fontsize=label_pt, frameon=False, ncol=2, handlelength=1.1, borderpad=0, labelspacing=0.2
    )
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
        ax.axvline(edge - 0.5, color="white", linewidth=1.2)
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
    """Abbreviate a binomial to its genus initial, as the tree's rim labels do.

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
    """Colour each species row by its phylum, using Figure 1's clade colours.

    A categorical track rather than tinted row labels: the cells already carry a sequential
    ramp, and a hue inside the plot area would have to be read against it. Phyla the tree does
    not name take the same grey as its pooled sibling, so the two figures agree on what grey
    means.
    """
    strip = [[0.0] if name in phylum_of.index else [1.0] for name in matrix.index]
    fills = [colors.get(phylum_of.get(name), TREE_POOLED_FILL) for name in matrix.index]
    ax.imshow(np.zeros((len(strip), 1)), aspect="auto", cmap=mpl.colors.ListedColormap(["none"]))
    for row, fill in enumerate(fills):
        ax.add_patch(mpl.patches.Rectangle((-0.5, row - 0.5), 1, 1, facecolor=fill, edgecolor="none"))
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(len(matrix) - 0.5, -0.5)
    ax.set_axis_off()


def _species_by_sample_figure(micro: pd.DataFrame, root: TaxonNode) -> tuple[mpl.figure.Figure, pd.DataFrame]:
    """Supplementary panel: species-resolved peptides per species per sample.

    Figure 1 pools every run into one tree, which cannot show whether a clade is carried by
    every run or by one deep one. This is that check: rows are the species carrying most of
    the signal, columns are runs grouped by arm, and the marginal bar is each run's depth.
    """
    matrix, pooled, phylum_of, n_pooled = _species_by_sample_matrix(micro)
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
        _draw_species_depth(depth, matrix, pooled, order, n_pooled, label_pt)
        bar = fig.colorbar(image, cax=fig.add_axes(SPECIES_COLORBAR_BOX), extend="max")
        bar.set_label("Distinct peptides in that run", fontsize=label_pt)
        bar.ax.tick_params(labelsize=label_pt, length=2, pad=1)
        bar.outline.set_visible(False)
        _tree_phylum_legend(fig, root, SPECIES_LEGEND_ANCHOR, label_pt, loc="lower left", ncol=SPECIES_LEGEND_NCOL)
    table = pd.concat([matrix, pooled.rename(_pooled_name(n_pooled, "species")).to_frame().T])
    return fig, table


def _species_by_sample(micro: pd.DataFrame, root: TaxonNode, out_png: Path) -> None:
    """Export the supplementary species-by-sample panel and the matrix behind it."""
    fig, table = _species_by_sample_figure(micro, root)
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


def _species_dot_size_key(fig: mpl.figure.Figure, max_count: float, label_pt: float) -> None:
    """Reference dots for the area scale; a log area scale is unreadable without one."""
    ticks = [tick for tick in SPECIES_DOT_KEY_TICKS if tick <= max_count]
    handles = [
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
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=SPECIES_DOT_KEY_ANCHOR,
        frameon=False,
        fontsize=label_pt,
        title="Distinct peptides in that run",
        title_fontsize=label_pt,
        alignment="left",
        ncol=len(handles),
        handletextpad=0.2,
        columnspacing=0.9,
        borderpad=0,
        labelspacing=0.3,
    )


def _species_dotplot_figure(micro: pd.DataFrame, root: TaxonNode) -> mpl.figure.Figure:
    """The species-by-sample supplement drawn as dots: area is count, colour is clade."""
    matrix, pooled, phylum_of, n_pooled = _species_by_sample_matrix(micro)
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
        _draw_species_depth(depth, matrix, pooled, order, n_pooled, label_pt)
        _species_dot_size_key(fig, float(matrix[order].to_numpy().max()), label_pt)
        _tree_phylum_legend(fig, root, SPECIES_LEGEND_ANCHOR, label_pt, loc="lower left", ncol=SPECIES_LEGEND_NCOL)
    return fig


def _species_dotplot(micro: pd.DataFrame, root: TaxonNode, out_png: Path) -> None:
    """Export the dot-plot variant of the species-by-sample supplement."""
    fig = _species_dotplot_figure(micro, root)
    stem = out_png.with_suffix("").with_name(f"{out_png.stem}_nbt")
    paths = export_matplotlib_publication_figure(fig, stem, preview=out_png)
    plt.close(fig)
    for path in paths.values():
        logger.info(f"Wrote {path}")


# Supplementary sankey: the same phylum -> genus -> species tree the composite draws, as
# conserved LINEAR flows. The radial tree cannot show attrition -- its bars are log and its
# hub states the resolution shares only as text -- so here each rank carries a grey sink
# holding exactly the rows whose lineage stops before it, and the thinning of the coloured
# river is the resolution loss. Widths are additive where the tree's bars are not.
SANKEY_COLUMN_TITLES = ("Microbial PSMs", "Phylum", "Genus", "Species")
SANKEY_COLUMN_X = (0.030, 0.300, 0.570, 0.815)
SANKEY_BAR_W = 0.011
SANKEY_LABEL_PAD = 0.006
# One 5 pt label line per node sets the column's vertical budget, and the species column has
# the most nodes, so it is what solves the figure height. The node gap only separates bars.
SANKEY_LABEL_PITCH_MM = 2.4
SANKEY_NODE_GAP_MM = 0.8
SANKEY_MARGIN_TOP_MM = 6.0
SANKEY_MARGIN_BOTTOM_MM = 2.0
SANKEY_FLOW_ALPHA = 0.35
SANKEY_STOP_LABELS = ("unresolved", "stops at phylum", "stops at genus")
SANKEY_ROOT_FILL = TREE_INK


def _sankey_node_label(node: TaxonNode) -> str:
    """A node's label: abbreviated the way the tree's rim labels abbreviate."""
    name = _species_row_label(node.name) if node.rank == "species" and not node.pooled else _display_taxon(node.name)
    return f"{name} · {_fmt(node.n_rows)}"


def _sankey_columns(micro: pd.DataFrame, root: TaxonNode) -> tuple[list[list[dict]], list[dict]]:
    """The sankey's nodes per column and its flows, from the tree the composite draws.

    Pure data: nodes are dicts with ``key, label, rows, fill, italic``; flows carry
    ``src, dst, rows`` in stacking order. Every parent's outflows sum exactly to the
    parent, because each rank ends in a grey sink holding the rows that resolve no deeper.
    """
    colors = _tree_phylum_colors(root)
    columns: list[list[dict]] = [
        [
            {
                "key": "root",
                "label": f"Microbial PSMs · {_fmt(len(micro))}",
                "rows": len(micro),
                "fill": SANKEY_ROOT_FILL,
                "italic": False,
            }
        ],
        [],
        [],
        [],
    ]
    flows: list[dict] = []

    def descend(parent: TaxonNode, parent_key: str, column: int) -> None:
        for child in parent.children:
            fill = TREE_POOLED_FILL if child.pooled else colors.get(child.phylum or child.name, TREE_POOLED_FILL)
            columns[column].append(
                {
                    "key": child.key,
                    "label": _sankey_node_label(child),
                    "rows": child.n_rows,
                    "fill": fill,
                    "italic": child.rank in ("genus", "species") and not child.pooled,
                }
            )
            flows.append({"src": parent_key, "dst": child.key, "rows": child.n_rows, "fill": fill})
            if child.children:
                descend(child, child.key, column + 1)
            stops = child.n_rows - sum(grandchild.n_rows for grandchild in child.children)
            assert stops >= 0, f"{child.key}: children exceed their parent"
            if child.children and stops > 0:
                flows.append({"src": child.key, "dst": f"stops:{column + 1}", "rows": stops, "fill": TREE_POOLED_FILL})

    descend(root, "root", 1)
    unresolved = len(micro) - root.n_rows
    if unresolved > 0:
        flows.append({"src": "root", "dst": "stops:1", "rows": unresolved, "fill": TREE_POOLED_FILL})
    _append_sankey_sinks(columns, flows)
    _assert_sankey_conserves(columns, flows)
    return columns, flows


def _append_sankey_sinks(columns: list[list[dict]], flows: list[dict]) -> None:
    """Give each rank its grey sink, sized to the stop-flows already pointed at it."""
    for column, label in zip((1, 2, 3), SANKEY_STOP_LABELS, strict=True):
        stopped = sum(flow["rows"] for flow in flows if flow["dst"] == f"stops:{column}")
        if stopped > 0:
            columns[column].append(
                {
                    "key": f"stops:{column}",
                    "label": f"{label} · {_fmt(stopped)}",
                    "rows": stopped,
                    "fill": TREE_POOLED_FILL,
                    "italic": False,
                }
            )


def _assert_sankey_conserves(columns: list[list[dict]], flows: list[dict]) -> None:
    """Fail when a non-sink node's outflows do not sum exactly to the node."""
    outflow: dict[str, int] = {}
    for flow in flows:
        outflow[flow["src"]] = outflow.get(flow["src"], 0) + flow["rows"]
    for column in columns[:-1]:
        for node in column:
            if not node["key"].startswith("stops:"):
                assert outflow.get(node["key"], node["rows"]) == node["rows"], f"{node['key']} leaks rows"


def _sankey_layout(columns: list[list[dict]]) -> float:
    """Assign each node its top edge and bar height in mm; return the content height.

    The species column's labels set the height: one label line per node at the pitch. The
    flow scale then comes from the root column, which is the tallest stack of rows.
    """
    content_mm = max(len(column) for column in columns) * SANKEY_LABEL_PITCH_MM
    scale = (content_mm - SANKEY_NODE_GAP_MM * (len(columns[0]) - 1)) / float(columns[0][0]["rows"])
    for column in columns:
        y = 0.0
        for node in column:
            node["y0"] = y
            node["h"] = scale * node["rows"]
            y += node["h"] + SANKEY_NODE_GAP_MM
    return content_mm


def _draw_sankey_flows(ax: mpl.axes.Axes, columns: list[list[dict]], flows: list[dict]) -> None:
    """Draw every flow as a cubic band from its slice of the source bar to the target bar."""
    node_of = {node["key"]: (index, node) for index, column in enumerate(columns) for node in column}
    cursor_out = dict.fromkeys(node_of, 0.0)
    cursor_in = dict.fromkeys(node_of, 0.0)
    for flow in flows:
        (src_col, src), (dst_col, dst) = node_of[flow["src"]], node_of[flow["dst"]]
        assert dst_col == src_col + 1, f"flow {flow['src']} -> {flow['dst']} skips a column"
        height = src["h"] * flow["rows"] / src["rows"]
        x0 = SANKEY_COLUMN_X[src_col] + SANKEY_BAR_W
        x1 = SANKEY_COLUMN_X[dst_col]
        top0 = src["y0"] + cursor_out[flow["src"]]
        top1 = dst["y0"] + cursor_in[flow["dst"]]
        cursor_out[flow["src"]] += height
        cursor_in[flow["dst"]] += dst["h"] * flow["rows"] / dst["rows"]
        mid = 0.5 * (x0 + x1)
        verts = [
            (x0, top0),
            (mid, top0),
            (mid, top1),
            (x1, top1),
            (x1, top1 + dst["h"] * flow["rows"] / dst["rows"]),
            (mid, top1 + dst["h"] * flow["rows"] / dst["rows"]),
            (mid, top0 + height),
            (x0, top0 + height),
            (x0, top0),
        ]
        codes = [
            mpl.path.Path.MOVETO,
            mpl.path.Path.CURVE4,
            mpl.path.Path.CURVE4,
            mpl.path.Path.CURVE4,
            mpl.path.Path.LINETO,
            mpl.path.Path.CURVE4,
            mpl.path.Path.CURVE4,
            mpl.path.Path.CURVE4,
            mpl.path.Path.CLOSEPOLY,
        ]
        ax.add_patch(
            mpl.patches.PathPatch(
                mpl.path.Path(verts, codes), facecolor=flow["fill"], alpha=SANKEY_FLOW_ALPHA, linewidth=0, zorder=1
            )
        )


def _draw_sankey_labels(ax: mpl.axes.Axes, columns: list[list[dict]], content_mm: float, label_pt: float) -> None:
    """Label every node beside its bar, spread apart where hairline bars would collide.

    Spreading happens in coordinates centred on the canvas so ``_spread_descending``'s
    block clamp keeps a full column of labels inside the drawable height instead of
    re-centring it over the top margin.
    """
    half = 0.5 * content_mm
    for index, column in enumerate(columns):
        centred = [half - (node["y0"] + 0.5 * node["h"]) for node in column]
        spread = _spread_descending(centred, SANKEY_LABEL_PITCH_MM, half)
        for node, y in zip(column, [half - value for value in spread], strict=True):
            ax.text(
                SANKEY_COLUMN_X[index] + SANKEY_BAR_W + SANKEY_LABEL_PAD,
                y,
                node["label"],
                ha="left",
                va="center",
                fontsize=label_pt,
                fontstyle="italic" if node["italic"] else "normal",
                color=TREE_POOLED_TEXT
                if node["key"].startswith("stops:") or node["fill"] == TREE_POOLED_FILL
                else TREE_INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": WEDGE_LABEL_HALO_PT},
                zorder=3,
            )


def _taxonomy_sankey_figure(micro: pd.DataFrame, root: TaxonNode) -> mpl.figure.Figure:
    """The taxonomy tree as a conserved-width sankey, one column per rank."""
    columns, flows = _sankey_columns(micro, root)
    content_mm = _sankey_layout(columns)
    height_mm = SANKEY_MARGIN_TOP_MM + content_mm + SANKEY_MARGIN_BOTTOM_MM
    assert height_mm <= MAX_FIGURE_HEIGHT_MM, f"sankey solves to {height_mm:.0f} mm, past the artwork ceiling"
    label_pt = plot_settings.font_sizes["small"]
    with _manuscript_style():
        fig = plt.figure(figsize=publication_figure_size(DOUBLE_COLUMN_MM, height_mm))
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(content_mm + SANKEY_MARGIN_BOTTOM_MM, -SANKEY_MARGIN_TOP_MM)
        ax.set_axis_off()
        _draw_sankey_flows(ax, columns, flows)
        for index, column in enumerate(columns):
            for node in column:
                ax.add_patch(
                    mpl.patches.Rectangle(
                        (SANKEY_COLUMN_X[index], node["y0"]),
                        SANKEY_BAR_W,
                        node["h"],
                        facecolor=node["fill"],
                        linewidth=0,
                        zorder=2,
                    )
                )
            ax.text(
                SANKEY_COLUMN_X[index],
                -0.5 * SANKEY_MARGIN_TOP_MM,
                SANKEY_COLUMN_TITLES[index],
                ha="left",
                va="center",
                fontsize=label_pt,
                color=TREE_POOLED_TEXT,
            )
        _draw_sankey_labels(ax, columns, content_mm, label_pt)
    return fig


def _taxonomy_sankey(micro: pd.DataFrame, root: TaxonNode, out_png: Path) -> None:
    """Export the taxonomy sankey supplement."""
    fig = _taxonomy_sankey_figure(micro, root)
    stem = out_png.with_suffix("").with_name(f"{out_png.stem}_nbt")
    paths = export_matplotlib_publication_figure(fig, stem, preview=out_png)
    plt.close(fig)
    for path in paths.values():
        logger.info(f"Wrote {path}")


# Supplementary conversion panel: of the prediction entries appended to each per-run search
# space, the share the search engine confirmed with at least one PSM at 1% FDR. Drawn in the
# expanded-reference benchmark's idiom -- rate bars with their denominators on the bar --
# because it answers the same kind of question: how much of what we offered was taken.
#
# The two arms deliberately have different denominators. The preds arm appends every
# score-passing prediction over a cRAP-only background; the human arm appends only the
# floor-passing predictions the basis could not already explain, exactly or at equal mass.
# Neither rate is precision: no competing proteome (preds) and a small basis (human) assign
# a spectrum its best de novo reading even when a real proteome would explain it better.
CONVERSION_ARMS = (
    ("preds", "All predictions\nover cRAP"),
    ("human", "Novel predictions\nover human+cRAP"),
)
CONVERSION_BAR_WIDTH = 0.5
CONVERSION_PANEL_MM = (plot_settings.preset_sizes["0.4"], 44.0)
CONVERSION_DOT_JITTER = 0.10
CONVERSION_DOT_SEED = 20260826


def _conversion_rows(output_root: Path, analysed: set[str]) -> pd.DataFrame:
    """Per (arm, run): prediction entries appended to the search space, and confirmed.

    Appended is counted from the run's own FASTA (headers carrying the prediction tag) and
    confirmed from its ``psm.tsv`` at 1% FDR, so the rate is per search-space ENTRY -- the
    collapsed unique peptides ``extend_fasta`` appended -- not per prediction row.
    """
    rows = []
    for arm, _ in CONVERSION_ARMS:
        arm_root = output_root / "verification" / "perrun" / arm
        for run in sorted(analysed):
            fasta = arm_root / run / f"{arm}.faa"
            psm = arm_root / run / "stool" / "psm.tsv"
            assert fasta.exists(), f"no {arm} search space for {run}; run dda_verification per-run"
            assert psm.exists(), f"no {arm} psm.tsv for {run}; the FragPipe search has not finished"
            appended = sum(1 for line in fasta.open() if line.startswith(f">{PREDS_PREDICTION_TAG}"))
            proteins = pd.read_csv(psm, sep="\t", usecols=["Protein"])["Protein"].fillna("")
            confirmed = int(proteins[proteins.str.startswith(PREDS_PREDICTION_TAG)].nunique())
            assert confirmed <= appended, f"{arm}/{run}: more confirmed entries than appended"
            rows.append({"arm": arm, "sample": run, "appended": appended, "confirmed": confirmed})
    return pd.DataFrame(rows)


def _draw_conversion(ax: mpl.axes.Axes, table: pd.DataFrame, label_pt: float) -> None:
    """One pooled-rate bar per arm, its denominator on the bar, per-run rates as dots."""
    rng = np.random.default_rng(CONVERSION_DOT_SEED)
    for x, (arm, _label) in enumerate(CONVERSION_ARMS):
        rows = table[table["arm"] == arm]
        appended, confirmed = int(rows["appended"].sum()), int(rows["confirmed"].sum())
        pooled = confirmed / appended
        ax.bar(x, pooled, width=CONVERSION_BAR_WIDTH, color=YIELD_ALPHANOVO_FILL, zorder=2)
        jitter = rng.uniform(-CONVERSION_DOT_JITTER, CONVERSION_DOT_JITTER, len(rows))
        ax.scatter(x + jitter, rows["confirmed"] / rows["appended"], s=2.5, color=TREE_INK, zorder=3, linewidths=0)
        ax.annotate(
            f"{pooled:.1%}\n{_fmt(confirmed)} of {_fmt(appended)}",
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
    label_axes(ax, xlabel="", ylabel="Appended entries confirmed")
    ax.tick_params(labelsize=label_pt)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="y", linewidth=0.3, alpha=0.35, zorder=0)
    ax.set_axisbelow(True)


def _prediction_conversion(output_root: Path, analysed: set[str], out_png: Path) -> None:
    """Export the conversion supplement and the per-run table behind it."""
    table = _conversion_rows(output_root, analysed)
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


@app.command()
def taxonomy(output_root: Path = DEFAULT_OUTPUT_ROOT) -> None:
    """Build the taxonomy overview composite and its per-sample supplement."""
    summary = output_root / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    pm_all = pd.read_parquet(output_root / "matches" / "peptide_matches.parquet")
    pm = _drop_excluded_arms(pm_all)
    # dda_verification.py reads analysis_runs.csv to choose which runs to search, so it has to
    # describe the arm-filtered predictions rather than the confirmed subset; otherwise the
    # searches would depend on their own output. Confirmation follows.
    analysis_runs = pm.groupby("sample").size().rename("total").reset_index()
    analysis_runs.to_csv(summary / "analysis_runs.csv", index=False)
    logger.info(f"Wrote {summary / 'analysis_runs.csv'}")

    # The additions comparison covers the analysed cohort, not the confirmed subset: both of
    # its arms are their own searches, so gating them on the preds confirmation would filter
    # one search with another.
    search_yield, yield_by_run = _search_yield(output_root, set(analysis_runs["sample"].astype(str)))
    yield_by_run.to_csv(summary / "fig5_search_yield_by_run.csv", index=False)
    pd.DataFrame([vars(search_yield)]).to_csv(summary / "fig5_search_yield.csv", index=False)
    logger.info(f"Wrote {summary / 'fig5_search_yield.csv'}")

    pm = _restrict_to_confirmed(pm, output_root.joinpath(*PREDS_SEARCH_DIR))
    microbial_norms = set(pm.loc[pm["microbial"], "norm"])
    lineages = _load_lineages(output_root / "reference" / "genomes-all_metadata.tsv")
    lca = _peptide_lca(
        output_root / "matches" / "rust" / "microbial_hits.tsv",
        _required_bag_hits(output_root, pm_all),
        lineages,
    )
    # microbial_hits.tsv covers every run, so drop peptides only ever seen in excluded runs.
    lca = lca[lca["norm"].isin(microbial_norms)].reset_index(drop=True)

    resolved = {rank: int(lca[rank].notna().sum()) for rank in TREE_RANKS}
    logger.info("peptides resolved per rank: " + ", ".join(f"{rank}={n:,}" for rank, n in resolved.items()))

    _taxonomy_overview(pm, search_yield, lca, summary / COMPOSITE_STEM)
    # The supplement needs the sample each row came from, which the composite's per-peptide
    # frame has already dropped, so it takes the joined rows rather than that frame.
    per_sample = pm.loc[pm["microbial"], ["sample", "norm"]].merge(lca, on="norm", how="left", validate="m:1")
    micro_lineages = _microbial_lineages(pm, lca)
    root = _build_taxonomy_tree(micro_lineages)
    _species_by_sample(per_sample, root, summary / "species_by_sample.png")
    _species_dotplot(per_sample, root, summary / "species_by_sample_dots.png")
    _taxonomy_sankey(micro_lineages, root, summary / "taxonomy_sankey.png")
    _prediction_conversion(output_root, set(analysis_runs["sample"].astype(str)), summary / "prediction_conversion.png")


if __name__ == "__main__":
    app()
