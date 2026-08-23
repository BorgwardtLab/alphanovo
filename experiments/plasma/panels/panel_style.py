"""Shared output path, type sizes and colour palette for the plasma panel series."""

from pathlib import Path

from alphanovo.utils.figures.defaults import plot_settings

# Type sizes by the role each one fills, one step below the name `plot_settings` gives them. Taken
# from the benchmark suite's main composite, which is value-identical to this family in its settings
# object and yet fits far more on a page: nothing on that figure renders at 7 pt. Its titles sit at
# 6, its tick labels and x axis labels at 5, and its y axis labels stay at 6. That is where its
# compactness comes from, so this family takes the same three sizes rather than a different palette
# of them.
#
# The y axis label keeps 6 pt on purpose. It is the one label that is rotated, and rotated 5 pt
# Arimo is the first thing on the page to stop being readable at print size.
TITLE_SIZE = plot_settings.axes["label_size"]
X_LABEL_SIZE = plot_settings.font_sizes["small"]
Y_LABEL_SIZE = plot_settings.axes["label_size"]
TICK_LABEL_SIZE = plot_settings.font_sizes["small"]
DEFAULT_OUT_DIR = Path("runs/plasma/panels")
# The manuscript panel set was re-rendered on the paired-DIA gated results, and lives in its own
# directory so a gated panel can never be confused with the pre-gate one beside it. This is the set
# the composite assembles and the report explains, so both read from here rather than from
# DEFAULT_OUT_DIR, which is where an individual panel command writes unless told otherwise.
GATED_PANEL_DIR = Path("runs/plasma/panels_gated")
# The frozen ladder run the unexplained-pool measurements and the origin donut's outer ring both
# read. It sits here rather than in one of the two panel modules because a second copy of the path
# is how a figure comes to draw a ring on one run and its evidence panels on another.
LADDER_DIR = Path("runs/plasma/unknown/mass_equiv")

TEXT_COLOR = "#3f3f3f"
MUTED_TEXT_COLOR = "#6a747b"
# Chrome, not data: gridlines sit behind the marks and appear in no key, so they have to stay off
# every data neutral. At #d7d7d7 they were dE 10.1 from UNEXPLAINED_COLOR, which put the pool's own
# pale bars in panels g and h on top of a line the same weight as themselves.
GRID_COLOR = "#e6e6e6"
# The reference proteome, wherever it is counted: the donut's coding-sequence wedge, the canonical
# stratum of every origin panel, and the proteins an anchored near miss sits on. Moved off #9aa7b1,
# which sat dE 10.8 from UNEXPLAINED_COLOR in the same donut and dE 2.8 from the antibody track's
# old FR4 shade two panels away. This figure can only carry three data neutrals -- reference
# proteome, reference-compatible, unexplained pool -- and at L* 63 / 44 / 76 they are >= dE 19
# apart, which is the whole reason the neutral axis is not allowed a fourth tenant.
CANONICAL_COLOR = "#8c98b0"
DARK_TRUNK_COLOR = "#5a6b78"
# The variant stratum, supplement panels only. Dark olive rather than #228833, which sat dE 25
# from the IGK green.
VARIANT_COLOR = "#775522"
# Blue belongs to AlphaNovo and to nothing else. Anything AlphaNovo-derived uses this; anything
# else must name its own colour. The rule is worth stating because the figure has three places a
# reader meets a strong hue in one glance -- AlphaNovo in panel a, IG public in the donut, IGH in
# the locus stacks -- and one hex across those three is three meanings.
ALPHANOVO_COLOR = "#4477AA"
# Every concept below is a hue of its own, held at least dE 49 from every other chromatic concept
# in the figure. That floor is deliberately far above the dE 15 the neutral ladder runs at: a
# lightness ramp reads at 19, but two fills of the same lightness differing only in hue -- the IGH
# wine against the null magenta, the IG public teal against the IGK green -- do not, and both of
# those pairs shipped before anyone measured them apart.
#
# IG public keeps teal so it still cannot be read as an AlphaNovo quantity.
IG_PUBLIC_COLOR = "#44bbaa"
# IG private keeps a warm hue, now clear of the IGL third of the locus stack.
IG_PRIVATE_COLOR = "#ff7755"
# What the evidence does not support, in both the places the main figure needs it: the bars of the
# pseudo-reversed pool in the distance ladder, and the residues a de novo call invented in the
# misread family. Those two look like two meanings and are one -- a fabricated pool and a fabricated
# residue are the same claim about the same kind of thing -- so they may share the hue, and every
# caption that names either as such stays true. What they must not do is drift apart into two
# magentas. Held dE 52 from IGH rather than the 15.6 it sat at when both carried a key two panels
# apart.
CHANCE_COLOR = "#bb4477"
UNEXPLAINED_COLOR = "#BBBBBB"
# No fourth data neutral. A counted breakdown of the unexplained pool goes to the colour of the
# thing its categories name -- CANONICAL_COLOR for a census of reference proteins -- because the
# three neutrals above already spend the separable range between GRID_COLOR and DARK_TRUNK_COLOR.
CONFIRMED_COLOR = "#009E73"
# Pinned, not aliased to GRID_COLOR: "unconfirmed" is a data meaning and must not move when the
# chrome above is retuned for legibility.
UNCONFIRMED_COLOR = "#d7d7d7"
OWNER_ABSENT_COLOR = "#c5cbd0"
# Deliberate alias, not a coincidence: paired-preparation marks and IG private never appear in the
# same panel (the prep-distance grid is a supplement), so they may share the hue. Do not "fix"
# this by inventing a new one.
PAIRED_PREP_COLOR = IG_PRIVATE_COLOR

BCR_PEPTIDE_COLOR = "#225aa5"
BCR_PEPTIDE_FACE_COLOR = "#bbdefb33"
BCR_OVERLAP_COLOR = "#F0E442"
# Independent of the meanings above: this ramp only has to separate overlapping peptides from each
# other within one track, so its members must not be aliased to the concept colours.
BCR_OVERLAP_PEPTIDE_COLORS = ("#225aa5", "#D55E00", "#009E73", "#CC79A7")
# The four framework subregions were a four-step grey ramp that encoded nothing: every track that
# draws them labels each band in place, and the steps cost the figure four neutrals sitting dE 2.8
# to 9.0 from the data greys and dE 4.6 from a gridline. One backdrop, lighter than every data
# neutral, leaves the CDR bands as the only marks in the track carrying a colour.
BCR_FRAMEWORK_COLOR = "#e9e9e9"
BCR_REGION_COLORS = {
    "framework": BCR_FRAMEWORK_COLOR,
    "fwr1": BCR_FRAMEWORK_COLOR,
    "fwr2": BCR_FRAMEWORK_COLOR,
    "fwr3": BCR_FRAMEWORK_COLOR,
    "fwr4": BCR_FRAMEWORK_COLOR,
    # Pale tints, not saturated fills: this track is a backdrop that writes its own band names, and
    # at full saturation CDR2 sat dE 18.6 from the IGL bars drawn on top of it in the same panel.
    # As tints they stay dE 44 from every concept colour while still reading as three named bands.
    "cdr1": "#f7e6a8",
    "cdr2": "#f9d3ad",
    "cdr3": "#f2c4c0",
    "uncertain": "#f7f7f7",
}
# The three loci stack inside one bar, so they are the pair set that needs the most room: purple,
# green and gold sit dE 137, 138 and 50 apart. IGH left the old wine because that wine sat dE 15.6
# from the pseudo-reversed null two panels down, and both carry a key.
BCR_LOCUS_COLORS = {"IGH": "#7744bb", "IGK": "#448811", "IGL": "#ccaa11"}
BCR_CATEGORY_COLORS = {"canonical_ig_constant": "#5e35b1", "canonical_ig_variable": "#1976d2"}
