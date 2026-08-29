"""Shared output path, type sizes and colour palette for the plasma panel series."""

from pathlib import Path

from alphanovo.utils.figures.defaults import plot_settings

MAIN_SIZE_RATIOS = {"0.58": 0.58, "0.38": 0.38}
PANEL_SIZES_MM = {
    **plot_settings.preset_sizes,
    **{name: plot_settings.preset_sizes["double"] * ratio for name, ratio in MAIN_SIZE_RATIOS.items()},
}


def panel_size_mm(name: str, *, ratios: dict[str, float] | None = None) -> float:
    """Resolve one core or experiment-local size, with an optional figure-specific ratio."""
    sizes = PANEL_SIZES_MM
    if ratios is not None:
        assert all(0 < ratio <= 1 for ratio in ratios.values()), "a size ratio must lie in (0, 1]"
        sizes = {
            **sizes,
            **{key: plot_settings.preset_sizes["double"] * ratio for key, ratio in ratios.items()},
        }
    try:
        return sizes[name]
    except KeyError as error:
        raise ValueError(f"invalid panel size {name!r}") from error


# Shared type sizes. Y-axis labels remain larger than tick and x-axis labels so they stay readable
# when rotated at print size.
TITLE_SIZE = plot_settings.axes["label_size"]
X_LABEL_SIZE = plot_settings.font_sizes["small"]
Y_LABEL_SIZE = plot_settings.axes["label_size"]
TICK_LABEL_SIZE = plot_settings.font_sizes["small"]
# All panel commands and composites use one output directory.
DEFAULT_OUT_DIR = Path("runs/plasma/panels")
# Shared filename stem for the Figure 4 composite.
FIGURE_STEM = "fig4"
# Frozen sequence-match run shared by the unassigned-peptide panels and the origin donut.
SEQUENCE_MATCH_DIR = Path("runs/personal_proteome/publications/unassigned_peptides/sequence_matches")
ANALYSIS_DIR = Path("runs/plasma")
PARTIAL_ORIGIN_DIR = ANALYSIS_DIR / "partial_origins_resolved9"
VC_JUNCTION_MIRROR_DIR = ANALYSIS_DIR / "vc_junction_mirrors"

TEXT_COLOR = "#3f3f3f"
MUTED_TEXT_COLOR = "#6a747b"
# Gridlines are not data and remain visually distinct from every data colour.
GRID_COLOR = "#e6e6e6"
# Reference-proteome counts in the origin donut and origin panels.
CANONICAL_COLOR = "#8c98b0"
DARK_TRUNK_COLOR = "#5a6b78"
# The variant stratum, supplement panels only. Dark olive rather than #228833, which sat dE 25
# from the IGK green.
VARIANT_COLOR = "#775522"
# Blue belongs to AlphaNovo and to nothing else. Anything AlphaNovo-derived uses this; anything
# else must name its own colour.
ALPHANOVO_COLOR = "#4477AA"
# Each concept below has a distinct hue, with a minimum pairwise dE of 49. The neutral lightness
# ramp has a minimum dE of 15.
#
# IG public keeps teal so it still cannot be read as an AlphaNovo quantity.
IG_PUBLIC_COLOR = "#44bbaa"
# IG private keeps a warm hue, now clear of the IGL third of the locus stack.
IG_PRIVATE_COLOR = "#ff7755"
# Shared colour for the pseudo-reversed pool in the substitution-distance panel and for residues
# inferred incorrectly by the de novo model in the misread-family panel.
CHANCE_COLOR = "#bb4477"
UNASSIGNED_COLOR = "#BBBBBB"
# No fourth data neutral: a counted breakdown of the unassigned pool goes to the colour of the
# thing its categories name, CANONICAL_COLOR for a census of reference proteins.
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
# This ramp only distinguishes overlapping peptides within one track.
BCR_OVERLAP_PEPTIDE_COLORS = ("#225aa5", "#D55E00", "#009E73", "#CC79A7")
# Framework subregions use one neutral backdrop because every band is labelled in place.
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
