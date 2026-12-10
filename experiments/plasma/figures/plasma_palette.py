"""Figure 4 and S10 colours on the shared manuscript palette.

Reference and AlphaNovo searches take the ``search_yield.SOURCES`` colours that Figures 3, 5 and 6
use for the same populations. Framework-support tiers are tints of one rose tone, lighter for
fewer supported residues.
"""

from alphanovo.utils.figures import colors
from alphanovo.utils.figures.search_yield import SOURCES

FRAMEWORK_SUPPORT_TINTS = {5: 0.7, 6: 0.5, 7: 0.3, 8: 0.1}

SEARCH_COLORS = dict(SOURCES)
CATEGORY_COLORS = {
    "canonical": SEARCH_COLORS["reference"],
    "variant_isoform": colors.HIGHLIGHT_COLORS["low"],
    "airr": colors.TEAL,
    "no_direct": colors.PALE_GREY,
    "inferred_airr": colors.ROSE,
    **{
        f"inferred_airr_fr{support}": colors.tint(colors.ROSE, fraction)
        for support, fraction in FRAMEWORK_SUPPORT_TINTS.items()
    },
    "inferred_airr_fr9_plus": colors.ROSE,
    "ncbi_ig": colors.SAGE,
    "ncbi_other": colors.SLATE,
    "partial_alignment": colors.MAUVE,
    "unassigned": colors.PALE_GREY,
}
LOCUS_COLOR = colors.DARK_GREY
CDR_COLOR = colors.MID_GREY
FRAMEWORK_COLOR = colors.LIGHT_GREY
