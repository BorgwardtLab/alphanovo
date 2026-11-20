"""Figure 4 and S10 colours on the shared manuscript palette.

Reference and AlphaNovo searches take the shared ``MUTED`` and ``BLUE`` that Figures 3, 5 and 6
use for the same populations. Framework-support tiers are tints of one rose tone, lighter for
fewer supported residues.
"""

from alphanovo.utils.figures.colors import BLUE, LIGHT_GREY, MUTED, TEAL, tint

TONES = {
    "teal": TEAL,
    "rose": "#B07D91",
    "mauve": "#8C85BE",
    "slate": "#8FA9BD",
    "sage": "#9BBEB0",
    "gray": "#D8DADD",
}
FRAMEWORK_SUPPORT_TINTS = {5: 0.7, 6: 0.5, 7: 0.3, 8: 0.1}

SEARCH_COLORS = {"reference": MUTED, "alphanovo": BLUE}
CATEGORY_COLORS = {
    "canonical": SEARCH_COLORS["reference"],
    "reference": SEARCH_COLORS["reference"],
    "airr": TONES["teal"],
    "no_direct": TONES["gray"],
    "inferred_airr": TONES["rose"],
    **{
        f"inferred_airr_fwr{support}": tint(TONES["rose"], fraction)
        for support, fraction in FRAMEWORK_SUPPORT_TINTS.items()
    },
    "inferred_airr_fwr9_plus": TONES["rose"],
    "ncbi_ig": TONES["sage"],
    "ncbi_other": TONES["slate"],
    "partial_alignment": TONES["mauve"],
    "unassigned": TONES["gray"],
}
LOCUS_COLORS = dict.fromkeys(("IGH", "IGL", "IGK"), "#555555")
CDR_COLORS = dict.fromkeys(("CDR1", "CDR2", "CDR3"), "#C9C9C9")
FRAMEWORK_COLOR = LIGHT_GREY
