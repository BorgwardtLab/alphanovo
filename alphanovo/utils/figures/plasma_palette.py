"""Figure 4 colors coordinated with the AlphaNovo manuscript figures."""

from matplotlib.colors import to_hex

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import ORANGE, TEAL

TONES = {
    "blue": to_hex(BASELINE_COLORS["AlphaNovo"]),
    "teal": TEAL,
    "coral": ORANGE,
    "rose": "#B07D91",
    "mauve": "#8C85BE",
    "slate": "#8FA9BD",
    "sage": "#9BBEB0",
    "gray": "#D8DADD",
}

SEARCH_COLORS = {"reference": "#ABABAB", "alphanovo": TONES["blue"]}
PEPTIDE_COLORS = dict.fromkeys(("private", "public"), SEARCH_COLORS["alphanovo"])
CATEGORY_COLORS = {
    "canonical": SEARCH_COLORS["reference"],
    "reference": SEARCH_COLORS["reference"],
    "airr": TONES["teal"],
    "no_direct": TONES["gray"],
    "inferred_airr": TONES["rose"],
    "inferred_airr_fwr5": "#E5D5DC",
    "inferred_airr_fwr6": "#D4BAC5",
    "inferred_airr_fwr7": "#C49DAE",
    "inferred_airr_fwr8": "#B98A9E",
    "inferred_airr_fwr9_plus": TONES["rose"],
    "ncbi_ig": TONES["sage"],
    "ncbi_other": TONES["slate"],
    "ncbi_partial_ig": TONES["sage"],
    "ncbi_partial_other": TONES["slate"],
    "uniref90": TONES["mauve"],
    "partial_alignment": TONES["mauve"],
    "unassigned": TONES["gray"],
}
LOCUS_COLORS = dict.fromkeys(("IGH", "IGL", "IGK"), "#555555")
CDR_COLORS = dict.fromkeys(("CDR1", "CDR2", "CDR3"), "#C9C9C9")
FRAMEWORK_COLOR = "#ECEEEF"
