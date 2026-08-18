"""Shared output path and colour palette for the plasma panel series."""

from pathlib import Path

DEFAULT_OUT_DIR = Path("runs/peptide_prism/plasma_panels")

TEXT_COLOR = "#3f3f3f"
MUTED_TEXT_COLOR = "#6a747b"
GRID_COLOR = "#d7d7d7"
CANONICAL_COLOR = "#9aa7b1"
DARK_TRUNK_COLOR = "#5a6b78"
VARIANT_COLOR = "#228833"
IG_PUBLIC_COLOR = "#4477AA"
IG_PRIVATE_COLOR = "#EE6677"
CHANCE_COLOR = "#AA3377"
GENOME_CDS_COLOR = "#66CCEE"
PRIVATE_VARIANT_COLOR = "#CCBB44"
UNEXPLAINED_COLOR = "#BBBBBB"
CONFIRMED_COLOR = "#009E73"
UNCONFIRMED_COLOR = GRID_COLOR
OWNER_ABSENT_COLOR = "#c5cbd0"
PAIRED_PREP_COLOR = IG_PRIVATE_COLOR

BCR_PEPTIDE_COLOR = "#225aa5"
BCR_PEPTIDE_FACE_COLOR = "#bbdefb33"
BCR_OVERLAP_COLOR = "#F0E442"
BCR_OVERLAP_PEPTIDE_COLORS = ("#225aa5", "#D55E00", "#009E73", "#CC79A7")
BCR_REGION_COLORS = {
    "framework": "#c6d1d8",
    "fwr1": "#d9e1e5",
    "fwr2": "#c6d1d8",
    "fwr3": "#aab9c1",
    "fwr4": "#91a5af",
    "cdr1": "#f4d35e",
    "cdr2": "#f28e2b",
    "cdr3": "#d64a3a",
    "uncertain": "#eceff1",
}
BCR_LOCUS_COLORS = {"IGH": "#0072B2", "IGK": "#009E73", "IGL": "#D55E00"}
BCR_CATEGORY_COLORS = {"canonical_ig_constant": "#5e35b1", "canonical_ig_variable": "#1976d2"}
