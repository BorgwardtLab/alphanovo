"""Inclusive IMGT positions for antibody framework and complementarity-determining regions."""

REGIONS = (
    ("FR1", 1, 26),
    ("CDR1", 27, 38),
    ("FR2", 39, 55),
    ("CDR2", 56, 65),
    ("FR3", 66, 104),
    ("CDR3", 105, 117),
    ("FR4", 118, 128),
)

LOCUS_BY_CHAIN = {"H": "IGH", "K": "IGK", "L": "IGL"}

PAIR_COLUMNS = (
    "locus",
    "cdr",
    "left_framework_region",
    "left_sequence_aa",
    "right_framework_region",
    "right_sequence_aa",
    "read_count",
    "donor_count",
    "donors",
)
AIRR_REGION_COLUMNS = (
    "fwr1_aa",
    "cdr1_aa",
    "fwr2_aa",
    "cdr2_aa",
    "fwr3_aa",
    "cdr3_aa",
    "fwr4_aa",
)
