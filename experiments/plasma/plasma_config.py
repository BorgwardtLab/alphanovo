"""Scientific configuration shared by the plasma analyses."""

from pathlib import Path

DIA_COHORT_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/lab_cohort_jbd_epoch08_per_run")

MIN_RESOLVED_RESIDUES = 9
DONORS = tuple(f"Ind{index}" for index in range(1, 19))
PERSONAL_ORIGINS_DIRECTORY = "personal_origins_resolved9"
VC_JUNCTION_MIRROR_PEPTIDES = (
    "GTPVTVSSASPTSPK",
    "WGQGTLVAVSSASTK",
    "GATVTVSSAPTK",
    "KLTVLGQPK",
)
VC_JUNCTION_MIRROR_COUNT = len(VC_JUNCTION_MIRROR_PEPTIDES)
DONOR_INDICES = tuple(range(1, len(DONORS) + 1))
N_DONORS = len(DONORS)
