"""Locations and fixed parameters for the MPNST Peptide-PRISM search.

The cohort contains HLA-I spectra from the NF90-8, S462, and ST88-14 tumour
cell lines plus the unattributed D1/D2 acquisitions. AlphaNovo predictions come
from the ``no_pxd006939_ptm_holdout`` checkpoint; they must not be mixed with
the older ``mleb_05396`` output because 32% of confident MPNST calls differ.
"""

import os
from pathlib import Path

COHORT = "mpnst_holdout"
PREDICTIONS_DIR = Path(
    os.environ.get(
        "PRISM_MPNST_HOLDOUT",
        "/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_no_pxd006939_ptm_holdout/mpnst",
    )
)
LENGTH_BOUNDS = (8, 15)
CATEGORIES = "CDS,UTR5,OffFrame,UTR3,Substitution,Frameshift,ncRNA,CDSintoIntron,OtherIntoIntron,Intronic,Intergenic"

OUTPUT_DIR = Path(
    os.environ.get(
        "PRISM_OUTPUT",
        "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism",
    )
)
PEAKS_DIR = OUTPUT_DIR / "peaks_csv" / COHORT


def find_predictions() -> list[Path]:
    """Return the MPNST AlphaNovo prediction CSVs.

    Returns
    -------
    list[Path]
        Sorted prediction paths, excluding confidence-summary CSVs.

    Raises
    ------
    FileNotFoundError
        If the configured MPNST directory contains no prediction CSVs.
    """
    files = sorted(
        path for path in PREDICTIONS_DIR.glob("*_predictions.csv") if not path.name.startswith("confidence_")
    )
    if not files:
        raise FileNotFoundError(f"No *_predictions.csv under {PREDICTIONS_DIR} (cohort={COHORT})")
    return files
