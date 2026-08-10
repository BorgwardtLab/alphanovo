"""Paths and config for the peptide-prism pipeline (single source of truth).

Inputs are under the read-only ``pool-mann-projects``; outputs under the ignored
shared ``figure_data`` area. Override any path with the matching env var.
"""

import os
from pathlib import Path

PROJECTS = Path(os.environ.get("PRISM_PROJECTS", "/fs/pool/pool-mann-projects"))
TOOLS_BIN = Path(os.environ.get("PRISM_TOOLS_BIN", "/fs/pool/pool-hartout/alphanovo/tools/bin"))
GEDI = TOOLS_BIN / "gedi"
GENOME = os.environ.get("PRISM_GENOME", "h.ens110")
XMX = os.environ.get("PRISM_XMX", "60G")
NETMHCPAN = Path(
    os.environ.get(
        "PRISM_NETMHCPAN",
        "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netmhcpan4.2/netMHCpan-4.2/Linux_x86_64/bin/netMHCpan-4.2",
    )
)

INPUTS = {
    "a375_dda": (PROJECTS / "Maria_Wahle/Projects/deNovo/DDA/alphanovo", True),
    "a375_dia": (PROJECTS / "Maria_Wahle/Projects/deNovo/narrow_window_DIA/alphanovo", False),
    "plasma_dda": (PROJECTS / "Johannes/Plasma_BCR/alphanovo", False),
    "plasma_lab": (
        PROJECTS
        / "Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA"
        / "alphanovo_multislope_fragann_comp02_peptdeep_retrained_2pp",
        False,
    ),
}
A375_VCF = PROJECTS / "MaxZ/WES/A375/results/Mutect2/A375.Tumor.Mutect2.vcf"
# Plasma donor ``Ind_i`` and WGS sample ``s_i`` identify the same individual and
# pair one-to-one. Sample s04 is absent, so Ind4 has no WGS; s19 has no plasma.
PLASMA_LAB_WGS_DIR = PROJECTS / "MaxZ/WGS/WGS_cohort"

A375_CAT = "CDS,UTR5,OffFrame,UTR3,Substitution,Frameshift,ncRNA,CDSintoIntron,OtherIntoIntron,Intronic,Intergenic"
PLASMA_CAT = "CDS,UTR5,OffFrame,UTR3,ncRNA,CDSintoIntron,OtherIntoIntron,Intronic,Intergenic"
PLASMA_VAR_CAT = (
    "CDS,UTR5,OffFrame,UTR3,Substitution,Frameshift,ncRNA,CDSintoIntron,OtherIntoIntron,Intronic,Intergenic"
)

LEN = {"a375": (8, 15), "plasma": (8, 25)}

OUTPUT_DIR = Path(os.environ.get("PRISM_OUTPUT", "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism"))
PEAKS_DIR = OUTPUT_DIR / "peaks_csv"
PRISM_DIR = OUTPUT_DIR / "prism"
TABLES_DIR = OUTPUT_DIR / "tables"
A375_HLA = OUTPUT_DIR / "a375.hla"


def find_predictions(key: str) -> list[Path]:
    """Return the AlphaNovo prediction CSVs for an input key (recursive if needed).

    Excludes ``confidence_*`` summary CSVs. Raises if none are found (no silent
    empty cohorts).

    Parameters
    ----------
    key : str
        A key of :data:`INPUTS`.

    Returns
    -------
    list[Path]
        Sorted prediction-CSV paths.
    """
    root, recursive = INPUTS[key]
    it = root.rglob("*_predictions.csv") if recursive else root.glob("*_predictions.csv")
    files = sorted(p for p in it if not p.name.startswith("confidence_"))
    if not files:
        raise FileNotFoundError(f"No *_predictions.csv under {root} (key={key})")
    return files
