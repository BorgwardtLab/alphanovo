"""Paths and config for the peptide-prism pipeline (single source of truth).

Inputs are under the read-only ``pool-mann-projects``; outputs under the ignored
shared ``figure_data`` area. Override any path with the matching env var.
"""

from __future__ import annotations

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

# The plasma keys name two different de novo models over the SAME 18 acquisitions and the
# same 48,614 spectra per donor, so they are swappable but never comparable. `plasma_lab`
# is the June 2026 comp02_peptdeep_retrained_2pp set and is superseded; it is kept only so
# the June reference and -var runs stay reproducible. Anything quoted must come from
# `plasma_mleb`, the mleb_05396 checkpoint.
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
    "plasma_mleb": (
        Path(
            os.environ.get(
                "PRISM_PLASMA_MLEB",
                "/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_mleb_05396/plasma_anyion",
            )
        ),
        False,
    ),
}
A375_VCF = PROJECTS / "MaxZ/WES/A375/results/Mutect2/A375.Tumor.Mutect2.vcf"
# COHORT PAIRING (default, unless otherwise specified): the plasma Lab_cohort donor
# Ind_i and the P1044 WGS sample s_i are the SAME individual -- Ind_i = s_i, 1:1 by
# identity. (s04 is absent, so Ind4 has no WGS; s19 has no plasma.)
# Per-patient VCF: PLASMA_LAB_WGS_DIR/sNN/results/Mutect2/sNN.Tumor.Mutect2.vcf
PLASMA_LAB_WGS_DIR = PROJECTS / "MaxZ/WGS/WGS_cohort"

A375_CAT = "CDS,UTR5,OffFrame,UTR3,Substitution,Frameshift,ncRNA,CDSintoIntron,OtherIntoIntron,Intronic,Intergenic"
PLASMA_CAT = "CDS,UTR5,OffFrame,UTR3,ncRNA,CDSintoIntron,OtherIntoIntron,Intronic,Intergenic"
# Plasma personalized (-var) run keeps the variant categories.
PLASMA_VAR_CAT = (
    "CDS,UTR5,OffFrame,UTR3,Substitution,Frameshift,ncRNA,CDSintoIntron,OtherIntoIntron,Intronic,Intergenic"
)
# Plasma run that also searches the donor's own antibody repertoire through `-extra`.
# `Extra` sits where PRISM's own default priority puts it, after the intron-adjacent
# categories and before Intronic/Intergenic (Prism.java `defaultCategories`): a peptide
# that is really coding should still be called CDS, but a repertoire match beats a
# coincidental hit in the vastly larger non-coding search space. `-cat` is an ordered
# list and PRISM only searches what it names, so omitting `Extra` silently discards
# every IG hit.
PLASMA_IG_CAT = "CDS,UTR5,OffFrame,UTR3,ncRNA,CDSintoIntron,OtherIntoIntron,Extra,Intronic,Intergenic"

# Antibody repertoires for the plasma cohort: IgBLAST AIRR tables in, one protein FASTA
# per donor out. See airr_to_fasta for the sample_SNN <-> Ind_n pairing.
PLASMA_IGBLAST_DIR = Path(
    os.environ.get(
        "PRISM_IGBLAST_DIR",
        "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/igblast_fulldepth",
    )
)

LEN = {"a375": (8, 15), "plasma": (8, 25)}

OUTPUT_DIR = Path(os.environ.get("PRISM_OUTPUT", "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism"))
PEAKS_DIR = OUTPUT_DIR / "peaks_csv"
PRISM_DIR = OUTPUT_DIR / "prism"
TABLES_DIR = OUTPUT_DIR / "tables"
A375_HLA = OUTPUT_DIR / "a375.hla"
IG_FASTA_DIR = OUTPUT_DIR / "plasma_ig_fasta"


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
