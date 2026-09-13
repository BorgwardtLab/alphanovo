"""Frozen screen data and cytometry traces used by Figure 6.

The shared provenance records the sources, selection rules and checksums.
Cytometry curves are digitized outlines; their gate fractions are quoted
from the supplied artwork, not calculated from per-event measurements.
"""

from pathlib import Path

import pandas as pd

FIGURE_DATA_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst")

INPUTS_DIR = FIGURE_DATA_DIR / "inputs"

SOURCE_DATA_PATH = INPUTS_DIR / "Source Data-1.xlsx"

ARTIFACTS_DIR = FIGURE_DATA_DIR / "outputs"

AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")

BINDER_LOG2FC_THRESHOLD = 0.3

RESIDUE_CLASSES = ("acidic", "polar uncharged", "special", "nonpolar", "hydrophobic", "basic")

RESIDUE_CLASS_HEX = {
    "acidic": "#e94745",
    "polar uncharged": "#6bbe51",
    "special": "#8c2d91",
    "nonpolar": "#a9aeac",
    "hydrophobic": "#4e554e",
    "basic": "#4276b6",
}

RESIDUE_CLASS_BY_RESIDUE = {
    **dict.fromkeys("DE", "acidic"),
    **dict.fromkeys("NQST", "polar uncharged"),
    **dict.fromkeys("CGP", "special"),
    **dict.fromkeys("AILMV", "nonpolar"),
    **dict.fromkeys("FWY", "hydrophobic"),
    **dict.fromkeys("HKR", "basic"),
}

TRACED_FLOW = {
    "library": {
        "path": INPUTS_DIR / "fig6_flow_library_traced.tsv",
        "order": ("- Library", "+ Library"),
        "fractions": {"- Library": "2.4%", "+ Library": "11.7%"},
        "gates": (3.213, 3.689),
        "decades": (1, 5),
        "replicates": "n = 2 per condition",
    },
    "pulsed": {
        "path": INPUTS_DIR / "fig6_flow_pulsed_traced.tsv",
        "order": ("Untreated", "ABL1 intORF (ILWPVEITL)"),
        "fractions": {},
        "gates": (3.744, 4.51),
        "decades": (1, 7),
        "replicates": "n = 3 per condition",
    },
}


def traced_flow(name: str) -> tuple[pd.DataFrame, dict]:
    """Read a digitized cytometry curve and its original gate annotations."""
    spec = TRACED_FLOW[name]
    return pd.read_csv(spec["path"], sep="\t"), spec


def library_screen(source_data: Path = SOURCE_DATA_PATH) -> pd.DataFrame:
    """Read the screen, retaining MPNST-sourced peptides without a canonical explanation.

    Exclude contaminants and canonical matches within two mass-equivalent
    substitutions, then rank the retained peptides by their mean response.

    Parameters
    ----------
    source_data : pathlib.Path
        Original EpiScan workbook.

    Returns
    -------
    pandas.DataFrame
        Screen values with a rank and binder flag for each retained peptide.
    """
    hits = pd.read_csv(INPUTS_DIR / "contaminant_hits.tsv", sep="\t")
    contaminants = set(hits.loc[hits["explained"], "Peptide"])
    provenance = pd.read_csv(INPUTS_DIR / "hl2ad_peptide_provenance.tsv", sep="\t")
    mpnst = set(provenance.loc[provenance["origin"] == "read off MPNST spectra", "Peptide"]) - contaminants
    screen = pd.read_excel(source_data, sheet_name="Fig. HL2a-d").rename(
        columns={
            "Peptide": "peptide",
            "Length": "length",
            "Rank": "rank",
            "weighted log2FC, rep1": "replicate_1",
            "weighted log2FC, rep2": "replicate_2",
            "weighted log2FC, average": "weighted_log2fc",
        }
    )
    screen["is_binder"] = screen["weighted_log2fc"] > BINDER_LOG2FC_THRESHOLD
    screen = screen[screen["peptide"].isin(mpnst)].copy()
    missing = mpnst - set(screen["peptide"])
    if missing:
        raise ValueError(f"{len(missing)} MPNST-sourced peptides are absent from the screen sheet")
    mapping = pd.read_csv(INPUTS_DIR / "universe_mass_equivalent.tsv", sep="\t")
    retained = (mapping["mapped"] != "CCLE.canonical") & ~mapping["uniprot_depth2"]
    screen = screen[screen["peptide"].isin(set(mapping.loc[retained, "Peptide"]))].copy()
    screen["rank"] = screen["weighted_log2fc"].rank(ascending=False, method="first").astype(int)
    return screen.sort_values("rank", ignore_index=True)


def binder_motifs(screen: pd.DataFrame, lengths: tuple[int, ...] = (9, 10, 11)) -> dict[int, list[str]]:
    """Group binding peptides by length for the motif logos."""
    binders = screen[screen["is_binder"]]
    return {length: binders.loc[binders["length"] == length, "peptide"].tolist() for length in lengths}
