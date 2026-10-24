"""Frozen screen measurements and residue classes for Figure 6."""

from pathlib import Path

import pandas as pd

from alphanovo.utils.mass_equivalent import STANDARD_AMINO_ACIDS

AMINO_ACIDS = tuple(sorted(STANDARD_AMINO_ACIDS))

EXAMPLE_PEPTIDE = "ILWPVEITL"

RESIDUE_CLASSES = ("acidic", "polar uncharged", "special", "nonpolar", "hydrophobic", "basic")

RESIDUE_CLASS_BY_RESIDUE = {
    **dict.fromkeys("DE", "acidic"),
    **dict.fromkeys("NQST", "polar uncharged"),
    **dict.fromkeys("CGP", "special"),
    **dict.fromkeys("AILMV", "nonpolar"),
    **dict.fromkeys("FWY", "hydrophobic"),
    **dict.fromkeys("HKR", "basic"),
}


def library_screen(
    source_data: Path, contaminant_hits: Path, peptide_origins: Path, source_mapping: Path, binder_threshold: float
) -> pd.DataFrame:
    """Read the screen, retaining MPNST-sourced peptides without a canonical explanation.

    Exclude contaminants and canonical matches within two mass-equivalent
    substitutions, then rank the retained peptides by their mean response."""
    hits = pd.read_csv(contaminant_hits, sep="\t")
    contaminants = set(hits.loc[hits["explained"], "Peptide"])
    provenance = pd.read_csv(peptide_origins, sep="\t")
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
    screen["is_binder"] = screen["weighted_log2fc"] > binder_threshold
    screen = screen[screen["peptide"].isin(mpnst)].copy()
    missing = mpnst - set(screen["peptide"])
    if missing:
        raise ValueError(f"{len(missing)} MPNST-sourced peptides are absent from the screen sheet")
    mapping = pd.read_csv(source_mapping, sep="\t")
    missing_mapping = set(screen.peptide) - set(mapping.Peptide)
    if missing_mapping:
        raise ValueError(f"Source mapping missing assay sequences: {sorted(missing_mapping)}")
    retained = (mapping["mapped"] != "CCLE.canonical") & ~mapping["uniprot_depth2"]
    screen = screen[screen["peptide"].isin(set(mapping.loc[retained, "Peptide"]))].copy()
    screen["rank"] = screen["weighted_log2fc"].rank(ascending=False, method="first").astype(int)
    return screen.sort_values("rank", ignore_index=True)


def binder_nonamers(screen: pd.DataFrame) -> list[str]:
    """Return the binding nonamers used by the displayed motif."""
    return screen.loc[screen.is_binder & screen.length.eq(9), "peptide"].tolist()
