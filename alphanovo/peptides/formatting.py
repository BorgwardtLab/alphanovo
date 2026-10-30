"""ProForma formatting of AlphaBase peptide annotations."""

from decimal import Decimal

from pyteomics.proforma import GenericModification, UnimodModification, to_proforma

from alphanovo.peptides.annotations import (
    Modification,
    modification_metadata,
    peptide_annotations,
)


def format_sequence_with_mods(sequence: str, mods_str: str, mod_sites_str: str) -> str:
    """Format annotations as ProForma UniMod accessions or signed mass deltas.

    Multiple annotations at the same site are preserved. Named annotations
    without a UniMod accession are represented by their catalogue mass delta,
    losing their name. Supplied numeric deltas retain their original precision.

    Parameters
    ----------
    sequence : str
        Unmodified amino-acid sequence.
    mods_str : str
        Semicolon-separated modification names in AlphaBase format.
    mod_sites_str : str
        Semicolon-separated matching sites: 0 for N-terminal, -1 for C-terminal,
        and one-based residue positions.

    Returns
    -------
    str
        Peptide with UniMod tags for known accessions and mass deltas otherwise.
    """
    if not sequence and not mods_str and not mod_sites_str:
        return ""
    tags: dict[int, list[GenericModification | UnimodModification]] = {}
    for name, site in peptide_annotations(sequence, mods_str, mod_sites_str):
        tags.setdefault(site, []).append(_modification_tag(name))
    return to_proforma(
        [(residue, tags.get(site)) for site, residue in enumerate(sequence, start=1)],
        n_term=tags.get(0),
        c_term=tags.get(-1),
    )


def _modification_tag(name: str) -> GenericModification | UnimodModification:
    """Use registered accessions without inferring identities from numeric deltas."""
    modification = modification_metadata(name)
    match modification:
        case Modification(kind="unimod", unimod_id=int(accession)):
            return UnimodModification(accession)
        case Modification(kind="alphabase", mass_shift=delta):
            return GenericModification(f"{Decimal(str(delta)):+f}")
        case Modification(kind="mass_delta", mass_shift_text=str(delta_text)):
            return GenericModification(delta_text)
        case _:
            raise ValueError(f"Unsupported modification metadata {modification!r}")
