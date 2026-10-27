"""Lossless formatting of AlphaBase peptide annotations."""

from pyteomics.proforma import GenericModification, to_proforma

from alphanovo.peptides.annotations import peptide_annotations


def format_sequence_with_mods(sequence: str, mods_str: str, mod_sites_str: str) -> str:
    """Format supplied modification annotations as ProForma tags.

    Multiple annotations at the same site are preserved.

    Parameters
    ----------
    sequence : str
        Unmodified amino-acid sequence.
    mods_str, mod_sites_str : str
        Semicolon-separated AlphaBase annotation names and matching sites.

    Returns
    -------
    str
        Peptide with every named modification or numeric mass delta retained.
    """
    tags: dict[int, list[GenericModification]] = {}
    for name, site in peptide_annotations(sequence, mods_str, mod_sites_str):
        tag = name.partition("@")[0] if name.startswith("MassShift:") else name
        tags.setdefault(site, []).append(GenericModification(tag))
    return to_proforma(
        [(residue, tags.get(site)) for site, residue in enumerate(sequence, start=1)],
        n_term=tags.get(0),
        c_term=tags.get(-1),
    )
