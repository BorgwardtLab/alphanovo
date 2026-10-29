"""ProForma formatting of AlphaBase peptide annotations."""

from decimal import Decimal

from pyteomics.proforma import GenericModification, UnimodModification, to_proforma

from alphanovo.peptides.annotations import modification_metadata, peptide_annotations


def format_sequence_with_mods(sequence: str, mods_str: str, mod_sites_str: str) -> str:
    """Format annotations as ProForma UniMod accessions or signed mass deltas.

    Multiple annotations at the same site are preserved. Named annotations
    without a UniMod accession are represented by their catalogue mass delta,
    losing their name. Supplied numeric deltas retain their original precision.

    Parameters
    ----------
    sequence : str
        Unmodified amino-acid sequence.
    mods_str, mod_sites_str : str
        Semicolon-separated AlphaBase annotation names and matching sites.

    Returns
    -------
    str
        Peptide with UniMod tags for known accessions and mass deltas otherwise.
    """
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
    match modification.unimod_id:
        case None:
            delta = name.partition("@")[0].removeprefix("MassShift:")
            return GenericModification(delta)
        case int() as accession if accession > 0:
            return UnimodModification(accession)
        case 0:
            return GenericModification(f"{Decimal(str(modification.mass_shift)):+f}")
        case _:
            raise ValueError(f"Invalid UniMod accession {modification.unimod_id!r} for {name!r}")
