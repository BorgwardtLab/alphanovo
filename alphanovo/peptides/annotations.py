"""AlphaBase annotation metadata and peptide-site validation."""

import math
import re
from dataclasses import dataclass

from alphabase.constants.modification import MOD_INFO_DICT, ModificationKeys

from alphanovo.constants.constants import MODIFICATION_ALIASES

TERMINAL_SITES = frozenset(
    {
        ModificationKeys.ANY_N_TERM,
        ModificationKeys.PROTEIN_N_TERM,
        ModificationKeys.ANY_C_TERM,
        ModificationKeys.PROTEIN_C_TERM,
    }
)

_MASS_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


@dataclass(frozen=True)
class Modification:
    """Chemical annotation and its allowed residue/terminal placement.

    Parameters
    ----------
    residue : str | None
        Required residue, or None for a residue-independent terminal group.
    mass_shift : float
        Incremental monoisotopic delta in Da.
    name : str
        Complete AlphaBase annotation name.
    position : int | None
        Terminal constraint: 0 for independent N-term, 1 for first residue,
        -1 for C-term/last residue, or None for any matching residue.
    composition : str | None
        AlphaBase elemental composition, when known.
    unimod_id : int | None
        UniMod accession, when known.
    """

    residue: str | None
    mass_shift: float
    name: str
    position: int | None = None
    composition: str | None = None
    unimod_id: int | None = None


def peptide_annotations(sequence: str, mods: str, sites: str) -> list[tuple[str, int]]:
    """Read paired annotations without dropping repeated sites.

    Parameters
    ----------
    sequence : str
        Unmodified residue sequence.
    mods, sites : str
        Semicolon-separated AlphaBase annotations and corresponding sites.

    Returns
    -------
    list[tuple[str, int]]
        Supplied identities and normalized sites, in input order.
    """
    if not mods and not sites:
        return []
    if not mods or not sites:
        raise ValueError("Modification names and sites must both be supplied")
    names, raw_sites = mods.split(";"), sites.split(";")
    if len(names) != len(raw_sites):
        raise ValueError("Modification/site count differs")
    return [
        (name, normalize_modification_site(sequence, name, int(site)))
        for name, site in zip(names, raw_sites, strict=False)
    ]


def normalize_modification_site(sequence: str, mod_name: str, site: int) -> int:
    """Normalize terminal aliases and validate a single annotation's placement.

    Parameters
    ----------
    sequence : str
        Unmodified residue sequence.
    mod_name : str
        AlphaBase annotation or explicit numeric mass delta.
    site : int
        AlphaBase site: 0, -1, or a one-based residue index.

    Returns
    -------
    int
        Canonical AlphaBase site, with residue-terminal aliases on the residue.
    """
    modification = modification_metadata(mod_name)
    if modification.residue is None:
        if modification.position is None:
            if not 1 <= site <= len(sequence):
                raise ValueError(f"Modification '{mod_name}' requires a residue site")
            return site
        if site != modification.position:
            terminus = "N-terminal site 0" if modification.position == 0 else "C-terminal site -1"
            raise ValueError(f"Modification '{mod_name}' requires {terminus}")
    elif modification.position is not None:
        first_residue = modification.position == 1
        residue_site = 1 if first_residue else len(sequence)
        terminal_site = 0 if first_residue else -1
        site_matches_terminal = site in {terminal_site, residue_site}
        residue_matches = bool(sequence) and sequence[residue_site - 1] == modification.residue
        if not site_matches_terminal or not residue_matches:
            terminus = "first" if first_residue else "last"
            end = "N-terminus" if first_residue else "C-terminus"
            raise ValueError(
                f"Modification '{mod_name}' requires the {terminus} residue to be {modification.residue} at the {end}"
            )
        return residue_site
    elif site < 1 or site > len(sequence):
        raise ValueError(f"Modification '{mod_name}' does not match site {site}: outside peptide '{sequence}'")
    elif sequence[site - 1] != modification.residue:
        raise ValueError(
            f"Modification '{mod_name}' requires residue {modification.residue}; does not match site {site} of '{sequence}'"
        )
    return site


def modification_metadata(name: str) -> Modification:
    """Return catalogue metadata or the supplied numeric mass delta.

    Parameters
    ----------
    name : str
        Complete AlphaBase ``Name@Site`` annotation or numeric ``MassShift``.

    Returns
    -------
    Modification
        Chemical identity, delta, composition, UniMod accession, and placement.

    Raises
    ------
    ValueError
        If chemistry cannot be resolved or the site syntax is invalid.
    """
    mass_delta = _parse_mass_delta(name)
    if mass_delta is not None:
        return _modification_from_alphabase(name, mass_delta)
    catalogue_name = MODIFICATION_ALIASES.get(name, name)
    if catalogue_name not in MOD_INFO_DICT:
        raise ValueError(f"Unknown modification '{name}'")
    row = MOD_INFO_DICT[catalogue_name]
    site = _modification_from_alphabase(name, float(row["mass"]))
    return Modification(
        site.residue, site.mass_shift, name, site.position, str(row["composition"]), int(row["unimod_id"])
    )


def _parse_mass_delta(annotation: str) -> float | None:
    """Read a signed numeric mass delta in Da; return None for a catalogue name.

    The number may be an integer, decimal, or exponent. A numeric delta does
    not identify a catalogue modification or replace its supplied precision.

    Examples
    --------
    >>> from alphanovo.peptides.annotations import _parse_mass_delta
    >>> _parse_mass_delta("MassShift:+15.995@M")
    15.995
    >>> _parse_mass_delta("MassShift:-17.027@Any_N-term")
    -17.027
    >>> _parse_mass_delta("MassShift:+1e-9@M")
    1e-09
    >>> _parse_mass_delta("Oxidation@M") is None
    True
    """
    if not annotation.startswith("MassShift:"):
        return None
    number = annotation.partition("@")[0].removeprefix("MassShift:")
    if _MASS_NUMBER.fullmatch(number) is None or number[0] not in "+-":
        raise ValueError(f"Invalid mass delta: {annotation!r}")
    mass_delta = float(number)
    if not math.isfinite(mass_delta):
        raise ValueError(f"Nonfinite mass delta: {annotation!r}")
    return mass_delta


def _modification_from_alphabase(name: str, delta: float) -> Modification:
    """Read placement from an AlphaBase ``Name@Site`` annotation."""
    _, separator, site = name.partition("@")
    if not separator or not site:
        raise ValueError(f"Modification '{name}' requires @site")
    match site:
        case ModificationKeys.ANY_N_TERM | ModificationKeys.PROTEIN_N_TERM:
            return Modification(None, delta, name, 0)
        case ModificationKeys.ANY_C_TERM | ModificationKeys.PROTEIN_C_TERM:
            return Modification(None, delta, name, -1)
        case "Anywhere":
            return Modification(None, delta, name)
        case _ if "^" in site:
            residue, terminus = site.split("^", 1)
            if terminus not in TERMINAL_SITES:
                raise ValueError(f"Unknown modification site '{site}'")
            position = 1 if terminus in {ModificationKeys.ANY_N_TERM, ModificationKeys.PROTEIN_N_TERM} else -1
            return Modification(residue, delta, name, position)
        case _:
            if len(site) != 1 or not site.isupper():
                raise ValueError(f"Unknown modification site '{site}'")
            return Modification(site, delta, name)
