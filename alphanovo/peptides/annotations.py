"""AlphaBase annotation metadata and peptide-site validation.

Reference residues follow the chemical catalogue independently of the model
vocabulary, including selenocysteine and pyrrolysine.
"""

import re
from dataclasses import dataclass, replace
from functools import cache
from typing import Literal

from alphabase.constants.aa import aa_formula
from alphabase.constants.modification import MOD_INFO_DICT, ModificationKeys

from alphanovo.constants.constants import MODIFICATION_ALIASES

RESIDUES = frozenset(aa_formula.index[aa_formula["smiles"].notna()])

_MASS_NUMBER = re.compile(r"[+-](?:\d+(?:\.\d*)?|\.\d+)")


@dataclass(frozen=True)
class Modification:
    """Modification mass and its allowed residue/terminal placement.

    Parameters
    ----------
    residue : str | None
        Required residue, or None for a residue-independent terminal group.
    mass_shift : float
        Incremental monoisotopic delta in Da.
    name : str
        Complete AlphaBase annotation name.
    position : {-1, 0, 1} or None
        Terminal constraint: 0 for independent N-term, 1 for first residue,
        -1 for C-term/last residue, or None for any matching residue.
    kind : {"unimod", "alphabase", "mass_delta"}
        UniMod-identified chemistry, named AlphaBase chemistry without an
        accession, or a supplied numeric delta.
    unimod_id : int | None
        Accession for ``unimod`` annotations; otherwise None.
    mass_shift_text : str | None
        Original signed number for ``mass_delta`` annotations; otherwise None.
    """

    residue: str | None
    mass_shift: float
    name: str
    position: Literal[-1, 0, 1] | None = None
    kind: Literal["unimod", "alphabase", "mass_delta"] = "alphabase"
    unimod_id: int | None = None
    mass_shift_text: str | None = None


def peptide_annotations(
    sequence: str, mods: str, sites: str, *, validate_terminal: bool = True
) -> list[tuple[str, int]]:
    """Validate the backbone and read annotations without dropping repeated sites.

    Parameters
    ----------
    sequence : str
        Nonempty unmodified sequence of supported amino-acid residues.
    mods : str
        Semicolon-separated modification names in AlphaBase format.
    sites : str
        Semicolon-separated matching sites: 0 for N-terminal, -1 for C-terminal,
        and one-based residue positions.
    validate_terminal : bool
        Require residue-specific terminal annotations at their named terminus.
        Disable when encoding stored labels at their supplied residue sites.

    Returns
    -------
    list[tuple[str, int]]
        Catalogue names or literal mass shifts and normalized sites, in input order.

    Raises
    ------
    ValueError
        If the backbone, modification identities, or sites are invalid.
    """
    if not sequence or any(residue not in RESIDUES for residue in sequence):
        raise ValueError(f"Unresolved reference residue sequence {sequence!r}")
    if not mods and not sites:
        return []
    if not mods or not sites:
        raise ValueError("Modification names and sites must both be supplied")
    names = [MODIFICATION_ALIASES.get(name, name) for name in mods.split(";")]
    raw_sites = sites.split(";")
    if len(names) != len(raw_sites):
        raise ValueError("Modification/site count differs")
    return [
        (name, normalize_modification_site(sequence, name, int(site), validate_terminal=validate_terminal))
        for name, site in zip(names, raw_sites, strict=False)
    ]


def normalize_modification_site(sequence: str, mod_name: str, site: int, *, validate_terminal: bool = True) -> int:
    """Normalize terminal aliases and validate a single annotation's placement.

    Parameters
    ----------
    sequence : str
        Unmodified residue sequence.
    mod_name : str
        AlphaBase annotation or explicit numeric mass delta.
    site : int
        AlphaBase site: 0 for N-terminal, -1 for C-terminal, or a one-based
        residue index.
    validate_terminal : bool
        Require residue-specific terminal annotations at their named terminus.
        Residue matching, site bounds, and terminal alias checks always apply.

    Returns
    -------
    int
        Canonical AlphaBase site, with residue-terminal aliases on the residue.
    """
    modification = modification_metadata(mod_name)
    residue = modification.residue
    site_matches_first_residue = site in (0, 1) and bool(sequence) and sequence[0] == residue
    site_matches_last_residue = site in (-1, len(sequence)) and bool(sequence) and sequence[-1] == residue
    site_matches_residue = 1 <= site <= len(sequence) and residue in (None, sequence[site - 1])

    match modification:
        case Modification(position=None) if site_matches_residue:
            return site
        case Modification(residue=None, position=0) if site == 0:
            return 0
        case Modification(residue=None, position=-1) if site == -1:
            return -1
        case Modification(position=1) if site_matches_first_residue:
            return 1
        case Modification(position=-1) if site_matches_last_residue:
            return len(sequence)
        case Modification(residue=str(), position=1 | -1) if not validate_terminal and site_matches_residue:
            return site
        case _:
            raise ValueError(f"Modification '{mod_name}' does not match site {site} of peptide '{sequence}'")


@cache
def modification_metadata(name: str) -> Modification:
    """Return catalogue metadata or the supplied numeric mass delta.

    Parameters
    ----------
    name : str
        Complete AlphaBase ``Name@Site`` annotation or numeric ``MassShift``.

    Returns
    -------
    Modification
        Explicit annotation kind, chemical mass and placement, with a catalogue
        accession or the supplied numeric text as appropriate.

    Raises
    ------
    ValueError
        If chemistry cannot be resolved or the site syntax is invalid.
    """
    mass_delta = _parse_mass_delta(name)
    if mass_delta is not None:
        site = _modification_from_alphabase(name, mass_delta)
        return replace(
            site,
            kind="mass_delta",
            mass_shift_text=name.partition("@")[0].removeprefix("MassShift:"),
        )
    catalogue_name = MODIFICATION_ALIASES.get(name, name)
    if catalogue_name not in MOD_INFO_DICT:
        raise ValueError(f"Unknown modification '{name}'")
    row = MOD_INFO_DICT[catalogue_name]
    site = _modification_from_alphabase(catalogue_name, float(row["mass"]))
    unimod_id = int(row["unimod_id"])
    if unimod_id == 0:
        return site
    if unimod_id > 0:
        return replace(
            site,
            kind="unimod",
            unimod_id=unimod_id,
        )
    raise ValueError(f"Invalid UniMod accession {unimod_id!r} for {name!r}")


def _parse_mass_delta(annotation: str) -> float | None:
    """Read a signed numeric mass delta in Da; return None for a catalogue name.

    The number must be a signed integer or decimal without an exponent. A numeric
    delta does not identify a catalogue modification or replace its supplied precision.

    Examples
    --------
    >>> from alphanovo.peptides.annotations import _parse_mass_delta
    >>> _parse_mass_delta("MassShift:+15.995@M")
    15.995
    >>> _parse_mass_delta("MassShift:-17.027@Any_N-term")
    -17.027
    >>> _parse_mass_delta("Oxidation@M") is None
    True
    """
    if not annotation.startswith("MassShift:"):
        return None
    number = annotation.partition("@")[0].removeprefix("MassShift:")
    if _MASS_NUMBER.fullmatch(number) is None:
        raise ValueError(f"Invalid mass delta: {annotation!r}")
    return float(number)


def _modification_from_alphabase(name: str, delta: float) -> Modification:
    """Read placement from an AlphaBase ``Name@Site`` annotation."""
    site = name.partition("@")[2]
    site_parts = site.split("^")
    residue = site_parts[0]
    residue_is_uppercase_letter = len(residue) == 1 and residue.isupper()

    match site_parts:
        case [_] if residue_is_uppercase_letter:
            return Modification(residue, delta, name)
        case [ModificationKeys.ANY_N_TERM | ModificationKeys.PROTEIN_N_TERM]:
            return Modification(None, delta, name, 0)
        case [ModificationKeys.ANY_C_TERM | ModificationKeys.PROTEIN_C_TERM]:
            return Modification(None, delta, name, -1)
        case ["Anywhere"]:
            return Modification(None, delta, name)
        case [_, ModificationKeys.ANY_N_TERM | ModificationKeys.PROTEIN_N_TERM]:
            return Modification(residue, delta, name, 1)
        case [_, ModificationKeys.ANY_C_TERM | ModificationKeys.PROTEIN_C_TERM]:
            return Modification(residue, delta, name, -1)
        case _:
            raise ValueError(f"Unknown modification site {site!r} in {name!r}")
