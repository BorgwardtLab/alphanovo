"""Parse peptide annotations while preserving names and numeric mass deltas."""

import re
from functools import cache

from alphabase.constants.modification import MOD_DF, ModificationKeys

from alphanovo.constants.constants import AMINO_ACIDS, MODIFICATION_ALIASES
from alphanovo.peptides.annotations import (
    _MASS_NUMBER,
    Modification,
    modification_metadata,
    normalize_modification_site,
)


def parse_modified_sequence(sequence: str, *, allow_charge: bool = False) -> tuple[str, list[str], list[int], int]:
    """Parse annotations without inferring chemical identity from numeric deltas.

    Parameters
    ----------
    sequence : str
        Bare, parenthesized or bracketed deltas, names, UniMod IDs, and explicit
        MassShift annotations. Repeated tags retain order and multiplicity.
    allow_charge : bool
        Accept a positive /charge suffix used by some external predictions.

    Returns
    -------
    tuple[str, list[str], list[int], int]
        Backbone, annotation names, AlphaBase sites, and residue count. Numeric
        spellings are preserved in MassShift annotations.

    Raises
    ------
    ValueError
        If syntax, a modification name, or its placement cannot be resolved.
    """
    start = len(sequence) - len(sequence.lstrip())
    stop = len(sequence.rstrip())
    if allow_charge:
        charge_suffix = re.search(r"/[1-9]\d*$", sequence[start:stop])
        if charge_suffix:
            stop = start + charge_suffix.start()
    return _PeptideParser(sequence, start, stop).parse()


class _PeptideParser:
    """Scan one peptide with an explicit cursor and terminal-placement state."""

    def __init__(self, text: str, start: int, stop: int) -> None:
        self.text = text
        self.start = start
        self.stop = stop
        self.cursor = start
        self.residues: list[str] = []
        self.annotations: list[tuple[int, str, int]] = []
        self.c_terminal = False
        self.previous_number = False

    def parse(self) -> tuple[str, list[str], list[int], int]:
        while self.cursor < self.stop:
            character = self.text[self.cursor]
            character_is_residue = character in AMINO_ACIDS
            character_starts_annotation = character in "[(+-." or character.isdecimal()
            separator_is_terminal = character == "-" and self.is_terminal_separator()

            match character:
                case _ if character_is_residue:
                    self.read_residue()
                case "-" if separator_is_terminal:
                    self.read_separator()
                case _ if character_starts_annotation:
                    self.read_annotation()
                case _:
                    raise self.error(f"Unsupported syntax: {self.text[self.cursor :]!r}")
        backbone = "".join(self.residues)
        if not backbone and self.start < self.stop:
            raise self.error("Modification without a peptide")
        names, sites = [], []
        for raw_site, value, position in self.annotations:
            try:
                name, site = _resolve_annotation(backbone, raw_site, value)
            except ValueError as error:
                error.add_note(f"Invalid sequence format: {self.text!r} at character {position}")
                raise
            names.append(name)
            sites.append(site)
        return backbone, names, sites, len(backbone)

    def read_residue(self) -> None:
        if self.c_terminal:
            raise self.error("Trailing content after a C-terminal tag")
        self.residues.append(self.text[self.cursor])
        self.cursor += 1
        self.previous_number = False

    def is_terminal_separator(self) -> bool:
        next_character = self.text[self.cursor + 1 : self.cursor + 2]
        starts_number = next_character.isdigit() or next_character == "."
        return not starts_number

    def read_separator(self) -> None:
        if self.text[self.cursor + 1 : self.cursor + 2] == "-":
            raise self.error("Repeated terminal separator")
        self.c_terminal = bool(self.residues)
        self.cursor += 1
        self.previous_number = False
        if self.cursor == self.stop:
            if self.residues:
                raise self.error("Trailing terminal separator")
            return
        if self.c_terminal and self.text[self.cursor] not in "[(":
            raise self.error("C-terminal separator requires a tag")

    def read_annotation(self) -> None:
        start = self.cursor
        character = self.text[start]
        if self.previous_number and character in ".0123456789":
            raise self.error("Malformed numeric annotation")
        values, self.cursor = _read_tag(self.text, self.cursor)
        self.previous_number = character not in "[("
        site = -1 if self.c_terminal else len(self.residues)
        self.annotations.extend((site, value, start) for value in values)

    def error(self, message: str, position: int | None = None) -> ValueError:
        position = self.cursor if position is None else position
        return _syntax_error(self.text, position, message)


def _read_tag(text: str, cursor: int) -> tuple[list[str], int]:
    """Read one bracketed tag or bare delta and return values plus the next cursor.

    Examples
    --------
    >>> from alphanovo.peptides.parsing import _read_tag
    >>> _read_tag("M+15.995PEP", 1)
    (['+15.995'], 8)
    >>> _read_tag("[+43.006-17.027]QPEP", 0)
    (['+43.006', '-17.027'], 16)
    >>> _read_tag("K[Label:13C(6)15N(2)+Acetyl]PEP", 1)[0]
    ['Label:13C(6)15N(2)+Acetyl']
    """
    character = text[cursor]
    number_match = _MASS_NUMBER.match(text, cursor)
    match character:
        case "[" | "(":
            return _read_bracketed_tag(text, cursor)
        case _ if number_match is not None:
            return [number_match.group()], number_match.end()
        case _:
            raise _syntax_error(text, cursor, f"Unsupported syntax: {text[cursor:]!r}")


def _read_bracketed_tag(text: str, cursor: int) -> tuple[list[str], int]:
    """Read balanced delimiters without splitting isotope notation inside names."""
    start = cursor
    opening = text[start]
    closing = "]" if opening == "[" else ")"
    depth = 1
    cursor += 1
    while cursor < len(text) and depth:
        character = text[cursor]
        if character == opening:
            depth += 1
        elif character == closing:
            depth -= 1
        cursor += 1
    if depth:
        raise _syntax_error(text, start, "Unclosed modification delimiter")
    value = text[start + 1 : cursor - 1]
    if not value or value != value.strip():
        raise _syntax_error(text, start, "Empty or padded modification tag")
    has_unsupported_metadata = "|" in value or "#" in value
    if has_unsupported_metadata:
        raise _syntax_error(text, start, "Tag alternatives, metadata and localization groups cannot be represented")
    values = _split_mass_deltas(value)
    return ([value] if values is None else values), cursor


def _split_mass_deltas(value: str) -> list[str] | None:
    """Split an entirely numeric tag, keeping exponent signs within their number.

    Examples
    --------
    >>> from alphanovo.peptides.parsing import _split_mass_deltas
    >>> _split_mass_deltas("+43.006-17.027")
    ['+43.006', '-17.027']
    >>> _split_mass_deltas("+1e-9")
    ['+1e-9']
    >>> _split_mass_deltas("Label:13C(6)15N(2)+Acetyl") is None
    True
    """
    values = []
    cursor = 0
    while cursor < len(value):
        number = _MASS_NUMBER.match(value, cursor)
        needs_separator = bool(values) and value[cursor] not in "+-"
        if number is None or needs_separator:
            return None
        values.append(number.group())
        cursor = number.end()
    return values or None


def _resolve_annotation(backbone: str, site: int, value: str) -> tuple[str, int]:
    """Convert a parsed tag to a modification name and validated AlphaBase site.

    Numeric tags retain their supplied delta as ``MassShift``; named tags are
    resolved for the residue or terminus.
    """
    site_is_residue = 1 <= site <= len(backbone)

    match site:
        case 0:
            residue = backbone[0]
            location = ModificationKeys.ANY_N_TERM
        case -1:
            residue = backbone[-1]
            location = ModificationKeys.ANY_C_TERM
        case int() if site_is_residue:
            residue = backbone[site - 1]
            location = residue
        case _:
            raise ValueError(f"Unknown annotation site {site!r} for peptide {backbone!r}, annotation {value!r}")
    boundary = ("n" if site in (0, 1) else "") + ("c" if site in (-1, len(backbone)) and site != 0 else "")
    if _MASS_NUMBER.fullmatch(value):
        number = value if value[0] in "+-" else "+" + value
        value = "MassShift:" + number
    if value.startswith("MassShift:"):
        name = value if "@" in value else f"{value}@{location}"
    else:
        name = _resolve_name(value, residue, boundary, terminal=site in (0, -1))
        metadata = modification_metadata(name)
        annotation_is_unrestricted = metadata.residue is None and metadata.position is None
        if annotation_is_unrestricted and site == 0:
            site = 1
    return name, normalize_modification_site(backbone, name, site)


@cache
def _resolve_name(value: str, residue: str | None, boundary: str, *, terminal: bool) -> str:
    candidates = _name_candidates(value, residue, boundary, terminal=terminal)
    if terminal:
        candidates.sort(key=lambda name: (modification_metadata(name).residue is not None, "Protein_" in name))
    for candidate in candidates:
        if _site_matches(
            modification_metadata(candidate), residue, boundary, terminal=terminal, site_explicit="@" in value
        ):
            return candidate
    raise ValueError(f"Unknown modifications or invalid sites: {value!r} for {residue!r} at {boundary or 'residue'}")


def _name_candidates(value: str, residue: str | None, boundary: str, *, terminal: bool) -> list[str]:
    """Look up a UniMod accession or a name at the possible peptide sites."""
    name = _normalize_name(value, residue, boundary)
    if name.isdigit():
        return MOD_DF.index[MOD_DF["unimod_id"] == int(name)].tolist()
    lookup = _catalogue_names()
    if "@" in name:
        return [lookup.get(name.casefold(), name)]
    candidates = []
    for site in _candidate_sites(residue, boundary, terminal=terminal):
        key = f"{name}@{site}".casefold()
        if key in lookup:
            candidates.append(lookup[key])
    return candidates


def _normalize_name(value: str, residue: str | None, boundary: str) -> str:
    """Prepare a modification name or UniMod ID for site-aware lookup.

    Strip the ``U:`` or ``UNIMOD:`` prefix. Recognized ``Name@Site`` annotations
    keep their registered spelling. Short names expand ``GlyGly`` to ``GG`` and
    ``Ammonia-loss`` on N-terminal glutamine to ``Gln->pyro-Glu``.

    Parameters
    ----------
    value : str
        Modification name or prefixed UniMod accession from a peptide tag.
    residue : str | None
        Residue at the annotation site, when known.
    boundary : str
        Terminal context: ``n`` for the N-terminus, ``c`` for the C-terminus,
        ``nc`` when both apply, or an empty string for an internal residue.

    Returns
    -------
    str
        Name or accession for subsequent catalogue and placement lookup.

    Examples
    --------
    >>> from alphanovo.peptides.parsing import _normalize_name
    >>> _normalize_name("UNIMOD:35", "M", "")
    '35'
    >>> _normalize_name("GlyGly", "K", "")
    'GG'
    >>> _normalize_name("Ammonia-loss", "Q", "n")
    'Gln->pyro-Glu'
    >>> _normalize_name("Ammonia-loss@C^Any_N-term", "C", "n")
    'Ammonia-loss@C^Any_N-term'
    """
    name = value
    if name[:2].casefold() == "u:":
        name = name[2:]
    elif name[:7].casefold() == "unimod:":
        name = name[7:]
    lookup = _catalogue_names()
    if "@" in name and name.casefold() in lookup:
        return lookup[name.casefold()]
    base, separator, location = name.partition("@")
    if base.casefold() == "glygly":
        base = "GG"
    name = base + separator + location
    is_glutamine_terminal_loss = name.casefold() == "ammonia-loss" and residue == "Q" and "n" in boundary
    return "Gln->pyro-Glu" if is_glutamine_terminal_loss else name


def _candidate_sites(residue: str | None, boundary: str, *, terminal: bool) -> list[str | None]:
    """Order possible sites as residue-specific, general, then protein-terminal."""
    sites = [residue, "Anywhere"]
    for letter, any_term, protein_term in (
        ("n", ModificationKeys.ANY_N_TERM, ModificationKeys.PROTEIN_N_TERM),
        ("c", ModificationKeys.ANY_C_TERM, ModificationKeys.PROTEIN_C_TERM),
    ):
        if letter in boundary:
            sites = [f"{residue}^{any_term}", *sites, f"{residue}^{protein_term}"]
            if terminal:
                sites = [any_term, protein_term, *sites]
    return sites


def _site_matches(
    modification: Modification, residue: str | None, boundary: str, *, terminal: bool, site_explicit: bool
) -> bool:
    """Check a catalogue annotation against its position in the supplied peptide."""
    needs_terminal_tag = modification.residue is None and modification.position is not None
    if needs_terminal_tag and not terminal and not site_explicit:
        return False
    if modification.residue is not None and modification.residue != residue:
        return False
    match modification:
        case Modification(position=0 | 1):
            return "n" in boundary
        case Modification(position=-1):
            return "c" in boundary
        case Modification(position=None):
            return residue is not None
        case _:
            raise ValueError(f"Unknown modification position {modification.position!r} for {modification.name!r}")


@cache
def _catalogue_names() -> dict[str, str]:
    return {name.casefold(): name for name in (*MOD_DF.index, *MODIFICATION_ALIASES)}


def _syntax_error(text: str, position: int, message: str) -> ValueError:
    return ValueError(f"Invalid sequence format: {text!r} at character {position}: {message}")
