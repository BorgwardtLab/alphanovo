"""Parse peptide annotations while preserving names and numeric mass deltas."""

from functools import cache

from alphabase.constants.modification import MOD_DF, ModificationKeys

from alphanovo.constants.constants import AMINO_ACIDS, MODIFICATION_ALIASES
from alphanovo.peptides.annotations import (
    _MASS_NUMBER,
    Modification,
    modification_metadata,
    normalize_modification_site,
)


def parse_modified_sequence(sequence: str) -> tuple[str, list[str], list[int], int]:
    """Parse annotations without inferring chemical identity from numeric deltas.

    Parameters
    ----------
    sequence : str
        Peptide sequence with bare or square-bracketed mass deltas,
        square-bracketed modification names, or UniMod IDs.
        Numeric deltas require an explicit sign and use integer or decimal
        notation without exponents. Repeated tags retain order and multiplicity.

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

    def parse(self) -> tuple[str, list[str], list[int], int]:
        while self.cursor < self.stop:
            character = self.text[self.cursor]
            character_is_residue = character in AMINO_ACIDS
            character_starts_annotation = character in "[+-"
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

    def is_terminal_separator(self) -> bool:
        next_character = self.text[self.cursor + 1 : self.cursor + 2]
        starts_number = next_character.isdigit() or next_character == "."
        return not starts_number

    def read_separator(self) -> None:
        if self.text[self.cursor + 1 : self.cursor + 2] == "-":
            raise self.error("Repeated terminal separator")
        self.c_terminal = bool(self.residues)
        self.cursor += 1
        if self.cursor == self.stop:
            if self.residues:
                raise self.error("Trailing terminal separator")
            return
        if self.c_terminal and self.text[self.cursor] != "[":
            raise self.error("C-terminal separator requires a tag")

    def read_annotation(self) -> None:
        start = self.cursor
        value, self.cursor = _read_tag(self.text, self.cursor)
        site = -1 if self.c_terminal else len(self.residues)
        self.annotations.append((site, value, start))

    def error(self, message: str, position: int | None = None) -> ValueError:
        position = self.cursor if position is None else position
        return _syntax_error(self.text, position, message)


def _read_tag(text: str, cursor: int) -> tuple[str, int]:
    """Read one square-bracketed tag or bare delta and the next cursor.

    Examples
    --------
    >>> from alphanovo.peptides.parsing import _read_tag
    >>> _read_tag("M+15.995PEP", 1)
    ('+15.995', 8)
    >>> _read_tag("[+43.006]QPEP", 0)
    ('+43.006', 9)
    >>> _read_tag("K[Label:13C(6)15N(2)+Acetyl]PEP", 1)[0]
    'Label:13C(6)15N(2)+Acetyl'
    """
    character = text[cursor]
    number_match = _MASS_NUMBER.match(text, cursor)
    match character:
        case "[":
            return _read_bracketed_tag(text, cursor)
        case _ if number_match is not None:
            return number_match.group(), number_match.end()
        case _:
            raise _syntax_error(text, cursor, f"Unsupported syntax: {text[cursor:]!r}")


def _read_bracketed_tag(text: str, cursor: int) -> tuple[str, int]:
    """Read a square-bracketed tag, preserving nested brackets in names."""
    start = cursor
    depth = 1
    cursor += 1
    while cursor < len(text) and depth:
        character = text[cursor]
        if character == "[":
            depth += 1
        elif character == "]":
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
    return value, cursor


def _resolve_annotation(backbone: str, site: int, value: str) -> tuple[str, int]:
    """Convert a parsed tag to a modification name and validated AlphaBase site.

    Numeric tags retain their supplied delta as ``MassShift``; named tags are
    resolved for the residue or terminus.
    """
    site_is_residue = 1 <= site <= len(backbone)

    match site:
        case int() if site_is_residue:
            residue = backbone[site - 1]
            location = residue
        case 0:
            residue = backbone[0]
            location = ModificationKeys.ANY_N_TERM
        case -1:
            residue = backbone[-1]
            location = ModificationKeys.ANY_C_TERM
        case _:
            raise ValueError(f"Unknown annotation site {site!r} for peptide {backbone!r}, annotation {value!r}")
    boundary = ("n" if site in (0, 1) else "") + ("c" if site in (-1, len(backbone)) and site != 0 else "")
    if _MASS_NUMBER.fullmatch(value):
        name = f"MassShift:{value}@{location}"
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
        if _site_matches(modification_metadata(candidate), residue, boundary, terminal=terminal):
            return candidate
    raise ValueError(f"Unknown modifications or invalid sites: {value!r} for {residue!r} at {boundary or 'residue'}")


def _name_candidates(value: str, residue: str | None, boundary: str, *, terminal: bool) -> list[str]:
    """Look up a UniMod accession or a name at the possible peptide sites."""
    name = _normalize_name(value, residue, boundary)
    if name.isdigit() and value.casefold().startswith("unimod:"):
        return MOD_DF.index[MOD_DF["unimod_id"] == int(name)].tolist()
    lookup = _catalogue_names()
    candidates = []
    for site in _candidate_sites(residue, boundary, terminal=terminal):
        key = f"{name}@{site}".casefold()
        if key in lookup:
            candidates.append(lookup[key])
    return candidates


def _normalize_name(value: str, residue: str | None, boundary: str) -> str:
    """Prepare a modification name or UniMod ID for site-aware lookup.

    Strip the ``UNIMOD:`` prefix. Short names expand ``GlyGly`` to ``GG`` and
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
    """
    name = value
    if name[:7].casefold() == "unimod:":
        name = name[7:]
    if name.casefold() == "glygly":
        name = "GG"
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


def _site_matches(modification: Modification, residue: str | None, boundary: str, *, terminal: bool) -> bool:
    """Check a catalogue annotation against its position in the supplied peptide."""
    needs_terminal_tag = modification.residue is None and modification.position is not None
    if needs_terminal_tag and not terminal:
        return False
    if modification.residue is not None and modification.residue != residue:
        return False
    match modification:
        case Modification(position=None):
            return residue is not None
        case Modification(position=0 | 1):
            return "n" in boundary
        case Modification(position=-1):
            return "c" in boundary
        case _:
            raise ValueError(f"Unknown modification position {modification.position!r} for {modification.name!r}")


@cache
def _catalogue_names() -> dict[str, str]:
    return {name.casefold(): name for name in MOD_DF.index} | {
        alias.casefold(): name for alias, name in MODIFICATION_ALIASES.items()
    }


def _syntax_error(text: str, position: int, message: str) -> ValueError:
    return ValueError(f"Invalid sequence format: {text!r} at character {position}: {message}")
