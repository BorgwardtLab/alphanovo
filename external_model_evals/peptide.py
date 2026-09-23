"""Parse prediction chemistry without restricting it to a model's vocabulary."""

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal
from functools import cache

from alphabase.constants.modification import MOD_DF

from alphanovo.constants import AMINO_ACIDS, MODIFICATIONS
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.converters.modification_parser import ModificationConfig, ModificationParser

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_TAG = re.compile(rf"\[(?P<bracket>[^\[\]]+)\]|\((?P<parenthesis>{_NUMBER})\)|(?P<number>[+-](?:\d+(?:\.\d*)?|\.\d+))")
_COMPOSITE = re.compile(rf"(?:{_NUMBER})(?:[+-](?:\d+(?:\.\d*)?|\.\d+))*")
_NUMBERS = re.compile(_NUMBER)
_MASS_SHIFT = "MassShift:"
_CHARGE = re.compile(r"/[1-9]\d*$")
UNRESOLVED_MODIFICATION = "Unresolved@Any_N-term"
_NAME_ALIASES = {"glygly": "GG"}


def _canonical_name(name: str) -> str:
    base, separator, location = name.partition("@")
    return _NAME_ALIASES.get(base.casefold(), base) + separator + location


@cache
def _modification_names() -> dict[str, str]:
    """Resolve names and ontology IDs without inferring identity from mass."""
    names: dict[str, str] = {}
    for row in MOD_DF.itertuples():
        base = row.mod_name.split("@", 1)[0]
        names[row.mod_name.casefold()] = row.mod_name
        names.setdefault(base.casefold(), base)
        if str(row.unimod_id).isdigit():
            names.setdefault(f"unimod:{row.unimod_id}", base)
    return names


@cache
def prediction_modification_masses() -> dict[str, float]:
    """Return locally resolved modification names and UniMod IDs for provenance.

    Returns
    -------
    dict[str, float]
        Case-folded names and ontology identifiers mapped to delta masses.
    """
    masses: dict[str, float] = {}
    for row in MOD_DF.itertuples():
        name = row.mod_name.split("@", 1)[0]
        mass = float(row.mass)
        masses[row.mod_name.casefold()] = mass
        masses.setdefault(name.casefold(), mass)
        if str(row.unimod_id).isdigit():
            masses[f"unimod:{row.unimod_id}"] = mass
    for alias, canonical in _NAME_ALIASES.items():
        for name, mass in tuple(masses.items()):
            if name == canonical.casefold() or name.startswith(canonical.casefold() + "@"):
                masses[alias + name[len(canonical) :]] = mass
    return masses


def _tag_shifts(tag: str) -> list[tuple[float, str | None]]:
    shifts: list[tuple[float, str | None]]
    if _COMPOSITE.fullmatch(tag):
        shifts = [(float(match.group()), None) for match in _NUMBERS.finditer(tag)]
    else:
        key = _canonical_name(tag.strip())
        if key[:2].casefold() == "u:":
            key = f"UNIMOD:{key[2:]}"
        try:
            shifts = [(prediction_modification_masses()[key.casefold()], _modification_names()[key.casefold()])]
        except KeyError as error:
            raise ValueError(f"Unresolved modification tag: {tag!r}") from error
    if not all(math.isfinite(shift) for shift, _name in shifts):
        raise ValueError(f"Nonfinite modification mass: {tag!r}")
    return shifts


def _read_tags(raw: str, start: int) -> tuple[list[tuple[float, str | None]], int]:
    shifts: list[tuple[float, str | None]] = []
    cursor = start
    while cursor < len(raw):
        match = _TAG.match(raw, cursor)
        if match is None:
            break
        tag = next(value for value in match.groups() if value is not None)
        shifts.extend(_tag_shifts(tag))
        assert match.end() > cursor
        cursor = match.end()
    return shifts, cursor


def _prediction_fields(raw: str) -> tuple[str, list[tuple[int, tuple[float, str | None]]]]:
    nterm, cursor = _read_tags(raw, 0)
    while nterm and raw[cursor : cursor + 1] == "-":
        following, next_cursor = _read_tags(raw, cursor + 1)
        if not following:
            break
        nterm.extend(following)
        cursor = next_cursor
    if nterm and raw[cursor : cursor + 1] == "-":
        cursor += 1
    residues: list[str] = []
    modifications = [(0, shift) for shift in nterm]
    while cursor < len(raw):
        if raw[cursor : cursor + 2] == "-[":
            shifts, cursor = _read_tags(raw, cursor + 1)
            if cursor != len(raw):
                raise ValueError(f"Trailing sequence after C-terminal modification: {raw!r}")
            modifications.extend((-1, shift) for shift in shifts)
            break
        residue = raw[cursor]
        if residue not in AMINO_ACIDS:
            raise ValueError(f"Invalid residue or modification syntax at offset {cursor}: {raw!r}")
        residues.append(residue)
        shifts, cursor = _read_tags(raw, cursor + 1)
        modifications.extend((len(residues), shift) for shift in shifts)
    if not residues and raw:
        raise ValueError(f"Modification without a peptide: {raw!r}")
    return "".join(residues), modifications


def _numeric_modification_name(residue: str | None, shift: float, site: int) -> str | None:
    """Recognize rounded native tokens, not arbitrary masses within a tolerance."""
    name = ModificationParser.get_modification_name(residue, shift, site)
    if name is None:
        return None
    precision = max(0, -int(Decimal(str(shift)).as_tuple().exponent))
    return name if round(_annotation_mass(name), precision) == shift else None


def _canonical_site(sequence: str, site: int, shift: float) -> int:
    if site != 0:
        return site
    name = _numeric_modification_name(sequence[0], shift, 0)
    if name is not None and "^Any_N-term" in name:
        return 1
    return 0


def _annotation(sequence: str, site: int, shift: float, *, snap: bool = True) -> str:
    residue = sequence[site - 1] if site > 0 else None
    name = _numeric_modification_name(residue, shift, site) if snap else None
    if name is not None:
        return name
    location = residue if site > 0 else ("Any_N-term" if site == 0 else "Any_C-term")
    mass_text = f"{shift:+.6f}"
    if float(mass_text) != shift:
        mass_text = f"{shift:+.17g}"
    return f"{_MASS_SHIFT}{mass_text}@{location}"


def _named_annotation(sequence: str, site: int, name: str) -> tuple[int, str]:
    """Preserve a declared chemical identity, including terminal spelling aliases."""
    if name == "Ammonia-loss" and site in {0, 1} and sequence.startswith("Q"):
        return 1, "Gln->pyro-Glu@Q^Any_N-term"
    if "@" in name:
        return _canonical_reference_site(sequence, name, site), name
    residue = sequence[site - 1] if site > 0 else None
    locations = [residue] if residue else ["Any_N-term" if site == 0 else "Any_C-term"]
    if site in {0, 1}:
        locations.insert(0 if site == 0 else len(locations), f"{sequence[0]}^Any_N-term")
    if site in {-1, len(sequence)}:
        locations.insert(0 if site == -1 else len(locations), f"{sequence[-1]}^Any_C-term")
    for location in locations:
        annotation = f"{name}@{location}"
        if annotation.casefold() in prediction_modification_masses():
            return _canonical_reference_site(sequence, annotation, site), annotation
    if name == "Ammonia-loss" and site == 0:
        # Native vocabularies allow this terminal loss without a pyro-Glu residue.
        shift = prediction_modification_masses()[name.casefold()]
        return site, _annotation(sequence, site, shift, snap=False)
    raise ValueError(f"Modification {name!r} cannot be assigned to site {site} of {sequence!r}")


def parse_prediction(raw: str) -> tuple[str, list[str], list[int]]:
    """Normalize a predicted peptide while retaining out-of-vocabulary masses.

    Parameters
    ----------
    raw : str
        Peptide with bare, parenthesized, ProForma numeric, named or UniMod tags.

    Returns
    -------
    tuple[str, list[str], list[int]]
        Backbone, modification annotations and one-based residue positions;
        terminal deltas use zero or minus one. Pyro-Glu replaces the first
        residue, irrespective of the prediction's terminal spelling.

    Raises
    ------
    ValueError
        If the syntax or a named modification cannot be resolved. Numeric native
        tokens can name a known modification only when they are its rounded
        mass; other finite deltas retain their mass. Named tags never mass-snap.
    """
    sequence, modifications = _prediction_fields(_CHARGE.sub("", raw.strip()))
    declared: dict[int, list[tuple[float, str | None]]] = defaultdict(list)
    for site, modification in modifications:
        declared[site].append(modification)
    grouped: dict[int, list[tuple[float, str | None]]] = defaultdict(list)
    for declared_site, values in declared.items():
        shift = math.fsum(value for value, _name in values)
        if shift == 0:
            continue
        site = declared_site
        if len(values) == 1 and values[0][1] is not None:
            site, annotation = _named_annotation(sequence, site, values[0][1])
        else:
            annotation = None
            if all(name is None for _mass, name in values):
                site = _canonical_site(sequence, site, shift)
                annotation = _annotation(sequence, site, shift)
        # Composite named tags retain their exact summed mass, never a nearby name.
        grouped[site].append((shift, annotation))
    sites = sorted(
        (site for site, values in grouped.items() if math.fsum(mass for mass, _name in values) != 0),
        key=lambda site: len(sequence) + 1 if site < 0 else site,
    )
    annotations = []
    for site in sites:
        values = grouped[site]
        if len(values) == 1 and values[0][1] is not None:
            annotations.append(values[0][1])
        else:
            annotations.append(_annotation(sequence, site, math.fsum(mass for mass, _name in values), snap=False))
    assert len(annotations) == len(sites)
    return sequence, annotations, sites


def _annotation_mass(annotation: str) -> float:
    annotation = _canonical_name(annotation)
    if annotation == UNRESOLVED_MODIFICATION:
        return math.nan
    if annotation.startswith(_MASS_SHIFT):
        mass = float(annotation.removeprefix(_MASS_SHIFT).split("@", 1)[0])
        if not math.isfinite(mass):
            raise ValueError(f"Nonfinite numeric modification: {annotation}")
        return mass
    local_mass = prediction_modification_masses().get(annotation.casefold())
    if local_mass is not None:
        return local_mass
    for candidate in ModificationConfig.COMPETITOR_ONLY_MODIFICATIONS:
        if candidate.name == annotation:
            return candidate.mass_shift
    raise ValueError(f"Unresolved scoring annotation: {annotation}")


def _canonical_residue_terminal_site(
    sequence: str,
    annotation: str,
    site: int,
    residue: str,
    terminal: str,
) -> int:
    """Validate a residue-specific terminal annotation and return its residue site."""
    if terminal.endswith("N-term"):
        if site not in {0, 1} or not sequence or sequence[0] != residue:
            raise ValueError(
                f"Reference modification {annotation!r} requires residue {residue} at the N-terminus, "
                f"not site {site} of {sequence!r}"
            )
        return 1
    if terminal.endswith("C-term"):
        if site not in {-1, len(sequence)} or not sequence or sequence[-1] != residue:
            raise ValueError(
                f"Reference modification {annotation!r} requires residue {residue} at the C-terminus, "
                f"not site {site} of {sequence!r}"
            )
        return len(sequence)
    raise ValueError(f"Unsupported reference modification location: {annotation!r}")


def _canonical_reference_site(sequence: str, annotation: str, site: int) -> int:
    """Validate one reference annotation's declared location and normalize its site."""
    if "@" not in annotation:
        raise ValueError(f"Reference modification has no site annotation: {annotation!r}")
    location = annotation.rsplit("@", 1)[1]
    if "^" in location:
        residue, terminal = location.split("^", 1)
        return _canonical_residue_terminal_site(sequence, annotation, site, residue, terminal)
    if location.endswith("N-term"):
        if site != 0:
            raise ValueError(f"Reference N-terminal modification {annotation!r} must use site 0, not {site}")
        return site
    if location.endswith("C-term"):
        if site != -1:
            raise ValueError(f"Reference C-terminal modification {annotation!r} must use site -1, not {site}")
        return site
    if len(location) != 1 or location not in AMINO_ACIDS:
        raise ValueError(f"Unsupported reference modification location: {annotation!r}")
    if site < 1 or site > len(sequence):
        raise ValueError(f"Reference modification site {site} is outside peptide {sequence!r}")
    if sequence[site - 1] != location:
        raise ValueError(
            f"Reference modification {annotation!r} requires residue {location} at site {site}, "
            f"not {sequence[site - 1]} in {sequence!r}"
        )
    return site


def _reference_annotation_fields(sequence: str, modifications: str, mod_sites: str) -> tuple[list[str], list[str]]:
    """Validate one reference row's basic peptide and annotation cardinality."""
    if not sequence:
        if modifications or mod_sites:
            raise ValueError("An empty reference peptide cannot carry modifications")
        return [], []
    if any(residue not in AMINO_ACIDS for residue in sequence):
        raise ValueError(f"Invalid reference peptide sequence: {sequence!r}")
    annotations = modifications.split(";") if modifications else []
    raw_sites = mod_sites.split(";") if mod_sites else []
    if len(annotations) != len(raw_sites):
        raise ValueError(
            f"Reference modification/site count differs for {sequence!r}: "
            f"{len(annotations)} modifications and {len(raw_sites)} sites"
        )
    return annotations, raw_sites


def _canonicalize_reference_row(sequence: str, modifications: str, mod_sites: str) -> tuple[str, str]:
    """Validate and combine reference modifications that occupy the same site."""
    annotations, raw_sites = _reference_annotation_fields(sequence, modifications, mod_sites)

    grouped: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for raw_annotation, raw_site in zip(annotations, raw_sites, strict=True):
        annotation = _canonical_name(raw_annotation)
        try:
            site = int(raw_site)
        except ValueError as error:
            raise ValueError(f"Invalid reference modification site {raw_site!r} for {sequence!r}") from error
        site = _canonical_reference_site(sequence, annotation, site)
        mass = _annotation_mass(annotation)
        if not math.isfinite(mass):
            raise ValueError(f"Nonfinite reference modification mass: {annotation!r}")
        grouped[site].append((annotation, mass))

    normalized_annotations: list[str] = []
    normalized_sites: list[str] = []
    ordered_sites = sorted(grouped, key=lambda site: len(sequence) + 1 if site < 0 else site)
    for site in ordered_sites:
        declared = grouped[site]
        shift = math.fsum(mass for _annotation, mass in declared)
        if shift == 0:
            continue
        if len(declared) == 1:
            annotation = declared[0][0]
        else:
            annotation = _annotation(sequence, site, shift, snap=False)
        normalized_annotations.append(annotation)
        normalized_sites.append(str(site))

    assert len(normalized_annotations) == len(normalized_sites)
    return ";".join(normalized_annotations), ";".join(normalized_sites)


def evaluation_alphabet(*modification_collections: Sequence[str]) -> Alphabet:
    """Build an evaluation alphabet including every observed modification mass.

    Parameters
    ----------
    *modification_collections : collections.abc.Sequence[str]
        Collections of semicolon-separated reference or prediction annotations.

    Returns
    -------
    alphanovo.tokenizers.Alphabet
        A file-local alphabet retaining the training alphabet's token indices
        and appending prediction-only masses. The unresolved-notation sentinel
        is an emitted, non-special token with NaN mass, so it never matches a
        finite reference mass and cannot vanish from the precision denominator.
    """
    extra = sorted(
        {
            modification
            for modifications in modification_collections
            for row in modifications
            for modification in row.split(";")
            if modification
        }
    )
    masses = dict(MODIFICATIONS)
    for annotation in extra:
        token = f"[{annotation}]"
        if token not in masses:
            masses[token] = _annotation_mass(annotation)
    return Alphabet(modifications=masses)
