from collections.abc import Callable, Iterable

import ahocorasick

__all__ = ["collapse_peptides", "map_substrings_to_superstrings"]


def _clean_peptide(sequence: str) -> str:
    """Trim whitespace and uppercase peptide strings."""
    return sequence.strip().upper()


def _normalize_isoleucine_leucine(sequence: str) -> str:
    """Normalize a peptide string by uppercasing and collapsing I/L differences."""
    return _clean_peptide(sequence).replace("L", "I")


def _unique_preserve_order(items: Iterable[str], key: Callable[[str], str]) -> list[str]:
    """Return unique strings from ``items`` while preserving order, deduping via ``key``."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        marker = key(item)
        if marker not in seen:
            ordered.append(item)
            seen.add(marker)
    return ordered


def map_substrings_to_superstrings(peptides: Iterable[str]) -> dict[str, str]:
    """
    Map each peptide to the longest superstring that contains it (I/L agnostic).

    Peptides are uppercased and compared on a representation where leucine and
    isoleucine collapse to the same residue so that sequences differing only in
    those positions are treated as identical for substring detection.
    """
    peptides_list = [pep for pep in peptides if isinstance(pep, str) and pep.strip()]
    if not peptides_list:
        return {}

    canonical_order = _unique_preserve_order(peptides_list, key=_normalize_isoleucine_leucine)
    canonical_map: dict[str, str] = {_normalize_isoleucine_leucine(pep): _clean_peptide(pep) for pep in canonical_order}
    canonical_keys = list(canonical_map.keys())

    automaton = ahocorasick.Automaton()
    for key in canonical_keys:
        automaton.add_word(key, key)
    automaton.make_automaton()

    canonical_mapping: dict[str, str] = {key: key for key in canonical_keys}
    for canonical_key in canonical_keys:
        for _, matched in automaton.iter(canonical_key):
            if matched != canonical_key:
                current = canonical_mapping[matched]
                if len(canonical_key) > len(current) or (
                    len(canonical_key) == len(current) and canonical_key < current
                ):
                    canonical_mapping[matched] = canonical_key

    mapping: dict[str, str] = {}
    for peptide in peptides_list:
        normalized = _normalize_isoleucine_leucine(peptide)
        representative_canonical = canonical_mapping.get(normalized, normalized)
        cleaned_peptide = _clean_peptide(peptide)
        representative = canonical_map.get(representative_canonical, cleaned_peptide)
        mapping[cleaned_peptide] = representative

    return mapping


def collapse_peptides(peptides: Iterable[str]) -> list[str]:
    """Collapse peptides by replacing substrings with their selected superstrings (I/L agnostic)."""
    peptides_iterable = list(peptides)
    mapping = map_substrings_to_superstrings(peptides_iterable)
    collapsed: list[str] = []
    seen: set[str] = set()

    for peptide in peptides_iterable:
        if not isinstance(peptide, str):
            continue
        cleaned = _clean_peptide(peptide)
        if not cleaned:
            continue
        representative = mapping.get(cleaned, cleaned)
        if representative not in seen:
            collapsed.append(representative)
            seen.add(representative)

    return collapsed
