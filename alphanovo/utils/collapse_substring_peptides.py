from __future__ import annotations

from collections.abc import Callable, Iterable

__all__ = ["collapse_peptides", "map_substrings_to_superstrings"]


def _normalize_isoleucine_leucine(sequence: str) -> str:
    """Normalize a peptide string by uppercasing and collapsing I/L differences."""
    return sequence.strip().upper().replace("L", "I")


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
    canonical_map: dict[str, str] = {_normalize_isoleucine_leucine(pep): pep.strip().upper() for pep in canonical_order}
    canonical_keys = list(canonical_map.keys())

    sorted_candidates = sorted(canonical_keys, key=lambda key: (-len(key), key))
    canonical_mapping: dict[str, str] = {}

    for canonical in canonical_keys:
        best_match = canonical
        for candidate in sorted_candidates:
            if len(candidate) < len(canonical):
                break
            if (
                canonical != candidate
                and canonical in candidate
                and (len(candidate) > len(best_match) or (len(candidate) == len(best_match) and candidate < best_match))
            ):
                best_match = candidate
        canonical_mapping[canonical] = best_match

    mapping: dict[str, str] = {}
    for peptide in peptides_list:
        normalized = _normalize_isoleucine_leucine(peptide)
        representative_canonical = canonical_mapping.get(normalized, normalized)
        representative = canonical_map.get(representative_canonical, peptide.strip().upper())
        mapping[peptide.strip().upper()] = representative

    return mapping


def collapse_peptides(peptides: Iterable[str]) -> list[str]:
    """Collapse peptides by replacing substrings with their selected superstrings (I/L agnostic)."""
    mapping = map_substrings_to_superstrings(peptides)
    collapsed: list[str] = []
    seen: set[str] = set()

    for peptide in peptides:
        if not isinstance(peptide, str) or not peptide.strip():
            continue
        key = peptide.strip().upper()
        representative = mapping.get(key, key)
        if representative not in seen:
            collapsed.append(representative)
            seen.add(representative)

    return collapsed
