"""Mass-equivalent indexing used by the plasma analyses."""

from collections.abc import Callable, Iterable

from alphanovo.utils.mass_equivalent import AA_MASS as CORE_AA_MASS
from alphanovo.utils.mass_equivalent import (
    build_swap_table,
    generate_modified_mass_equivalent_variants,
    generate_variants,
)
from alphanovo.utils.peptides import normalize_peptide_sequence

AA_MASS = CORE_AA_MASS

CARBAMIDOMETHYL_MARKER = "[Carbamidomethyl@C]"
VARIANT_FAN_OUT_MAX = 4096
FRAGMENT_RESIDUES_MAX = 2
SUBSTITUTIONS_MAX = 1


def _modified_variants(modified: str) -> set[str]:
    fan_out = 2 ** modified.count(CARBAMIDOMETHYL_MARKER)
    if fan_out > VARIANT_FAN_OUT_MAX:
        raise ValueError(f"modified sequence expands to {fan_out:,} strings, over the {VARIANT_FAN_OUT_MAX:,} cap")
    return generate_modified_mass_equivalent_variants(modified)


def build_variant_index(
    peptides: Iterable[str],
    swap_table: dict[str, tuple[str, ...]] | None = None,
    *,
    normalize: Callable[[str], str] = normalize_peptide_sequence,
    modified: dict[str, set[str]] | None = None,
) -> dict[str, set[str]]:
    """Map each exact or mass-equivalent search string to its source peptides."""
    if swap_table is None:
        swap_table = build_swap_table()

    queries = list(peptides)
    index: dict[str, set[str]] = {}
    for peptide in queries:
        assert peptide, "an empty peptide has no searchable string"
        variants = generate_variants(peptide, swap_table)
        for string in () if modified is None else modified.get(peptide, ()):
            variants |= _modified_variants(string)
        if len(variants) > VARIANT_FAN_OUT_MAX:
            raise ValueError(f"{peptide} expands to {len(variants):,} strings, over the {VARIANT_FAN_OUT_MAX:,} cap")
        index.setdefault(peptide, set()).add(peptide)
        for variant in variants:
            index.setdefault(normalize(variant), set()).add(peptide)
    assert index or not queries, "queries were supplied but no search string was indexed"
    return index


def unsubstituted_residues(
    peptide: str,
    spelling: str,
    *,
    swap_table: dict[str, tuple[str, ...]] | None = None,
    modified: Iterable[str] = (),
    normalize: Callable[[str], str] = normalize_peptide_sequence,
) -> int | None:
    """Return how many peptide residues an equal-mass rewrite left in place."""
    assert peptide, "an empty peptide has no residues to leave in place"
    assert spelling, "an empty spelling determines nothing"
    if spelling == peptide:
        return len(peptide)
    if swap_table is None:
        swap_table = build_swap_table()

    replaced = _swap_replacements(peptide, spelling, swap_table, normalize)
    replaced += _modified_replacements(spelling, modified, normalize)
    if not replaced:
        return None
    determined = len(peptide) - max(replaced)
    assert determined >= 0, "a rewrite cannot replace more residues than the peptide has"
    assert determined < len(peptide), "a rewrite that replaced nothing would have spelled the peptide"
    return determined


def _swap_replacements(
    peptide: str,
    spelling: str,
    swap_table: dict[str, tuple[str, ...]],
    normalize: Callable[[str], str],
) -> list[int]:
    replaced: list[int] = []
    for position in range(len(peptide)):
        for fragment_length in (1, 2):
            if position + fragment_length > len(peptide):
                break
            replacements = swap_table.get(peptide[position : position + fragment_length])
            if replacements is None:
                continue
            prefix = peptide[:position]
            suffix = peptide[position + fragment_length :]
            if any(normalize(prefix + replacement + suffix) == spelling for replacement in replacements):
                replaced.append(fragment_length)
    return replaced


def _modified_replacements(
    spelling: str,
    modified: Iterable[str],
    normalize: Callable[[str], str],
) -> list[int]:
    replaced: list[int] = []
    for string in modified:
        sites = string.count(CARBAMIDOMETHYL_MARKER)
        if sites and spelling in {normalize(variant) for variant in _modified_variants(string)}:
            replaced.append(sites)
    return replaced
