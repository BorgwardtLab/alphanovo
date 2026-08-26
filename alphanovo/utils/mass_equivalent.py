"""Mass-equivalent amino acid substitution utilities.

De novo sequencing can confuse mass-equivalent amino acid combinations:
single AA <-> di-AA pairs (e.g. N <-> GG, Q <-> AG) and di-AA <-> di-AA
pairs (e.g. AD <-> EG). This module generates all single-substitution
mass-equivalent variants of a peptide and can check them against a set of
known sequences or a FASTA proteome.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable
from itertools import product

from alphabase.constants.aa import calc_AA_masses

from alphanovo.utils.peptides import normalize_peptide_sequence

STANDARD_AMINO_ACIDS = "GAVLIPFWMSTCYHDENQKR"
AA_MASS: dict[str, float] = {
    aa: float(mass) for aa, mass in zip(STANDARD_AMINO_ACIDS, calc_AA_masses(STANDARD_AMINO_ACIDS), strict=True)
}
MASS_TOL = 0.02
CAM_MODIFICATION = "Carbamidomethyl@C"
CAM_TOKEN = f"[{CAM_MODIFICATION}]"

# Ceiling on one peptide's search strings. The swap layer substitutes one position at a time, so it
# grows with length; the modified layer takes a product over carbamidomethyl sites, so it grows
# exponentially in them. Without a cap a pathological sequence is absorbed into the index and
# surfaces as an OOM kill, which names no peptide. Set far above the fan-out real predictions
# produce, so it bounds the failure rather than the measurement.
VARIANT_FAN_OUT_MAX = 4096


def _mass_equivalent_pairs() -> list[tuple[str, str]]:
    """Enumerate ordered fragment pairs of equal mass within ``MASS_TOL``.

    Covers single residue against di-residue (N <-> GG) and di-residue against
    di-residue (AD <-> EG). Pairs that differ only by I/L are skipped, since the
    I/L normalizer already collapses those.
    """
    di_combos: dict[str, float] = {}
    for a1, a2 in product(AA_MASS, repeat=2):
        di_combos[a1 + a2] = AA_MASS[a1] + AA_MASS[a2]

    pairs: list[tuple[str, str]] = []
    for aa, single_mass in AA_MASS.items():
        for combo, combo_mass in di_combos.items():
            if abs(single_mass - combo_mass) < MASS_TOL:
                pairs.append((aa, combo))
                pairs.append((combo, aa))

    combos = list(di_combos)
    for i, first in enumerate(combos):
        for second in combos[i + 1 :]:
            if abs(di_combos[first] - di_combos[second]) < MASS_TOL and normalize_peptide_sequence(
                first
            ) != normalize_peptide_sequence(second):
                pairs.append((first, second))
                pairs.append((second, first))

    return pairs


def build_swap_table() -> dict[str, tuple[str, ...]]:
    """Build the mass-equivalent substitution table.

    Maps each 1- or 2-residue fragment to the fragments of equal mass that may
    replace it. Both sides are I/L-normalized, since I and L are indistinguishable
    by mass, so lookups work directly on normalized peptides.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Fragment to its mass-equivalent replacements.
    """
    table: dict[str, set[str]] = defaultdict(set)
    for original, replacement in _mass_equivalent_pairs():
        fragment = normalize_peptide_sequence(original)
        equivalent = normalize_peptide_sequence(replacement)
        if fragment != equivalent:
            table[fragment].add(equivalent)
    return {fragment: tuple(sorted(values)) for fragment, values in table.items()}


def generate_variants(
    peptide: str,
    swap_table: dict[str, tuple[str, ...]],
) -> set[str]:
    """Generate all single-substitution mass-equivalent variants.

    Walks the peptide once and looks up the 1- and 2-residue fragment at each
    position, rather than scanning the whole swap table per position.

    Parameters
    ----------
    peptide : str
        Peptide sequence (upper-case, I/L-normalized).
    swap_table : dict[str, tuple[str, ...]]
        Swap table from :func:`build_swap_table`.

    Returns
    -------
    set[str]
        Variant sequences, I/L-normalized, excluding the original.
    """
    assert "L" not in peptide, f"peptide not I/L-normalized: {peptide}"
    variants: set[str] = set()
    length = len(peptide)
    for pos in range(length):
        for fragment_len in (1, 2):
            if pos + fragment_len > length:
                break
            replacements = swap_table.get(peptide[pos : pos + fragment_len])
            if replacements is None:
                continue
            prefix = peptide[:pos]
            suffix = peptide[pos + fragment_len :]
            for replacement in replacements:
                variant = prefix + replacement + suffix
                if variant != peptide:
                    variants.add(variant)
    return variants


def _modified_token_residue(token: str) -> str:
    """Return the modified residue encoded by an alphabase-style token."""
    if "@" not in token:
        raise ValueError(f"Modified peptide token is missing '@': [{token}]")
    location = token.rsplit("@", maxsplit=1)[1]
    residue = location.split("^", maxsplit=1)[0].strip()
    if residue in AA_MASS:
        return residue
    if residue in {"Any_N-term", "Any_C-term", "Protein_N-term", "Protein_C-term"}:
        return ""
    raise ValueError(f"Modified peptide token does not identify a residue: [{token}]")


def generate_modified_mass_equivalent_variants(modified: str) -> set[str]:
    """Generate mass-equivalent variants from a modified peptide string.

    Carbamidomethylated cysteine is expanded independently into ``CG`` and
    ``GC`` at each modified site. Other residue-specific modification tokens are
    restored to their underlying amino acid, so ``[Oxidation@M]`` contributes
    ``M`` instead of being stripped.

    Parameters
    ----------
    modified : str
        Detokenized peptide containing bracketed modification tokens such as
        ``PEP[Carbamidomethyl@C][Oxidation@M]IDE``.

    Returns
    -------
    set[str]
        All generated variants.

    Raises
    ------
    ValueError
        If a bracketed modification token is malformed or does not encode a
        residue/terminal location.
    """
    alternatives: list[tuple[str, ...]] = []
    index = 0
    while index < len(modified):
        char = modified[index]
        if char != "[":
            alternatives.append((char,))
            index += 1
            continue

        end = modified.find("]", index + 1)
        if end == -1:
            raise ValueError(f"Modified peptide token is missing closing bracket: {modified}")
        token = modified[index + 1 : end]
        if token == CAM_MODIFICATION:
            alternatives.append(("CG", "GC"))
        else:
            alternatives.append((_modified_token_residue(token),))
        index = end + 1

    return {"".join(parts) for parts in product(*alternatives)}


def carbamidomethyl_modified_map(
    peptides: Iterable[str],
    modified: Iterable[str],
) -> dict[str, set[str]]:
    """Pair each peptide with the modified strings that carry a carbamidomethyl site.

    Only carbamidomethyl sites are collected, because that is the one modification whose nominal
    mass equals a residue's -- it spells the same mass as glycine, so a reference entry reading
    ``CG`` explains an observation the unmodified sequence does not. Restricting the map here keeps
    every caller's mass-equivalent layer identical to the one the FASTA extension applied, instead
    of each stage choosing its own set of modifications.

    The two iterables are positional: ``modified[i]`` is the modified spelling of ``peptides[i]``,
    which is the shape a prediction table is read in.

    Parameters
    ----------
    peptides : Iterable[str]
        Unmodified peptide sequences.
    modified : Iterable[str]
        Modified spelling of the peptide at the same position.

    Returns
    -------
    dict[str, set[str]]
        Peptide to its carbamidomethyl-bearing modified strings, ready for
        :func:`build_variant_index`'s ``modified`` argument.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import carbamidomethyl_modified_map
    >>> carbamidomethyl_modified_map(
    ...     ["PEPTC", "PEPTIDE"],
    ...     ["PEPT[Carbamidomethyl@C]", "PEPT[Oxidation@M]IDE"],
    ... )
    {'PEPTC': {'PEPT[Carbamidomethyl@C]'}}
    """
    pairs: dict[str, set[str]] = defaultdict(set)
    for peptide, spelling in zip(peptides, modified, strict=False):
        if peptide and CAM_TOKEN in spelling:
            pairs[peptide].add(spelling)
    return dict(pairs)


def build_variant_index(
    peptides: Iterable[str],
    swap_table: dict[str, tuple[str, ...]] | None = None,
    *,
    normalize: Callable[[str], str] = normalize_peptide_sequence,
    modified: dict[str, set[str]] | None = None,
) -> dict[str, set[str]]:
    """Map every searchable string to the peptides it can explain.

    Substring search against a proteome or repertoire needs to know *which* entry
    matched, so callers build one Aho-Corasick automaton over the returned keys and
    translate each hit back to its source peptides through this index.

    Each peptide maps to itself as well as to its variants, so an exact hit and a
    mass-equivalent hit come out of the same scan; a caller that needs to tell them
    apart compares the matched key with the peptide.

    ``normalize`` is explicit because the keys have to land in the same alphabet as
    the text being scanned. A single-to-double swap changes length, so a caller that
    must locate a residue inside the hit has to work in the coordinates of the matched
    key, not the peptide.

    Parameters
    ----------
    peptides : Iterable[str]
        Observed peptides, already normalized by ``normalize``.
    swap_table : dict[str, tuple[str, ...]] | None
        Pre-built swap table. Built automatically if ``None``.
    normalize : Callable[[str], str]
        Canonicalizer applied to generated variants.
    modified : dict[str, set[str]] | None
        Peptide to the modified prediction strings carrying a carbamidomethyl site. Supplying it
        adds the carbamidomethyl-to-CG/GC spellings, which is the layer that makes this index the
        same relation the FASTA extension used to decide a peptide was novel. Omitting it searches
        the swap layer alone, which is a narrower relation and will call some peptides unexplained
        that the extension considered explained.

    Returns
    -------
    dict[str, set[str]]
        Search string to the peptides that generate it.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import build_variant_index
    >>> index = build_variant_index(["PEPTN"])
    >>> sorted(index["PEPTGG"])
    ['PEPTN']
    >>> index["PEPTN"]
    {'PEPTN'}
    >>> with_cam = build_variant_index(
    ...     ["PEPTC"],
    ...     modified={"PEPTC": {"PEPT[Carbamidomethyl@C]"}},
    ... )
    >>> sorted(with_cam["PEPTCG"])
    ['PEPTC']
    """
    if swap_table is None:
        swap_table = build_swap_table()

    # Materialized because the modified layer reads each peptide again: a generator would be
    # exhausted by the swap pass and silently contribute nothing.
    queries = list(peptides)
    index: dict[str, set[str]] = {}
    for peptide in queries:
        assert peptide, "an empty peptide has no searchable string"
        variants = generate_variants(peptide, swap_table)
        for string in () if modified is None else modified.get(peptide, ()):
            variants |= generate_modified_mass_equivalent_variants(string)
        if len(variants) > VARIANT_FAN_OUT_MAX:
            raise ValueError(f"{peptide} expands to {len(variants):,} strings, over the {VARIANT_FAN_OUT_MAX:,} cap")
        index.setdefault(peptide, set()).add(peptide)
        for variant in variants:
            index.setdefault(normalize(variant), set()).add(peptide)
    assert index or not queries, "queries were supplied but no search string was indexed"
    return index


def group_mass_equivalent(
    peptides: Iterable[str],
    swap_table: dict[str, tuple[str, ...]] | None = None,
    *,
    normalize: Callable[[str], str] = normalize_peptide_sequence,
) -> dict[str, str]:
    """Collapse peptides that describe the same mass into one class.

    Counting distinct peptides overstates distinct molecules: two sequences one
    mass-equivalent substitution apart cannot be told apart by mass, so a de novo
    model reporting both has reported one observation twice. Peptides are unioned
    into connected components of the single-substitution graph, restricted to the
    peptides supplied, and every member of a component maps to its
    lexicographically smallest member.

    The relation is transitive by construction, so a chain such as N to GG to a
    further swap lands in one class even though no single substitution links its ends.

    Parameters
    ----------
    peptides : Iterable[str]
        Observed peptides, already normalized by ``normalize``.
    swap_table : dict[str, tuple[str, ...]] | None
        Pre-built swap table. Built automatically if ``None``.
    normalize : Callable[[str], str]
        Canonicalizer applied to generated variants.

    Returns
    -------
    dict[str, str]
        Peptide to the representative of its mass-equivalence class.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import group_mass_equivalent
    >>> classes = group_mass_equivalent(["PEPTN", "PEPTGG", "ACDEK"])
    >>> classes["PEPTN"] == classes["PEPTGG"]
    True
    >>> classes["ACDEK"]
    'ACDEK'
    """
    if swap_table is None:
        swap_table = build_swap_table()

    ordered = sorted(set(peptides))
    position = {peptide: index for index, peptide in enumerate(ordered)}
    parent = list(range(len(ordered)))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for peptide, index in position.items():
        for variant in generate_variants(peptide, swap_table):
            neighbour = position.get(normalize(variant))
            if neighbour is not None:
                union(index, neighbour)
    return {peptide: ordered[find(index)] for peptide, index in position.items()}
