"""Mass-equivalent amino acid substitution utilities.

De novo sequencing can confuse mass-equivalent amino acid combinations:
single AA <-> di-AA pairs (e.g. N <-> GG, Q <-> AG) and di-AA <-> di-AA
pairs (e.g. AD <-> EG), plus one-directional deamidation reversions
(predicted D -> reference N, predicted E -> reference Q). This module
generates the mass-equivalent variants of a peptide, optionally composing
several substitutions, and can check them against a set of known sequences or
a FASTA proteome.

Deamidation reversions can be handled in two ways. :func:`build_swap_table`
lists them as substitutions, so each one uses up a step of the substitution
depth. A caller that matches deamidated peptidoforms without spending depth
generates variants from :func:`build_same_mass_table`, searches them under
:func:`collapse_deamidation` and keeps the hits that
:func:`count_deamidation_reversions` accepts.
"""

from collections import defaultdict
from itertools import product

from alphabase.constants.aa import calc_AA_masses

from alphanovo.utils.peptides import normalize_peptide_sequence

STANDARD_AMINO_ACIDS = "GAVLIPFWMSTCYHDENQKR"
AA_MASS: dict[str, float] = {
    aa: float(mass) for aa, mass in zip(STANDARD_AMINO_ACIDS, calc_AA_masses(STANDARD_AMINO_ACIDS), strict=True)
}
MASS_TOL = 0.02
CAM_MODIFICATION = "Carbamidomethyl@C"
DEAMIDATION_COLLAPSE = str.maketrans("NQ", "DE")
DEAMIDATION_REVERSIONS = {("D", "N"), ("E", "Q")}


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


def build_same_mass_table() -> dict[str, tuple[str, ...]]:
    """Build the substitution table of same-mass rewritings.

    Maps each 1- or 2-residue fragment to the fragments of equal mass that may
    replace it. Both sides are I/L-normalized, since I and L are indistinguishable
    by mass, so lookups work directly on normalized peptides.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Fragment to its same-mass replacements.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import build_same_mass_table
    >>> table = build_same_mass_table()
    >>> "GG" in table["N"]
    True
    >>> "N" in table.get("D", ())
    False
    """
    table: dict[str, set[str]] = defaultdict(set)
    for original, replacement in _mass_equivalent_pairs():
        fragment = normalize_peptide_sequence(original)
        equivalent = normalize_peptide_sequence(replacement)
        if fragment != equivalent:
            table[fragment].add(equivalent)
    return {fragment: tuple(sorted(values)) for fragment, values in table.items()}


def build_swap_table() -> dict[str, tuple[str, ...]]:
    """Build the mass-equivalent substitution table, deamidation reversions included.

    Extends :func:`build_same_mass_table` with the two deamidation reversions.
    They are one-directional: a predicted D or E may be a deamidated N or Q (a
    deamidated residue is mass-identical to its acidic counterpart, so the model
    transcribes it as D/E), hence D -> N and E -> Q. The reverse direction is
    excluded - an unmodified N or Q weighs 0.984 Da less than D or E, so a
    predicted N/Q is never a reference D/E.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Fragment to its mass-equivalent replacements.
    """
    table = {fragment: set(values) for fragment, values in build_same_mass_table().items()}
    for written, reference in DEAMIDATION_REVERSIONS:
        table.setdefault(written, set()).add(reference)
    return {fragment: tuple(sorted(values)) for fragment, values in table.items()}


def collapse_deamidation(sequence: str) -> str:
    """Normalize a sequence so that a residue and its deamidated form read the same.

    Applies the I/L normalization, then writes N as D and Q as E. Two sequences
    with the same collapsed form differ only by N/D and Q/E, in either direction,
    so a collapsed match still has to pass :func:`count_deamidation_reversions`.

    Parameters
    ----------
    sequence : str
        Peptide or protein sequence.

    Returns
    -------
    str
        Collapsed sequence of the same length.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import collapse_deamidation
    >>> collapse_deamidation("VELLANNQGNR")
    'VEIIADDEGDR'
    """
    return normalize_peptide_sequence(sequence).translate(DEAMIDATION_COLLAPSE)


def count_deamidation_reversions(written: str, reference: str) -> int | None:
    """Count the D -> N and E -> Q reversions that turn ``written`` into ``reference``.

    Parameters
    ----------
    written : str
        Predicted sequence, I/L-normalized.
    reference : str
        Reference sequence of the same length, I/L-normalized.

    Returns
    -------
    int | None
        Number of reverted residues, or ``None`` when the sequences differ in any
        other way, including a written N or Q at a reference D or E.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import count_deamidation_reversions
    >>> count_deamidation_reversions("VEIIADDQGDR", "VEIIANDQGNR")
    2
    >>> count_deamidation_reversions("VEIIANDQGNR", "VEIIADDQGNR") is None
    True
    """
    reversions = 0
    for pair in zip(written, reference, strict=True):
        if pair[0] == pair[1]:
            continue
        if pair not in DEAMIDATION_REVERSIONS:
            return None
        reversions += 1
    return reversions


def _single_substitution_variants(peptide: str, swap_table: dict[str, tuple[str, ...]]) -> set[str]:
    """Apply every table substitution once, at every position."""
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


def generate_variants(
    peptide: str,
    swap_table: dict[str, tuple[str, ...]],
    max_substitutions: int = 1,
) -> set[str]:
    """Generate mass-equivalent variants of a peptide.

    Walks the peptide once per substitution round and looks up the 1- and
    2-residue fragment at each position, rather than scanning the whole swap
    table per position. Rounds beyond the first are applied to the variants
    produced by the previous round, so a reference peptide differing by several
    independent confusions is still reached -- a doubly deamidated peptidoform,
    or a sequence carrying both a deamidation and an N/GG confusion. The variant
    count grows steeply with the depth, so callers searching large panels should
    raise it deliberately.

    Parameters
    ----------
    peptide : str
        Peptide sequence (upper-case, I/L-normalized).
    swap_table : dict[str, tuple[str, ...]]
        Swap table from :func:`build_swap_table`.
    max_substitutions : int
        Number of substitutions that may be composed. Must be at least 1.

    Returns
    -------
    set[str]
        Variant sequences, I/L-normalized, excluding the original.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
    >>> table = build_swap_table()
    >>> "VEIIANDQGNR" in generate_variants("VEIIANDQGDR", table)
    True
    >>> "VEIIANNQGNR" in generate_variants("VEIIANDQGDR", table)
    False
    >>> "VEIIANNQGNR" in generate_variants("VEIIANDQGDR", table, max_substitutions=2)
    True
    """
    if max_substitutions < 1:
        raise ValueError(f"max_substitutions must be at least 1, got {max_substitutions}")
    assert "L" not in peptide, f"peptide not I/L-normalized: {peptide}"
    variants: set[str] = set()
    seen = {peptide}
    frontier = {peptide}
    for _ in range(max_substitutions):
        frontier = {v for current in frontier for v in _single_substitution_variants(current, swap_table)} - seen
        if not frontier:
            break
        seen |= frontier
        variants |= frontier
    return variants


def _closing_bracket(modified: str, start: int) -> int:
    """Index of the bracket closing the token opened at ``start``.

    Modification names may themselves contain brackets, such as ring locants in
    ``Azabicyclo[3.1.0]``, so the first ``]`` is not necessarily the token's end.
    """
    depth = 0
    for index in range(start, len(modified)):
        if modified[index] == "[":
            depth += 1
        elif modified[index] == "]":
            depth -= 1
            if depth == 0:
                return index
    raise ValueError(f"Modified peptide token is missing closing bracket: {modified}")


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


def generate_modified_mass_equivalent_variants(modified: str, max_substitutions: int = 2) -> set[str]:
    """Generate mass-equivalent variants from a modified peptide string.

    Carbamidomethylated cysteine is expanded independently into ``CG`` and
    ``GC`` at each modified site. Other residue-specific modification tokens are
    restored to their underlying amino acid, so ``[Oxidation@M]`` contributes
    ``M`` instead of being stripped. Every carbamidomethyl site requires one
    conversion; no variant is returned when their number exceeds the depth limit.

    Parameters
    ----------
    modified : str
        Detokenized peptide containing bracketed modification tokens such as
        ``PEP[Carbamidomethyl@C][Oxidation@M]IDE``.
    max_substitutions : int
        Maximum number of carbamidomethyl-site conversions. Must be at least 1.

    Returns
    -------
    set[str]
        Generated variants within the conversion limit.

    Raises
    ------
    ValueError
        If a bracketed modification token is malformed or does not encode a
        residue/terminal location, or the substitution limit is less than 1.
    """
    if max_substitutions < 1:
        raise ValueError(f"max_substitutions must be at least 1, got {max_substitutions}")
    conversions = 0
    alternatives: list[tuple[str, ...]] = []
    index = 0
    while index < len(modified):
        char = modified[index]
        if char != "[":
            alternatives.append((char,))
            index += 1
            continue

        end = _closing_bracket(modified, index)
        token = modified[index + 1 : end]
        if token == CAM_MODIFICATION:
            conversions += 1
            alternatives.append(("CG", "GC"))
        else:
            alternatives.append((_modified_token_residue(token),))
        index = end + 1

    if conversions > max_substitutions:
        return set()
    return {"".join(parts) for parts in product(*alternatives)}
