"""Mass-equivalent amino acid substitution utilities.

De novo sequencing can confuse mass-equivalent amino acid combinations:
single AA <-> di-AA pairs (e.g. N <-> GG, Q <-> AG) and di-AA <-> di-AA
pairs (e.g. AD <-> EG). This module generates all single-substitution
mass-equivalent variants of a peptide and can check them against a set of
known sequences or a FASTA proteome.
"""

from itertools import product

from alphabase.constants.aa import calc_AA_masses

from alphanovo.utils.anchor_bag_matcher import normalize_il

STANDARD_AMINO_ACIDS = "GAVLIPFWMSTCYHDENQKR"
AA_MASS: dict[str, float] = {
    aa: float(mass) for aa, mass in zip(STANDARD_AMINO_ACIDS, calc_AA_masses(STANDARD_AMINO_ACIDS), strict=True)
}
MASS_TOL = 0.02


def build_swap_table() -> list[tuple[str, str]]:
    """Build all mass-equivalent substitution pairs.

    Returns pairs ``(original, replacement)`` where each element is a 1- or
    2-character amino acid string. I/L swaps are excluded (handled separately
    by the I/L normalizer).

    Returns
    -------
    list[tuple[str, str]]
        List of (original_fragment, replacement_fragment) pairs.
    """
    singles = dict(AA_MASS)
    di_combos: dict[str, float] = {}
    for a1, a2 in product(AA_MASS, repeat=2):
        di_combos[a1 + a2] = AA_MASS[a1] + AA_MASS[a2]

    swaps: list[tuple[str, str]] = []

    for aa, m1 in singles.items():
        for combo, m2 in di_combos.items():
            if abs(m1 - m2) < MASS_TOL:
                swaps.append((aa, combo))
                swaps.append((combo, aa))

    di_keys = list(di_combos.keys())
    for i, c1 in enumerate(di_keys):
        for c2 in di_keys[i + 1 :]:
            if c1 == c2:
                continue
            if abs(di_combos[c1] - di_combos[c2]) < MASS_TOL:
                if normalize_il(c1) == normalize_il(c2):
                    continue
                swaps.append((c1, c2))
                swaps.append((c2, c1))

    return swaps


def generate_variants(
    peptide: str,
    swap_table: list[tuple[str, str]],
) -> set[str]:
    """Generate all single-substitution mass-equivalent variants.

    Parameters
    ----------
    peptide : str
        Peptide sequence (upper-case, I/L-normalized).
    swap_table : list[tuple[str, str]]
        Swap table from :func:`build_swap_table`.

    Returns
    -------
    set[str]
        Variant sequences (excluding the original).
    """
    variants: set[str] = set()
    for orig, repl in swap_table:
        orig_len = len(orig)
        for pos in range(len(peptide) - orig_len + 1):
            if peptide[pos : pos + orig_len] == orig:
                variant = peptide[:pos] + repl + peptide[pos + orig_len :]
                if variant != peptide:
                    variants.add(variant)
    return variants


def find_mass_equiv_matches(
    peptides: list[str],
    reference_set: set[str],
    swap_table: list[tuple[str, str]] | None = None,
) -> set[str]:
    """Find peptides that have a mass-equivalent variant in a reference set.

    Parameters
    ----------
    peptides : list[str]
        Peptides to check (I/L-normalized).
    reference_set : set[str]
        Known sequences to match against (I/L-normalized).
    swap_table : list[tuple[str, str]] | None
        Pre-built swap table. Built automatically if ``None``.

    Returns
    -------
    set[str]
        Subset of *peptides* that have at least one mass-equivalent variant
        present in *reference_set*.
    """
    if swap_table is None:
        swap_table = build_swap_table()

    matched: set[str] = set()
    for pep in peptides:
        for variant in generate_variants(pep, swap_table):
            if normalize_il(variant) in reference_set:
                matched.add(pep)
                break
    return matched
