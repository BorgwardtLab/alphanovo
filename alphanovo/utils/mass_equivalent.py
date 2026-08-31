"""Mass-equivalent amino acid substitution utilities.

De novo sequencing can confuse mass-equivalent amino acid combinations:
single AA <-> di-AA pairs (e.g. N <-> GG, Q <-> AG) and di-AA <-> di-AA
pairs (e.g. AD <-> EG). This module generates all single-substitution
mass-equivalent variants of a peptide and can check them against a set of
known sequences or a FASTA proteome.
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

        # A modification NAME may itself contain brackets ("...Azabicyclo[3.1.0]hexane...@P"),
        # so the token ends at the MATCHING bracket, not the first closing one.
        end, depth = index + 1, 1
        while end < len(modified) and depth:
            depth += {"[": 1, "]": -1}.get(modified[end], 0)
            end += 1
        if depth:
            raise ValueError(f"Modified peptide token is missing closing bracket: {modified}")
        token = modified[index + 1 : end - 1]
        if token == CAM_MODIFICATION:
            alternatives.append(("CG", "GC"))
        else:
            alternatives.append((_modified_token_residue(token),))
        index = end

    return {"".join(parts) for parts in product(*alternatives)}
