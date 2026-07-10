"""Mass-equivalent amino acid substitution utilities.

De novo sequencing can confuse mass-equivalent amino acid combinations:
single AA <-> di-AA pairs (e.g. N <-> GG, Q <-> AG) and di-AA <-> di-AA
pairs (e.g. AD <-> EG). This module builds the swap table used to enumerate
those single-substitution variants during FASTA matching.
"""

from itertools import product

from alphabase.constants.aa import calc_AA_masses

from alphanovo.utils.anchor_bag_matcher import normalize_il

STANDARD_AMINO_ACIDS = "GAVLIPFWMSTCYHDENQKR"
AA_MASS: dict[str, float] = {
    aa: float(mass) for aa, mass in zip(STANDARD_AMINO_ACIDS, calc_AA_masses(STANDARD_AMINO_ACIDS), strict=True)
}
MASS_TOL = 0.02
CAM_MODIFICATION = "Carbamidomethyl@C"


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
