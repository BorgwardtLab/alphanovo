"""Mass-equivalent amino acid substitution utilities.

De novo sequencing can confuse mass-equivalent amino acid combinations:
single AA <-> di-AA pairs (e.g. N <-> GG, Q <-> AG) and di-AA <-> di-AA
pairs (e.g. AD <-> EG). This module generates all single-substitution
mass-equivalent variants of a peptide and can check them against a set of
known sequences or a FASTA proteome.

It also enumerates PTM-driven equivalences: a modified residue whose elemental
composition is identical to an unmodified residue run (e.g. Deamidated@N <-> D,
Acetyl@K <-> GI). These are matched on exact composition rather than a mass
tolerance because the confusable species are compositionally identical, so any
looser rule would fuse genuinely distinct near-isobars.
"""

import re
from collections import Counter
from dataclasses import dataclass
from itertools import product

from alphabase.constants.aa import aa_formula, calc_AA_masses
from alphabase.constants.modification import MOD_DF

from alphanovo.constants import MODIFICATIONS
from alphanovo.utils.anchor_bag_matcher import normalize_il

STANDARD_AMINO_ACIDS = "GAVLIPFWMSTCYHDENQKR"
AA_MASS: dict[str, float] = {
    aa: float(mass) for aa, mass in zip(STANDARD_AMINO_ACIDS, calc_AA_masses(STANDARD_AMINO_ACIDS), strict=True)
}
MASS_TOL = 0.02
CAM_MODIFICATION = "Carbamidomethyl@C"

_ELEMENT_COUNT = re.compile(r"([A-Z][a-z]?)\((-?\d+)\)")


def _parse_composition(formula: str) -> Counter[str]:
    """Parse an alphabase formula string such as ``C(4)H(6)N(2)O(2)S(0)`` into element counts."""
    counts: Counter[str] = Counter()
    for element, number in _ELEMENT_COUNT.findall(formula):
        counts[element] += int(number)
    return counts


_AA_COMPOSITION: dict[str, Counter[str]] = {
    aa: _parse_composition(aa_formula.loc[aa, "formula"]) for aa in STANDARD_AMINO_ACIDS
}
_MOD_COMPOSITION: dict[str, str] = dict(zip(MOD_DF["mod_name"], MOD_DF["composition"], strict=False))


def _canonical(counts: Counter[str]) -> frozenset[tuple[str, int]]:
    """Composition as a hashable set, dropping zero counts so ``S(0)`` compares equal to absent S."""
    return frozenset((element, number) for element, number in counts.items() if number != 0)


def _run_composition(residues: str) -> Counter[str]:
    total: Counter[str] = Counter()
    for aa in residues:
        total += _AA_COMPOSITION[aa]
    return total


@dataclass(frozen=True)
class ModEquivalence:
    """A modified residue and an unmodified residue run of identical elemental composition.

    The two are mass-indistinguishable by construction (same formula), so a de novo
    prediction may place either where the other is genome-encoded. ``modified_residue``
    carries ``modification``; ``unmodified_residues`` is the composition-identical run.
    """

    modified_residue: str
    modification: str
    unmodified_residues: str


def build_mod_equivalences(*, max_reference_length: int = 2) -> list[ModEquivalence]:
    """Enumerate PTM-driven composition equivalences within the model's modification vocabulary.

    Only residue-anchored modifications (whose location is a single amino acid) are
    considered, since terminal modifications do not substitute for a residue. For each
    modified residue, every unmodified residue run of length up to ``max_reference_length``
    with an identical elemental composition is emitted.

    Parameters
    ----------
    max_reference_length : int
        Longest unmodified residue run considered on the reference side.

    Returns
    -------
    list[ModEquivalence]
        Composition-identical (modified residue, unmodified run) pairs, ordered
        deterministically by modification then reference run.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import build_mod_equivalences
    >>> equivalences = build_mod_equivalences()
    >>> sorted({(e.modification, e.unmodified_residues) for e in equivalences if e.modification.startswith("Deamidated")})
    [('Deamidated@N', 'D'), ('Deamidated@Q', 'E')]
    """
    runs_by_composition: dict[frozenset[tuple[str, int]], list[str]] = {}
    for length in range(1, max_reference_length + 1):
        for residues in product(STANDARD_AMINO_ACIDS, repeat=length):
            run = "".join(residues)
            runs_by_composition.setdefault(_canonical(_run_composition(run)), []).append(run)

    equivalences: list[ModEquivalence] = []
    for token in MODIFICATIONS:
        mod_name = token.strip("[]")
        location = mod_name.split("@", 1)[1]
        if len(location) != 1 or location not in _AA_COMPOSITION:
            continue
        modified_composition = _run_composition(location) + _parse_composition(_MOD_COMPOSITION[mod_name])
        for run in runs_by_composition.get(_canonical(modified_composition), []):
            if run == location:
                continue
            equivalences.append(ModEquivalence(location, mod_name, run))
    equivalences.sort(key=lambda item: (item.modification, item.unmodified_residues))
    return equivalences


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
