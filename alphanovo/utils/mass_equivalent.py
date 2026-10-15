"""Mass-equivalent amino acid substitution utilities.

De novo sequencing can confuse mass-equivalent amino acid combinations:
single AA <-> di-AA pairs (e.g. N <-> GG, Q <-> AG) and di-AA <-> di-AA
pairs (e.g. AD <-> EG), plus one-directional deamidation reversions
(predicted D -> reference N, predicted E -> reference Q). This module
generates the mass-equivalent variants of a peptide, optionally composing
several substitutions, and can check them against a set of known sequences or
a FASTA proteome.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from alphabase.constants.aa import calc_AA_masses
from alphabase.constants.atom import MASS_H2O

from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence

STANDARD_AMINO_ACIDS = "GAVLIPFWMSTCYHDENQKR"
AA_MASS: dict[str, float] = {
    aa: float(mass) for aa, mass in zip(STANDARD_AMINO_ACIDS, calc_AA_masses(STANDARD_AMINO_ACIDS), strict=True)
}
SWAP_MAX_DELTA_DA = 0.02
SWAP_TOLERANCE_PPM = 10.0
CAM_MODIFICATION = "Carbamidomethyl@C"
_DEAMIDATION_REVERSIONS = (("D", "N"), ("E", "Q"))


@dataclass(frozen=True, slots=True)
class MassEquivalentSearchOptions:
    """Options for attributing peptides to a FASTA by mass equivalence.

    Parameters
    ----------
    max_substitutions : int
        Swap-table substitutions composed per variant.
    include_exact : bool
        Search the normalized original peptide as well as its variants.
    chunk_size : int | None
        Original peptides expanded per search batch. By default, all peptides
        are searched together.
    """

    max_substitutions: int = 1
    include_exact: bool = False
    chunk_size: int | None = None


def _mass_equivalent_pairs() -> list[tuple[str, str]]:
    """Enumerate ordered fragment pairs within ``SWAP_MAX_DELTA_DA``.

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
            if abs(single_mass - combo_mass) < SWAP_MAX_DELTA_DA:
                pairs.append((aa, combo))
                pairs.append((combo, aa))

    combos = list(di_combos)
    for i, first in enumerate(combos):
        for second in combos[i + 1 :]:
            if abs(di_combos[first] - di_combos[second]) < SWAP_MAX_DELTA_DA and normalize_peptide_sequence(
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

    Deamidation reversions are included one-directionally: a predicted D or E
    may be a deamidated N or Q (a deamidated residue is mass-identical to its
    acidic counterpart, so the model transcribes it as D/E), hence D -> N and
    E -> Q. The reverse direction is excluded - an unmodified N or Q weighs
    0.984 Da less than D or E, so a predicted N/Q is never a reference D/E.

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
    for original, replacement in _DEAMIDATION_REVERSIONS:
        table[original].add(replacement)
    return {fragment: tuple(sorted(values)) for fragment, values in table.items()}


def swap_mass_delta(original: str, replacement: str) -> float:
    """Return the absolute mass gap between substitution fragments.

    Parameters
    ----------
    original : str
        Original amino-acid fragment.
    replacement : str
        Replacement amino-acid fragment.

    Returns
    -------
    float
        Absolute mass difference in daltons.
    """
    return abs(sum(AA_MASS[aa] for aa in original) - sum(AA_MASS[aa] for aa in replacement))


def peptide_neutral_mass(sequence: str) -> float:
    """Return an unmodified peptide's neutral monoisotopic mass.

    Parameters
    ----------
    sequence : str
        Unmodified peptide. Case, surrounding whitespace, and I/L are normalized;
        only standard amino-acid residues contribute to the mass.

    Returns
    -------
    float
        Residue masses plus one water, in daltons.
    """
    return sum(AA_MASS[aa] for aa in normalize_peptide_sequence(sequence) if aa in AA_MASS) + MASS_H2O


@lru_cache(maxsize=1)
def _swap_deltas() -> tuple[tuple[str, str, float], ...]:
    return tuple(
        (original, replacement, swap_mass_delta(original, replacement))
        for original, replacements in build_swap_table().items()
        for replacement in replacements
    )


def swap_table_for_precursor(
    precursor_mass: float,
    tolerance_ppm: float = SWAP_TOLERANCE_PPM,
) -> dict[str, tuple[str, ...]]:
    """Return substitutions ambiguous at one peptide's precursor mass.

    The relative tolerance applies to the whole peptide. Deamidation reversions
    retain their modification interpretation and do not consume this mass budget.

    Parameters
    ----------
    precursor_mass : float
        Neutral peptide mass in daltons.
    tolerance_ppm : float
        Relative mass accuracy used to filter substitution mass gaps.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Normalized substitution table, including directional deamidation reversions.
    """
    assert precursor_mass > 0.0, "a peptide has positive mass"
    assert tolerance_ppm >= 0.0, "a relative tolerance cannot be negative"
    budget = tolerance_ppm * 1e-6 * precursor_mass
    table: dict[str, list[str]] = defaultdict(list)
    for original, replacement, delta in _swap_deltas():
        if delta <= budget or (original, replacement) in _DEAMIDATION_REVERSIONS:
            table[original].append(replacement)
    return {fragment: tuple(values) for fragment, values in table.items()}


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


def _variant_map(
    peptides: list[str],
    peptide_to_modified: dict[str, set[str]] | None,
    options: MassEquivalentSearchOptions,
) -> dict[str, set[str]]:
    """Map normalized search variants to the original peptides that generated them.

    Includes substitution and modification-derived variants, plus exact sequences
    when requested, so shared variant hits can be attributed to every source peptide.
    """
    variant_to_peptides: dict[str, set[str]] = {}
    for peptide in peptides:
        normalized = normalize_peptide_sequence(peptide)
        table = swap_table_for_precursor(peptide_neutral_mass(normalized))
        if options.include_exact:
            variant_to_peptides.setdefault(normalized, set()).add(peptide)
        for variant in generate_variants(normalized, table, options.max_substitutions):
            variant_to_peptides.setdefault(variant, set()).add(peptide)
        if peptide_to_modified:
            for modified in peptide_to_modified.get(peptide, ()):
                for variant in generate_modified_mass_equivalent_variants(modified):
                    normalized_variant = normalize_peptide_sequence(variant)
                    variant_to_peptides.setdefault(normalized_variant, set()).add(peptide)
    return variant_to_peptides


def find_mass_equivalent_matches(
    peptides: set[str],
    fasta: dict[str, str],
    peptide_to_modified: dict[str, set[str]] | None = None,
    options: MassEquivalentSearchOptions | None = None,
) -> set[str]:
    """Find peptides explained by exact or mass-equivalent FASTA matches.

    Parameters
    ----------
    peptides : set[str]
        Original peptides to attribute to the FASTA.
    fasta : dict[str, str]
        Parsed FASTA mapping.
    peptide_to_modified : dict[str, set[str]] | None, optional
        Modified prediction strings used to generate modification-specific
        mass-equivalent variants.
    options : MassEquivalentSearchOptions | None, optional
        Variant generation and batching settings.

    Returns
    -------
    set[str]
        Original peptides explained by the FASTA.
    """
    if not peptides:
        return set()
    options = options or MassEquivalentSearchOptions()
    if options.chunk_size is not None and options.chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {options.chunk_size}")

    ordered = sorted(peptides)
    batch_size = options.chunk_size or len(ordered)
    explained: set[str] = set()
    for start in range(0, len(ordered), batch_size):
        variant_to_peptides = _variant_map(
            ordered[start : start + batch_size],
            peptide_to_modified,
            options,
        )
        if not variant_to_peptides:
            continue
        not_found, _, _ = peptide_search(variant_to_peptides, fasta, normalizer=normalize_peptide_sequence)
        for variant in set(variant_to_peptides) - not_found:
            explained.update(variant_to_peptides[variant])
    return explained
