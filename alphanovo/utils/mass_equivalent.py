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
from dataclasses import dataclass
from itertools import product

from alphabase.constants.aa import calc_AA_masses

from alphanovo.constants import INSTRUMENT_MASS_TOL_DA
from alphanovo.utils.fasta_mapping import matched_peptides
from alphanovo.utils.peptides import normalize_peptide_sequence

STANDARD_AMINO_ACIDS = "GAVLIPFWMSTCYHDENQKR"
AA_MASS: dict[str, float] = {
    aa: float(mass) for aa, mass in zip(STANDARD_AMINO_ACIDS, calc_AA_masses(STANDARD_AMINO_ACIDS), strict=True)
}
CAM_MODIFICATION = "Carbamidomethyl@C"
DEAMIDATION_COLLAPSE = str.maketrans("NQ", "DE")
DEAMIDATION_REVERSIONS = {("D", "N"), ("E", "Q")}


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
    max_deamidation_reversions : int
        Residues per peptide at which a written D may stand for a reference N
        and a written E for a reference Q, on top of ``max_substitutions``. The
        peptide itself is then searched as well, so an exact occurrence also
        counts. Zero keeps the reversions in the swap table, where each one uses
        up a substitution.
    """

    max_substitutions: int = 1
    include_exact: bool = False
    chunk_size: int | None = None
    max_deamidation_reversions: int = 0


def _mass_equivalent_pairs() -> list[tuple[str, str]]:
    """Enumerate ordered fragment pairs of equal mass within ``INSTRUMENT_MASS_TOL_DA``.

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
            if abs(single_mass - combo_mass) < INSTRUMENT_MASS_TOL_DA:
                pairs.append((aa, combo))
                pairs.append((combo, aa))

    combos = list(di_combos)
    for i, first in enumerate(combos):
        for second in combos[i + 1 :]:
            if abs(di_combos[first] - di_combos[second]) < INSTRUMENT_MASS_TOL_DA and normalize_peptide_sequence(
                first
            ) != normalize_peptide_sequence(second):
                pairs.append((first, second))
                pairs.append((second, first))

    return pairs


def build_same_mass_table() -> dict[str, tuple[str, ...]]:
    """Build the substitution table of same-mass rewritings.

    Maps each 1- or 2-residue fragment to the fragments of equal mass that may
    replace it. Both sides are I/L-normalized, since I and L are indistinguishable
    by mass, so lookups work directly on normalized peptides. Deamidation
    reversions are left out, see :func:`build_swap_table`.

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
    table: dict[str, tuple[str, ...]],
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
        if options.include_exact or options.max_deamidation_reversions:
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
    workers: int = 1,
) -> set[str]:
    """Find peptides explained by exact or mass-equivalent FASTA matches.

    With ``options.max_deamidation_reversions`` set, every variant, and the
    peptide itself, may also differ from the reference by deamidation: a written
    D at a reference N or a written E at a reference Q. The reference is then
    searched with N/D and Q/E collapsed and each occurrence is checked against
    the reference residues, which adds no variants.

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
    workers : int, optional
        Processes scanning disjoint slices of the reference.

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

    reversions = options.max_deamidation_reversions
    table = build_same_mass_table() if reversions else build_swap_table()

    def within_reversions(variant: str, segment: str) -> bool:
        count = count_deamidation_reversions(variant, normalize_peptide_sequence(segment))
        return count is not None and count <= reversions

    ordered = sorted(peptides)
    batch_size = options.chunk_size or len(ordered)
    explained: set[str] = set()
    for start in range(0, len(ordered), batch_size):
        variant_to_peptides = _variant_map(
            ordered[start : start + batch_size],
            table,
            peptide_to_modified,
            options,
        )
        if not variant_to_peptides:
            continue
        matched = (
            matched_peptides(variant_to_peptides, fasta, collapse_deamidation, workers, accept=within_reversions)
            if reversions
            else matched_peptides(variant_to_peptides, fasta, normalize_peptide_sequence, workers)
        )
        for variant in matched:
            explained.update(variant_to_peptides[variant])
    return explained
