"""Mass-equivalent amino acid substitution utilities.

De novo sequencing can confuse mass-equivalent amino acid combinations:
single AA <-> di-AA pairs (e.g. N <-> GG, Q <-> AG) and di-AA <-> di-AA
pairs (e.g. AD <-> EG). This module generates all single-substitution
mass-equivalent variants of a peptide and can check them against a set of
known sequences or a FASTA proteome.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from alphabase.constants.aa import calc_AA_masses
from alphabase.constants.atom import calc_mass_from_formula

from alphanovo.utils.peptides import normalize_peptide_sequence

STANDARD_AMINO_ACIDS = "GAVLIPFWMSTCYHDENQKR"
AA_MASS: dict[str, float] = {
    aa: float(mass) for aa, mass in zip(STANDARD_AMINO_ACIDS, calc_AA_masses(STANDARD_AMINO_ACIDS), strict=True)
}
# Widest mass gap the swap table will call a possible confusion, in daltons. This is a
# PRE-FILTER, not the decision: it decides which pairs are worth carrying at all, and the
# per-peptide test below decides whether a given pair is actually ambiguous. 0.02 Da is
# deliberately generous, because a gap that is negligible on a 2500 Da peptide is
# resolvable on an 800 Da one and the table cannot know which it will be asked about.
SWAP_MAX_DELTA_DA = 0.02
# Relative tolerance for the per-peptide test. Ten parts per million is a routine
# Orbitrap MS1 accuracy; the pairs this admits on a real peptide are the ones the
# instrument genuinely cannot separate.
SWAP_TOLERANCE_PPM = 10.0
# One water joins the residue masses into a peptide.
WATER_MASS = float(calc_mass_from_formula("H(2)O(1)"))
CAM_MODIFICATION = "Carbamidomethyl@C"
TERMINAL_MODIFICATION_LOCATIONS = frozenset({"Any_N-term", "Any_C-term", "Protein_N-term", "Protein_C-term"})


def normalize_il(sequence: str) -> str:
    """Canonicalize leucine and isoleucine in a peptide sequence.

    Parameters
    ----------
    sequence : str
        Peptide sequence.

    Returns
    -------
    str
        Trimmed uppercase sequence with leucine represented as isoleucine.
    """
    return normalize_peptide_sequence(sequence, il_canonical="I")


def build_swap_table(max_delta_da: float = SWAP_MAX_DELTA_DA) -> list[tuple[str, str]]:
    """Build every substitution pair close enough in mass to be worth considering.

    Returns pairs ``(original, replacement)`` where each element is a 1- or 2-character
    amino acid string. I/L swaps are excluded, being handled by the I/L normalizer.

    The default bound is deliberately loose, and most of what it admits is not actually
    ambiguous. Of the 880 pairs it produces, 592 are exactly isobaric to six decimal
    places and can never be told apart; the other 288 differ by a real, measurable mass
    and are only here because a flat dalton bound cannot know how heavy the peptide will
    be. Use :func:`swap_table_for_precursor` to narrow the table to one peptide.

    Parameters
    ----------
    max_delta_da : float
        Widest mass gap, in daltons, to admit as a possible confusion.

    Returns
    -------
    list[tuple[str, str]]
        ``(original_fragment, replacement_fragment)`` pairs, both directions.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import build_swap_table
    >>> len(build_swap_table()) > len(build_swap_table(max_delta_da=0.001))
    True
    """
    assert max_delta_da >= 0.0, "a mass tolerance cannot be negative"
    singles = dict(AA_MASS)
    di_combos: dict[str, float] = {}
    for a1, a2 in product(AA_MASS, repeat=2):
        di_combos[a1 + a2] = AA_MASS[a1] + AA_MASS[a2]

    swaps: list[tuple[str, str]] = []

    for aa, m1 in singles.items():
        for combo, m2 in di_combos.items():
            if abs(m1 - m2) < max_delta_da:
                swaps.append((aa, combo))
                swaps.append((combo, aa))

    di_keys = list(di_combos.keys())
    for i, c1 in enumerate(di_keys):
        for c2 in di_keys[i + 1 :]:
            if c1 == c2:
                continue
            if abs(di_combos[c1] - di_combos[c2]) < max_delta_da:
                if normalize_il(c1) == normalize_il(c2):
                    continue
                swaps.append((c1, c2))
                swaps.append((c2, c1))

    return swaps


@lru_cache(maxsize=8)
def _swap_deltas(max_delta_da: float) -> tuple[tuple[str, str, float], ...]:
    """Return each swap pair with its mass gap, computed once per bound."""
    return tuple((a, b, swap_mass_delta(a, b)) for a, b in build_swap_table(max_delta_da))


def swap_mass_delta(original: str, replacement: str) -> float:
    """Return the absolute mass gap between two substitution fragments, in daltons."""
    return abs(sum(AA_MASS[aa] for aa in original) - sum(AA_MASS[aa] for aa in replacement))


def peptide_neutral_mass(sequence: str) -> float:
    """Return a peptide's neutral monoisotopic mass in daltons, unmodified.

    Residue masses plus one water for the peptide bond ends. Modifications are ignored:
    this feeds the substitution tolerance, where a few daltons either way moves the ppm
    budget by less than the gaps being judged.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import peptide_neutral_mass
    >>> round(peptide_neutral_mass("PEPTIDE"), 4)
    799.3600
    """
    return sum(AA_MASS[aa] for aa in sequence if aa in AA_MASS) + WATER_MASS


def swap_table_for_precursor(
    precursor_mass: float,
    tolerance_ppm: float = SWAP_TOLERANCE_PPM,
    max_delta_da: float = SWAP_MAX_DELTA_DA,
) -> list[tuple[str, str]]:
    """Return the substitutions that are genuinely ambiguous on one peptide.

    A substitution is only a confusion if the mass gap it opens is smaller than the
    instrument's error on the peptide that carries it, and that error is relative. The
    same 0.0112 Da gap between ``R`` and ``GV`` is 8 ppm of a 1342 Da peptide, where it
    hides, and 14 ppm of an 800 Da one, where it does not. Judging the gap against the
    residue instead of the peptide gets this backwards: it reads as 72 ppm and looks
    trivially resolvable, but a lone residue is never what gets measured.

    Exactly isobaric pairs such as ``Q``/``AG`` and ``N``/``GG`` survive every tolerance,
    because their gap is zero. They are the substitutions that need fragment evidence
    rather than mass accuracy.

    Parameters
    ----------
    precursor_mass : float
        Neutral peptide mass in daltons.
    tolerance_ppm : float
        Relative mass accuracy to assume.
    max_delta_da : float
        Bound used to build the underlying table.

    Returns
    -------
    list[tuple[str, str]]
        The subset of :func:`build_swap_table` ambiguous at this peptide mass.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import swap_table_for_precursor
    >>> loose = swap_table_for_precursor(1342.0, tolerance_ppm=50.0)
    >>> tight = swap_table_for_precursor(1342.0, tolerance_ppm=5.0)
    >>> ("R", "GV") in loose, ("R", "GV") in tight, ("N", "GG") in tight
    (True, False, True)
    """
    assert precursor_mass > 0.0, "a peptide has positive mass"
    assert tolerance_ppm >= 0.0, "a relative tolerance cannot be negative"
    budget = tolerance_ppm * 1e-6 * precursor_mass
    return [(a, b) for a, b, delta in _swap_deltas(max_delta_da) if delta <= budget]


@lru_cache(maxsize=8)
def _index_swap_table(
    swap_table: tuple[tuple[str, str], ...],
) -> tuple[dict[str, frozenset[str]], tuple[int, ...]]:
    replacements: dict[str, set[str]] = {}
    fragment_lengths: set[int] = set()
    for original, replacement in swap_table:
        replacements.setdefault(original, set()).add(replacement)
        fragment_lengths.add(len(original))
    return (
        {original: frozenset(values) for original, values in replacements.items()},
        tuple(sorted(fragment_lengths)),
    )


@dataclass(frozen=True, slots=True)
class MassEquivalentVariant:
    """One positional mass-equivalent substitution.

    Parameters
    ----------
    sequence : str
        Full peptide sequence after applying the substitution.
    start, stop : int
        Zero-based half-open source interval replaced in the original peptide.
    original, replacement : str
        Source and replacement residue fragments.
    """

    sequence: str
    start: int
    stop: int
    original: str
    replacement: str


def generate_variant_occurrences(
    peptide: str,
    swap_table: list[tuple[str, str]],
) -> tuple[MassEquivalentVariant, ...]:
    """Generate every positional single-substitution mass-equivalent variant.

    Unlike :func:`generate_variants`, this function retains the source interval
    needed for candidate-specific fragment-ion evaluation.

    Parameters
    ----------
    peptide : str
        Peptide sequence.
    swap_table : list[tuple[str, str]]
        Swap table from :func:`build_swap_table`.

    Returns
    -------
    tuple[MassEquivalentVariant, ...]
        Deterministically ordered positional variants.
    """
    replacements, fragment_lengths = _index_swap_table(tuple(swap_table))
    variants: set[MassEquivalentVariant] = set()
    for fragment_length in fragment_lengths:
        for position in range(len(peptide) - fragment_length + 1):
            original = peptide[position : position + fragment_length]
            for replacement in replacements.get(original, ()):
                sequence = peptide[:position] + replacement + peptide[position + fragment_length :]
                if sequence != peptide:
                    variants.add(
                        MassEquivalentVariant(
                            sequence=sequence,
                            start=position,
                            stop=position + fragment_length,
                            original=original,
                            replacement=replacement,
                        )
                    )
    return tuple(
        sorted(
            variants,
            key=lambda variant: (
                variant.start,
                variant.stop,
                variant.replacement,
                variant.sequence,
            ),
        )
    )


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
    return {variant.sequence for variant in generate_variant_occurrences(peptide, swap_table)}


def _modified_token_location(token: str) -> tuple[str, bool, bool]:
    """Return a token's residue, whether it stands for one, and whether it protects that type.

    A residue-anchored terminal token such as ``Gln->pyro-Glu@Q^Any_N-term`` occupies the position
    of the residue it modifies, so it stands for that residue. It does not protect the residue
    type: the modification is a property of the terminus, not evidence that the residue itself is
    fixed, so mass-equivalent competition may still rewrite it.
    """
    separator_count = token.count("@")
    if separator_count == 0:
        raise ValueError(f"Modified peptide token is missing '@': [{token}]")
    if separator_count > 1:
        raise ValueError(f"Modified peptide token contains multiple '@' separators: [{token}]")
    modification, location = token.rsplit("@", maxsplit=1)
    if not modification.strip():
        raise ValueError(f"Modified peptide token has no modification name: [{token}]")
    location = location.strip()
    if not location:
        raise ValueError(f"Modified peptide token has no location: [{token}]")

    if "^" in location:
        residue, terminal_location = location.split("^", maxsplit=1)
        residue = residue.strip().upper()
        terminal_location = terminal_location.strip()
        if "^" in terminal_location or terminal_location not in TERMINAL_MODIFICATION_LOCATIONS:
            raise ValueError(f"Modified peptide token has an unsupported location: [{token}]")
        if residue not in AA_MASS:
            raise ValueError(f"Modified peptide token does not identify a residue: [{token}]")
        return residue, True, False

    if location in TERMINAL_MODIFICATION_LOCATIONS:
        return "", False, False
    residue = location.upper()
    if residue not in AA_MASS:
        raise ValueError(f"Modified peptide token does not identify a residue: [{token}]")
    return residue, True, True


def _matching_bracket(peptide: str, start: int) -> int:
    """Index of the ``]`` that closes the ``[`` at ``start``.

    Unimod names are not bracket-free. ``Pro->(1R,3S,5R)-2-Azabicyclo[3.1.0]hexane-3-carboxylic
    _acid@P`` carries a balanced pair inside the token, so the first ``]`` after the opening
    bracket closes the ring system, not the modification. Scanning by depth is the only way to
    find the real delimiter.
    """
    depth = 0
    for index in range(start, len(peptide)):
        if peptide[index] == "[":
            depth += 1
        elif peptide[index] == "]":
            depth -= 1
            if depth == 0:
                return index
    raise ValueError(f"Modified peptide token is missing closing bracket: {peptide}")


def _modified_peptide_components(modified: str) -> tuple[tuple[str, str | None, bool, bool], ...]:
    """Parse plain residues and alphabase-style modification tokens.

    Each component is ``(residue, token, contributes_residue, protects_residue)``.
    """
    if not isinstance(modified, str):
        raise TypeError("modified peptide must be a string")
    peptide = modified.strip()
    components: list[tuple[str, str | None, bool, bool]] = []
    index = 0
    while index < len(peptide):
        char = peptide[index]
        if char == "]":
            raise ValueError(f"Modified peptide has an unexpected closing bracket: {modified}")
        if char != "[":
            residue = char.upper()
            if residue not in AA_MASS:
                raise ValueError(f"Modified peptide contains unsupported residue {char!r}: {modified}")
            components.append((residue, None, True, True))
            index += 1
            continue

        end = _matching_bracket(peptide, index)
        token = peptide[index + 1 : end]
        residue, contributes_residue, protects_residue = _modified_token_location(token)
        components.append((residue, token, contributes_residue, protects_residue))
        index = end + 1

    if not any(contributes for _residue, _token, contributes, _protects in components):
        raise ValueError(f"Modified peptide does not contain an amino-acid sequence: {modified}")
    return tuple(components)


def parse_modified_peptide(modified: str) -> tuple[str, frozenset[str]]:
    """Reconstruct a peptide and residue types carrying residue-specific modifications.

    Alphabase residue-specific tokens replace their underlying residue in a detokenized sequence
    and protect that residue type. A residue-anchored terminal token such as
    ``Gln->pyro-Glu@Q^Any_N-term`` also stands for its residue, because the detokenizer emits it
    at that residue's position, but it does not protect the residue type. A bare terminal token
    such as ``Acetyl@Any_N-term`` names no residue and contributes nothing.

    Parameters
    ----------
    modified : str
        Detokenized peptide containing plain residues and bracketed
        alphabase-style modification tokens.

    Returns
    -------
    tuple[str, frozenset[str]]
        Reconstructed unmodified sequence and modified residue types.

    Raises
    ------
    TypeError
        If ``modified`` is not a string.
    ValueError
        If a residue or modification token is malformed or unsupported.
    """
    components = _modified_peptide_components(modified)
    sequence = "".join(residue for residue, _token, contributes, _protects in components if contributes)
    protected_residues = frozenset(
        residue for residue, token, _contributes, protects in components if token is not None and protects and residue
    )
    return sequence, protected_residues


def generate_modified_mass_equivalent_variants(modified: str) -> set[str]:
    """Generate mass-equivalent variants from a modified peptide string.

    Carbamidomethylated cysteine is expanded independently into ``CG`` and
    ``GC`` at each modified site. Other residue-specific modification tokens are
    restored to their underlying amino acid, so ``[Oxidation@M]`` contributes
    ``M`` instead of being stripped. Terminal modification tokens are omitted.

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
    TypeError
        If ``modified`` is not a string.
    ValueError
        If a residue or bracketed modification token is malformed or unsupported.
    """
    alternatives: list[tuple[str, ...]] = []
    for residue, token, contributes, protects in _modified_peptide_components(modified):
        if token == CAM_MODIFICATION and protects:
            alternatives.append(("CG", "GC"))
        elif contributes:
            alternatives.append((residue,))
        else:
            alternatives.append(("",))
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
