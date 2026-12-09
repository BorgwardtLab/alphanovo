"""Mass-equivalent amino acid substitution utilities.

De novo sequencing can confuse mass-equivalent amino acid combinations:
single AA <-> di-AA pairs (e.g. N <-> GG, Q <-> AG) and di-AA <-> di-AA
pairs (e.g. AD <-> EG), plus one-directional deamidation reversions
(predicted D -> reference N, predicted E -> reference Q). Carbamidomethyl on
a peptide N-terminus or an amine side chain has the composition of a glycine residue, so a
prediction can also carry one glycine that the reference lacks. N-terminal pyroglutamate from
Q is the molecule pyroglutamate from E forms, so a predicted pyroglutamate reads as either.
This module generates the mass-equivalent variants of a peptide, optionally composing several
substitutions, checks them against a set of known sequences or a FASTA proteome, and places a
predicted modification form on the reference peptide that explains it.
"""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from os.path import commonprefix
from typing import NamedTuple

from alphabase.constants.aa import calc_AA_masses

from alphanovo.constants import INSTRUMENT_MASS_TOL_DA
from alphanovo.peptides import modification_metadata
from alphanovo.utils.fasta_mapping import matched_peptides, scan_protein_slices
from alphanovo.utils.peptides import normalize_peptide_sequence

STANDARD_AMINO_ACIDS = "GAVLIPFWMSTCYHDENQKR"
AA_MASS: dict[str, float] = {
    aa: float(mass) for aa, mass in zip(STANDARD_AMINO_ACIDS, calc_AA_masses(STANDARD_AMINO_ACIDS), strict=True)
}
CAM_MODIFICATION = "Carbamidomethyl@C"
DEAMIDATION_READINGS: dict[tuple[str, str], str] = {
    ("D", "N"): "Deamidated@N",
    ("E", "Q"): "Deamidated@Q",
}
# Alkylation of cysteines with iodoacetamide or chloroacetamide also adds carbamidomethyl to
# peptide N-termini and to lysine and histidine side chains. The group has the composition of a
# glycine residue, so a prediction spells it as a leading G ("^" anchors a fragment to the
# peptide start) or as a G on either side of the modified residue. Each entry removes that
# glycine and names the modification of the reference peptide.
CARBAMIDOMETHYL_READINGS: dict[tuple[str, str], str] = {
    ("^G", ""): "Carbamidomethyl@Any_N-term",
    ("GK", "K"): "Carbamidomethyl@K",
    ("KG", "K"): "Carbamidomethyl@K",
    ("GH", "H"): "Carbamidomethyl@H",
    ("HG", "H"): "Carbamidomethyl@H",
}
READINGS: dict[tuple[str, str], str] = DEAMIDATION_READINGS | CARBAMIDOMETHYL_READINGS
PYROGLUTAMATE: dict[str, str] = {"Q": "Gln->pyro-Glu@Q^Any_N-term", "E": "Glu->pyro-Glu@E^Any_N-term"}

type Form = tuple[tuple[int, str], ...]
type _SiteMods = tuple[str | None, ...]


class _RewriteState(NamedTuple):
    """Spelling and active residue/N-terminal modifications during substitution replay."""

    spelled: str
    mods: _SiteMods
    nterm: str | None


@dataclass(frozen=True, slots=True)
class MassEquivalentSearchOptions:
    """Options for attributing peptides to a FASTA by mass equivalence.

    Parameters
    ----------
    max_substitutions : int
        Swap-table substitutions composed per variant. Zero generates no
        substitution variants, so only the exact sequence (with ``include_exact``)
        and modification-derived variants are searched.
    include_exact : bool
        Search the normalized original peptide as well as its variants.
    chunk_size : int | None
        Original peptides expanded per search batch. By default, all peptides
        are searched together.
    carbamidomethyl_amines : bool
        The sample is alkylated with iodoacetamide or chloroacetamide. Each peptide is also
        searched without one glycine at its start or beside a lysine or histidine
        (:data:`CARBAMIDOMETHYL_READINGS`); the removal is one of the
        ``max_substitutions`` and composes with swaps in either order. A predicted
        carbamidomethyl cysteine is not expanded into ``CG`` or ``GC``, because that
        spelling needs a free reference cysteine. Turn it off for samples without
        alkylation.
    """

    max_substitutions: int = 1
    include_exact: bool = False
    chunk_size: int | None = None
    carbamidomethyl_amines: bool = True

    def __post_init__(self) -> None:
        if self.max_substitutions < 0:
            raise ValueError(f"max_substitutions must be non-negative, got {self.max_substitutions}")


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
    for fragment, equivalent in DEAMIDATION_READINGS:
        table[fragment].add(equivalent)
    return {fragment: tuple(sorted(values)) for fragment, values in table.items()}


def _substitutions(
    peptide: str, swap_table: dict[str, tuple[str, ...]], first: int = 0
) -> Iterator[tuple[int, int, str, str]]:
    """Yield every table substitution from position ``first`` on as start, end, table key and replacement.

    A key prefixed with ``^`` applies only at the peptide start.
    """
    length = len(peptide)
    for pos in range(first, length):
        for end in (pos + 1, pos + 2):
            if end > length:
                break
            fragment = peptide[pos:end]
            for key in (fragment, "^" + fragment) if pos == 0 else (fragment,):
                for replacement in swap_table.get(key, ()):
                    yield pos, end, key, replacement


def _single_substitution_variants(peptide: str, swap_table: dict[str, tuple[str, ...]]) -> set[str]:
    """Apply every table substitution once, at every position. Empty variants are dropped."""
    variants = {
        peptide[:pos] + replacement + peptide[end:] for pos, end, _, replacement in _substitutions(peptide, swap_table)
    }
    return variants - {peptide, ""}


def _with_readings(
    swap_table: dict[str, tuple[str, ...]], readings: dict[tuple[str, str], str]
) -> dict[str, tuple[str, ...]]:
    """Add one-directional readings to a swap table without dropping its own replacements."""
    merged = dict(swap_table)
    for fragment, replacement in readings:
        merged[fragment] = tuple(sorted({*merged.get(fragment, ()), replacement}))
    return merged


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
    return set().union(*variants_by_depth(peptide, swap_table, max_substitutions))


def variants_by_depth(
    peptide: str,
    swap_table: dict[str, tuple[str, ...]],
    max_substitutions: int,
) -> Iterator[set[str]]:
    """Yield the mass-equivalent variants of a peptide by the fewest substitutions that reach them.

    The first set holds the variants one substitution away, the next those first reached with
    two, and so on up to ``max_substitutions``. Each depth is generated only when the caller asks
    for it, and the iteration stops early when a depth adds nothing new.

    Parameters
    ----------
    peptide : str
        Peptide sequence (upper-case, I/L-normalized).
    swap_table : dict[str, tuple[str, ...]]
        Swap table from :func:`build_swap_table`.
    max_substitutions : int
        Deepest substitution count; zero yields nothing.

    Yields
    ------
    set[str]
        Variants first reached at the next substitution count, excluding the original.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import build_swap_table, variants_by_depth
    >>> one, two = variants_by_depth("VEIIANDQGDR", build_swap_table(), 2)
    >>> "VEIIANDQGNR" in one, "VEIIANNQGNR" in one, "VEIIANNQGNR" in two
    (True, False, True)
    """
    assert "L" not in peptide, f"peptide not I/L-normalized: {peptide}"
    seen = {peptide}
    frontier = {peptide}
    for _ in range(max_substitutions):
        frontier = {v for current in frontier for v in _single_substitution_variants(current, swap_table)} - seen
        if not frontier:
            return
        seen |= frontier
        yield frontier


def modified_token_residue(token: str) -> str:
    """Return the modified residue encoded by an alphabase-style token.

    Parameters
    ----------
    token : str
        Modification token without brackets, such as ``Oxidation@M``.

    Returns
    -------
    str
        The modified residue, or an empty string for a terminal modification.
    """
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
    ``GC`` at each modified site, which assumes a free cysteine in the reference
    and so applies to samples without alkylation. Other residue-specific modification tokens are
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

        depth = 1
        for end in range(index + 1, len(modified)):
            if modified[end] == "[":
                depth += 1
            elif modified[end] == "]":
                depth -= 1
            if depth == 0:
                break
        else:
            raise ValueError(f"Modified peptide token is missing closing bracket: {modified}")
        token = modified[index + 1 : end]
        if token == CAM_MODIFICATION:
            alternatives.append(("CG", "GC"))
        else:
            alternatives.append((modified_token_residue(token),))
        index = end + 1

    return {"".join(parts) for parts in product(*alternatives)}


def _pyroglutamate_reading(peptide: str, modified: set[str]) -> str | None:
    """Spell a peptide predicted with N-terminal pyroglutamate with the other residue that forms it."""
    first = peptide[0]
    if first in PYROGLUTAMATE and any(string.startswith(f"[{PYROGLUTAMATE[first]}]") for string in modified):
        return ("E" if first == "Q" else "Q") + peptide[1:]
    return None


def _peptide_variants(
    peptide: str, modified: set[str], table: dict[str, tuple[str, ...]], options: MassEquivalentSearchOptions
) -> set[str]:
    """Search spellings of one I/L-normalized peptide, excluding the peptide unless requested.

    A pyroglutamate prediction is expanded from both residues that form it. The search does not
    keep its first residue in place; :func:`reference_forms` does, and decides the match.
    """
    variants = set().union(*variants_by_depth(peptide, table, options.max_substitutions))
    reading = _pyroglutamate_reading(peptide, modified)
    if reading is not None:
        variants.add(reading)
        variants.update(*variants_by_depth(reading, table, options.max_substitutions))
    if not options.carbamidomethyl_amines:
        for string in modified:
            if f"[{CAM_MODIFICATION}]" in string:
                variants.update(map(normalize_peptide_sequence, generate_modified_mass_equivalent_variants(string)))
    if options.include_exact:
        variants.add(peptide)
    else:
        variants.discard(peptide)
    return variants


def variant_map(
    peptides: list[str],
    table: dict[str, tuple[str, ...]],
    peptide_to_modified: dict[str, set[str]] | None,
    options: MassEquivalentSearchOptions,
) -> dict[str, set[str]]:
    """Map normalized search variants to the original peptides that generated them.

    Includes substitution and modification-derived variants, plus exact sequences
    when requested, so shared variant hits can be attributed to every source peptide.
    A peptide with a pyroglutamate prediction is also searched, at no substitution, with the
    other residue that forms pyroglutamate, and that spelling is expanded like the peptide.

    Parameters
    ----------
    peptides : list of str
        Peptides to expand.
    table : dict of str to tuple of str
        Swap table from :func:`build_swap_table`.
    peptide_to_modified : dict of str to set of str, or None
        Modified prediction strings of each peptide. They give the pyroglutamate reading and,
        without alkylation, the carbamidomethyl-cysteine variants.
    options : MassEquivalentSearchOptions
        Substitution depth, whether to include the exact sequence and whether the
        sample is alkylated.

    Returns
    -------
    dict of str to set of str
        Variant mapped to the peptides that generate it.
    """
    if options.carbamidomethyl_amines:
        table = _with_readings(table, CARBAMIDOMETHYL_READINGS)
    variant_to_peptides: dict[str, set[str]] = {}
    for peptide in peptides:
        modified = (peptide_to_modified or {}).get(peptide, set())
        for variant in _peptide_variants(normalize_peptide_sequence(peptide), modified, table, options):
            variant_to_peptides.setdefault(variant, set()).add(peptide)
    return variant_to_peptides


def _written(fragment: str, replacement: str, carried: _SiteMods, name: str | None) -> _SiteMods | None:
    """Modifications of the residues a substitution writes, or None when the form would change mass.

    A modified residue may only change places with its neighbour. A reading writes one residue
    carrying its modification, or none when it modifies the N-terminus.
    """
    if any(carried):
        return carried[::-1] if name is None and replacement == fragment[::-1] else None
    return (name,) * len(replacement)


def _rewrites(state: _RewriteState, frozen: int, table: dict[str, tuple[str, ...]]) -> Iterator[_RewriteState]:
    """Apply each substitution of :func:`_substitutions` once, carrying modifications.

    The first ``frozen`` residues are left in place.
    """
    for pos, end, key, replacement in _substitutions(state.spelled, table, frozen):
        spelled = state.spelled[:pos] + replacement + state.spelled[end:]
        name = READINGS.get((key, replacement))
        written = _written(state.spelled[pos:end], replacement, state.mods[pos:end], name)
        terminal = name is not None and not replacement
        if not spelled or spelled == state.spelled or written is None or (terminal and state.nterm is not None):
            continue
        yield _RewriteState(spelled, state.mods[:pos] + written + state.mods[end:], name if terminal else state.nterm)


def _within_one_substitution(spelled: str, target: str) -> bool:
    """Whether two spellings differ only inside a window that one substitution rewrites."""
    prefix = len(commonprefix((spelled, target)))
    suffix = min(len(commonprefix((spelled[::-1], target[::-1]))), min(len(spelled), len(target)) - prefix)
    return len(spelled) - prefix - suffix <= 2 and len(target) - prefix - suffix <= 2


def _free_cysteine_spellings(residues: str, mods: _SiteMods) -> Iterator[tuple[str, _SiteMods]]:
    """Spell every carbamidomethyl cysteine as a free cysteine beside a glycine, as the string search does."""
    if CAM_MODIFICATION not in mods:
        return
    choices = [
        (("CG", (None, None)), ("GC", (None, None))) if mod == CAM_MODIFICATION else ((residue, (mod,)),)
        for residue, mod in zip(residues, mods, strict=True)
    ]
    for parts in product(*choices):
        yield "".join(part for part, _ in parts), tuple(mod for _, written in parts for mod in written)


def _sited(state: _RewriteState, cterm: Form) -> Form:
    """Write residue and terminal modifications as AlphaBase sites, sorted."""
    residues = [(site, name) for site, name in enumerate(state.mods, start=1) if name]
    return tuple(sorted([*([(0, state.nterm)] if state.nterm else []), *residues, *cterm]))


def requires_n_terminus(name: str) -> bool:
    """Return whether AlphaBase defines a modification only on the peptide's first residue.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import requires_n_terminus
    >>> requires_n_terminus("Gln->pyro-Glu@Q^Any_N-term"), requires_n_terminus("Acetyl@Any_N-term")
    (True, False)
    """
    return modification_metadata(name).position == 1


def move_form(predicted: str, target: str, form: Form) -> Form:
    """Move each modification of a form with its residue onto a reordering of the same residues.

    The k-th occurrence of a residue in ``predicted`` is taken to the k-th occurrence of that residue in
    ``target``, one permutation consistent with both sequences. Terminal modifications stay on their
    terminus.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import move_form
    >>> move_form("MAMSK", "SMAMK", ((1, "Oxidation@M"), (4, "Phospho@S")))
    ((1, 'Phospho@S'), (2, 'Oxidation@M'))
    """
    occurrences: defaultdict[str, list[int]] = defaultdict(list)
    for site, residue in enumerate(target, start=1):
        occurrences[residue].append(site)
    moved = {site: occurrences[residue].pop(0) for site, residue in enumerate(predicted, start=1)}
    return tuple(sorted((moved.get(site, site), name) for site, name in form))


def anchor_bag_reference_forms(peptide: str, form: Form, reference: str) -> set[Form]:
    """Place a predicted modification form on a reference spelling matched through an anchor-bag pattern.

    The reference holds the predicted residues of each bag in another order, without
    substitutions. Each modification moves with its residue: the k-th occurrence of a residue in
    the prediction is the k-th occurrence in the reference (:func:`move_form`). A modification bound
    to the N-terminal residue needs the same first residue.

    Parameters
    ----------
    peptide : str
        Unmodified predicted sequence.
    form : tuple of tuple of (int, str)
        Predicted modifications as AlphaBase sites (0 the N-terminus, -1 the C-terminus) and names.
    reference : str
        Reference spelling of the matched window.

    Returns
    -------
    set of tuple of tuple of (int, str)
        The reference form, sorted by site, or an empty set when the reference does not hold the
        predicted residues.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import anchor_bag_reference_forms
    >>> anchor_bag_reference_forms("WQHYFMPTIDEK", ((6, "Oxidation@M"),), "WQMFYHPTIDEK")
    {((3, 'Oxidation@M'),)}
    """
    predicted = normalize_peptide_sequence(peptide)
    target = normalize_peptide_sequence(reference)
    pinned = any(site == 1 and requires_n_terminus(name) for site, name in form)
    if sorted(predicted) != sorted(target) or (pinned and predicted[0] != target[0]):
        return set()
    return {move_form(predicted, target, form)}


def _unpack_form(predicted: str, form: Form) -> tuple[_RewriteState, Form]:
    """Split AlphaBase modification sites into an initial rewrite state and C-terminal mods."""
    residue_mods = {site: name for site, name in form if site > 0}
    mods = tuple(residue_mods.get(site) for site in range(1, len(predicted) + 1))
    nterm = next((name for site, name in form if site == 0), None)
    cterm = tuple((site, name) for site, name in form if site < 0)
    return _RewriteState(predicted, mods, nterm), cterm


def _initial_states(start: _RewriteState) -> tuple[set[_RewriteState], int]:
    """Seed depth-0 states and return how many leading residues stay frozen during rewrites."""
    states = {start}
    if start.mods[0] not in PYROGLUTAMATE.values():
        return states, 0
    other = "E" if start.spelled[0] == "Q" else "Q"
    states.add(_RewriteState(other + start.spelled[1:], (PYROGLUTAMATE[other], *start.mods[1:]), start.nterm))
    return states, 1


def _free_cysteine_matches(start: _RewriteState, target: str) -> set[_RewriteState]:
    """Return unalkylated free-cysteine spellings matching ``target``."""
    return {
        _RewriteState(spelled, spelled_mods, start.nterm)
        for spelled, spelled_mods in _free_cysteine_spellings(start.spelled, start.mods)
        if spelled == target
    }


def _search_target_states(
    initial: set[_RewriteState],
    target: str,
    frozen: int,
    table: dict[str, tuple[str, ...]],
    max_substitutions: int,
) -> set[_RewriteState]:
    """Replay swap-table substitutions breadth-first and return the shallowest states spelling ``target``."""
    level = set(initial)
    seen = set(initial)
    for remaining in range(max_substitutions, 0, -1):
        matches = {state for state in level if state.spelled == target}
        if matches:
            return matches
        level = {
            following
            for state in level
            if remaining > 1 or _within_one_substitution(state.spelled, target)
            for following in _rewrites(state, frozen, table)
        } - seen
        seen |= level
    return {state for state in level if state.spelled == target}


def reference_forms(
    peptide: str,
    form: Form,
    reference: str,
    table: dict[str, tuple[str, ...]],
    options: MassEquivalentSearchOptions,
) -> set[Form]:
    """Place a predicted modification form on the reference spelling that explains the prediction.

    The substitutions of :func:`variant_map` are replayed on the predicted form until it spells
    the reference. A mass-equivalent swap writes unmodified residues, a deamidation or
    carbamidomethyl reading puts its modification on the residue it writes or on the N-terminus,
    and a predicted pyroglutamate is also read as the pyroglutamate of the other residue that
    forms it. A modified residue is never rewritten, only moved by a swap that reorders it with
    its neighbour, and the first residue of a pyroglutamate prediction stays in place, so the
    reference form weighs what the predicted form weighs.

    Parameters
    ----------
    peptide : str
        Unmodified predicted sequence.
    form : tuple of tuple of (int, str)
        Predicted modifications as AlphaBase sites (0 the N-terminus, -1 the C-terminus) and names.
    reference : str
        Reference spelling of the matched window.
    table : dict of str to tuple of str
        Swap table from :func:`build_swap_table`.
    options : MassEquivalentSearchOptions
        Substitution depth and whether the sample is alkylated.

    Returns
    -------
    set of tuple of tuple of (int, str)
        Reference forms reached with the fewest substitutions, sorted by site, or an empty set
        when none is reached within ``options.max_substitutions``.

    Example
    -------
    >>> from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions, build_swap_table, reference_forms
    >>> options = MassEquivalentSearchOptions(max_substitutions=2)
    >>> table = build_swap_table()
    >>> reference_forms("QFTPPVQAAYQK", ((1, "Gln->pyro-Glu@Q^Any_N-term"),), "EFTPPVQAAYQK", table, options)
    {((1, 'Glu->pyro-Glu@E^Any_N-term'),)}
    >>> reference_forms("PEPWIDEK", ((4, "Oxidation@W"),), "PEPADIDEK", table, options)
    set()
    >>> sorted(reference_forms("GKVIDDAK", (), "KVLDNAK", table, options))
    [((0, 'Carbamidomethyl@Any_N-term'), (5, 'Deamidated@N')), ((1, 'Carbamidomethyl@K'), (5, 'Deamidated@N'))]
    """
    predicted = normalize_peptide_sequence(peptide)
    target = normalize_peptide_sequence(reference)
    if options.carbamidomethyl_amines:
        table = _with_readings(table, CARBAMIDOMETHYL_READINGS)

    start, cterm = _unpack_form(predicted, form)
    initial, frozen = _initial_states(start)
    matched = set() if options.carbamidomethyl_amines else _free_cysteine_matches(start, target)
    if matched:
        matched |= {state for state in initial if state.spelled == target}
    else:
        matched = _search_target_states(initial, target, frozen, table, options.max_substitutions)
    return {_sited(state, cterm) for state in matched}


def find_mass_equivalent_matches(
    peptides: set[str],
    fasta: dict[str, str],
    peptide_to_modified: dict[str, set[str]] | None = None,
    options: MassEquivalentSearchOptions | None = None,
    workers: int = 1,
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
    workers : int, optional
        Forked processes. With one batch they scan disjoint slices of the
        reference. With several batches each one expands and searches whole
        batches against the full reference, so the count bounds both speed and
        the memory of the concurrent variant indexes.

    Returns
    -------
    set[str]
        Original peptides explained by the FASTA.
    """
    return set(matching_mass_equivalent_variants(peptides, fasta, peptide_to_modified, options, workers))


def matching_mass_equivalent_variants(
    peptides: set[str] | list[str],
    fasta: dict[str, str],
    peptide_to_modified: dict[str, set[str]] | None = None,
    options: MassEquivalentSearchOptions | None = None,
    workers: int = 1,
) -> dict[str, set[str]]:
    """Map original peptides to their mass-equivalent variants found in a FASTA.

    Parameters
    ----------
    peptides : set or list of str
        Original peptides to attribute to the FASTA.
    fasta : dict of str to str
        Reference protein sequences keyed by identifier.
    peptide_to_modified : dict of str to set of str, optional
        Modified prediction strings giving modification-specific variants.
    options : MassEquivalentSearchOptions, optional
        Variant generation and batching settings.
    workers : int, optional
        Forked processes, as in :func:`find_mass_equivalent_matches`.

    Returns
    -------
    dict of str to set of str
        Each explained peptide mapped to its I/L-normalized matching variants.
    """
    if not peptides:
        return {}
    options = options or MassEquivalentSearchOptions()
    if options.chunk_size is not None and options.chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {options.chunk_size}")

    table = build_swap_table()
    ordered = sorted(peptides)
    batch_size = options.chunk_size or len(ordered)
    starts = list(range(0, len(ordered), batch_size))
    reference_workers = workers if len(starts) == 1 else 1

    def scan_chunks(starts: list[int]) -> dict[str, set[str]]:
        explained: dict[str, set[str]] = defaultdict(set)
        for start in starts:
            variants = variant_map(ordered[start : start + batch_size], table, peptide_to_modified, options)
            for variant in matched_peptides(variants, fasta, normalize_peptide_sequence, reference_workers):
                for peptide in variants[variant]:
                    explained[peptide].add(variant)
        return explained

    parts = scan_protein_slices(scan_chunks, starts, min(workers, len(starts)))
    return {peptide: variants for explained in parts for peptide, variants in explained.items()}
