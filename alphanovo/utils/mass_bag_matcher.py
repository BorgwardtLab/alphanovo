"""Modification-aware mass-bag matching for FASTA extension.

A query carries one fixed mass for every predicted residue token. Brackets only say
which consecutive token masses form an unresolved bag; the bag target is computed by
summing those masses. The visible residue letters are provenance, not the source of
the target mass.

Only the reference side is expanded. Canonical reference residues may carry the
fixed common set: N/Q deamidation, C carbamidomethylation, M oxidation, and S/T/Y
phosphorylation. A modification locally required in a resolved region is free.
Modifications inside bags share one hard-coded limit of two across the whole query.
Canonical decompositions such as N and GG emerge from their masses without consuming
that budget.

The exhaustive matcher is the correctness oracle. The indexed matcher is wired into
``extend_fasta`` and uses mass-generated resolved seeds before applying the same
semantic verification around each candidate.

* Every residue mass is positive, so ``cummass`` is strictly increasing.
* The smallest residue mass (57.02) exceeds twice the tolerance (0.02), so at most
  one canonical window length per start can be in tolerance.
* Separators and non-standard residues carry SENTINEL_MASS, so no bag can span a
  protein boundary or an unknown residue. ``LIGHTEST`` is only a valid bound while
  that holds.
* Matches are reported in ascending proteome order, so ``find_any`` is deterministic
  and returns what a full scan would have reported first.
"""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cache
from itertools import combinations_with_replacement, product

import numpy as np
import torch

from alphanovo.constants import MODIFICATIONS
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.anchor_bag_matcher import (
    SEPARATOR,
    FlatProteome,
    find_anchor_positions,
    normalize_il,
    parse_pattern,
)
from alphanovo.utils.mass_equivalent import AA_MASS, MASS_TOL

SENTINEL_MASS = 1e6
"""Mass for separators and non-standard residues.

Correctness does not depend on this value. Protein boundaries are enforced
structurally, by requiring a match to lie within one protein, and unknown residues
are excluded by the same span check plus this mass never matching a real bag. The
magnitude only buys early rejection, and is capped by float64 precision: the
sentinel dominates ``cummass``, so at 1e9 the rounding error of a window-mass
difference reaches 0.03 Da and exceeds MASS_TOL. At 1e6 it is 3e-5 Da.
"""

LIGHTEST = 57.02146
"""Glycine. Valid only because separators carry SENTINEL_MASS, so nothing is lighter."""

HEAVIEST = 186.07931
"""Tryptophan."""

MAX_BAG_VARIABLE_MODIFICATIONS = 2
"""Shared reference-modification budget across all bags in one query."""

MAX_RESOLVED_SEGMENT_LENGTH = 2
"""Largest local query/reference decomposition considered in resolved regions."""

COMMON_REFERENCE_MODIFICATIONS = {
    "N": (MODIFICATIONS["[Deamidated@N]"],),
    "Q": (MODIFICATIONS["[Deamidated@Q]"],),
    "C": (MODIFICATIONS["[Carbamidomethyl@C]"],),
    "M": (MODIFICATIONS["[Oxidation@M]"],),
    "S": (MODIFICATIONS["[Phospho@S]"],),
    "T": (MODIFICATIONS["[Phospho@T]"],),
    "Y": (MODIFICATIONS["[Phospho@Y]"],),
}
"""Fixed first-pass modification deltas available on canonical reference residues."""

REFERENCE_RESIDUES = tuple(dict.fromkeys(normalize_il(residue) for residue in AA_MASS))
"""Canonical I/L-normalized residues used to generate resolved seed variants."""

REFERENCE_MODIFICATION_CLASSES = (
    (MODIFICATIONS["[Deamidated@N]"], "NQ"),
    (MODIFICATIONS["[Carbamidomethyl@C]"], "C"),
    (MODIFICATIONS["[Oxidation@M]"], "M"),
    (MODIFICATIONS["[Phospho@S]"], "STY"),
)
"""Distinct modification offsets and the canonical residues that support them."""


@dataclass(frozen=True, slots=True)
class ModificationPattern:
    """One reachable reference-side offset and its residue requirements."""

    offset: float
    required_counts: tuple[int, ...]
    used: int


def _build_modification_patterns() -> tuple[ModificationPattern, ...]:
    class_count = len(REFERENCE_MODIFICATION_CLASSES)
    patterns = [ModificationPattern(0.0, (0,) * class_count, 0)]
    for used in range(1, MAX_BAG_VARIABLE_MODIFICATIONS + 1):
        for class_indices in combinations_with_replacement(range(class_count), used):
            counts = [0] * class_count
            offset = 0.0
            for class_index in class_indices:
                counts[class_index] += 1
                offset += REFERENCE_MODIFICATION_CLASSES[class_index][0]
            patterns.append(ModificationPattern(offset, tuple(counts), used))
    return tuple(patterns)


REFERENCE_MODIFICATION_PATTERNS = _build_modification_patterns()
"""All zero-, one-, and two-modification offsets available to a reference window."""


def _build_reference_residue_tables() -> tuple[np.ndarray, np.ndarray]:
    """Compile byte-indexed canonical masses and optional modification offsets."""
    masses = np.zeros(256, dtype=np.float64)
    modifications = np.zeros(256, dtype=np.float64)
    for residue, mass in AA_MASS.items():
        normalized = normalize_il(residue)
        masses[ord(normalized)] = mass
        deltas = COMMON_REFERENCE_MODIFICATIONS.get(normalized, ())
        if len(deltas) > 1:
            raise ValueError(f"Reference residue {normalized} has multiple modification offsets.")
        if deltas:
            modifications[ord(normalized)] = deltas[0]
    return masses, modifications


REFERENCE_RESIDUE_MASSES, REFERENCE_RESIDUE_MODIFICATIONS = _build_reference_residue_tables()

N_TERMINAL_LOCATIONS = {"Any_N-term", "Protein_N-term"}
C_TERMINAL_LOCATIONS = {"Any_C-term", "Protein_C-term"}


def _prediction_mass_destination(token_name: str) -> str:
    """Return the residue or terminal position receiving a token's mass."""
    if len(token_name) == 1 and token_name in AA_MASS:
        return "residue"
    if token_name.startswith("<") or "@" not in token_name:
        raise ValueError(f"Unsupported non-residue prediction token: {token_name}.")

    location = token_name.rsplit("@", 1)[1].rstrip("]")
    base_residue = location.split("^", 1)[0]
    if len(base_residue) == 1 and base_residue in AA_MASS:
        return "residue"
    if location in N_TERMINAL_LOCATIONS:
        return "n_terminal"
    if location in C_TERMINAL_LOCATIONS:
        return "c_terminal"
    raise ValueError(f"Unsupported non-residue prediction token: {token_name}.")


def residue_mass_table() -> np.ndarray:
    """Byte value -> residue mass, sentinel for anything not a standard residue."""
    table = np.full(256, SENTINEL_MASS, dtype=np.float64)
    for residue, mass in AA_MASS.items():
        table[ord(normalize_il(residue))] = mass
    return table


@dataclass(slots=True)
class MassProteome:
    """Reusable flat-proteome mass and modification index."""

    buffer: np.ndarray
    protein_ids: list[str]
    protein_starts: np.ndarray
    protein_ends: np.ndarray
    cummass: np.ndarray
    modification_positions: tuple[np.ndarray, ...]
    invalid_positions: np.ndarray


def build_mass_proteome(
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_il,
    pad: int = 64,
) -> MassProteome:
    sequences = [normalizer(seq) for seq in fasta.values()]
    spans = np.fromiter((len(seq) + 1 for seq in sequences), dtype=np.int64, count=len(sequences))
    starts = np.concatenate(([0], np.cumsum(spans)[:-1])) if sequences else np.zeros(0, dtype=np.int64)
    ends = starts + np.fromiter(map(len, sequences), dtype=np.int64, count=len(sequences))
    text = SEPARATOR.join(sequences) + SEPARATOR * (pad + 1)
    buffer = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    cummass = np.zeros(buffer.size + 1, dtype=np.float64)
    np.cumsum(residue_mass_table()[buffer], out=cummass[1:])

    modification_positions = tuple(
        np.flatnonzero(np.isin(buffer, np.fromiter(map(ord, residues), dtype=np.uint8))).astype(np.int32)
        for _, residues in REFERENCE_MODIFICATION_CLASSES
    )
    valid_bytes = np.zeros(256, dtype=bool)
    valid_bytes[np.fromiter((ord(residue) for residue in REFERENCE_RESIDUES), dtype=np.uint8)] = True
    invalid_positions = np.flatnonzero(~valid_bytes[buffer]).astype(np.int32)
    return MassProteome(
        buffer,
        list(fasta),
        starts,
        ends,
        cummass,
        modification_positions,
        invalid_positions,
    )


@dataclass(frozen=True, slots=True)
class MassBagQuery:
    """Visible anchor-bag pattern plus one mass per prediction residue.

    Parameters
    ----------
    pattern : str
        Human-readable anchor-bag pattern such as PEP[NT]IDE.
    residue_masses : tuple[float, ...]
        Ordered masses of the original prediction residue tokens, before bag
        grouping. Modified residue tokens therefore retain their predicted mass.
    """

    pattern: str
    residue_masses: tuple[float, ...]

    def __post_init__(self) -> None:
        elements = parse_pattern(self.pattern)
        if any(not isinstance(element, str) and sum(element.values()) < 2 for element in elements):
            raise ValueError("Unresolved bags must contain at least two prediction residues.")
        residue_count = sum(len(element) if isinstance(element, str) else sum(element.values()) for element in elements)
        masses = tuple(float(mass) for mass in self.residue_masses)
        if residue_count == 0:
            raise ValueError("Mass-bag queries must contain at least one residue.")
        if len(masses) != residue_count:
            raise ValueError(f"Pattern contains {residue_count} residues but received {len(masses)} prediction masses.")
        if any(not math.isfinite(mass) or mass <= 0 for mass in masses):
            raise ValueError("Prediction residue masses must be finite and positive.")
        object.__setattr__(self, "residue_masses", masses)

    @classmethod
    def from_tokens(
        cls,
        pattern: str,
        prediction_tokens: Iterable[int] | torch.Tensor,
        alphabet: Alphabet,
    ) -> "MassBagQuery":
        """Build a query from the original model token IDs.

        Special framing tokens are removed. Residue-specific modified tokens
        contribute their full token mass. Standalone N- and C-terminal modification
        masses attach to the first and last prediction residue, respectively, before
        bracket grouping.

        Parameters
        ----------
        pattern : str
            Human-readable anchor-bag grouping for the prediction.
        prediction_tokens : Iterable[int] | torch.Tensor
            Original model token IDs, optionally including CLS, PAD, and EOS.
        alphabet : Alphabet
            Tokenizer that produced the IDs.

        Returns
        -------
        MassBagQuery
            Query retaining one fixed mass per predicted residue.

        Raises
        ------
        ValueError
            If a non-residue token remains or the pattern and token counts differ.
        """
        if isinstance(prediction_tokens, torch.Tensor):
            if prediction_tokens.ndim != 1:
                raise ValueError(f"Expected one token sequence, got {prediction_tokens.ndim} dimensions.")
            token_ids = prediction_tokens.detach().cpu().tolist()
        else:
            token_ids = [int(token_id) for token_id in prediction_tokens]

        residue_masses: list[float] = []
        terminal_masses = {"n_terminal": 0.0, "c_terminal": 0.0}
        for token_id in token_ids:
            if token_id == alphabet.eos_idx:
                break
            if token_id in {alphabet.cls_idx, alphabet.padding_idx}:
                continue
            token_name = alphabet.idx_to_tok[token_id]
            destination = _prediction_mass_destination(token_name)
            if destination == "residue":
                residue_masses.append(alphabet.idx_to_mass[token_id])
            else:
                terminal_masses[destination] += alphabet.idx_to_mass[token_id]

        if not residue_masses and any(terminal_masses.values()):
            raise ValueError("A terminal modification token requires at least one prediction residue.")
        if residue_masses:
            residue_masses[0] += terminal_masses["n_terminal"]
            residue_masses[-1] += terminal_masses["c_terminal"]

        return cls(pattern, tuple(residue_masses))


@dataclass(frozen=True, slots=True)
class ResolvedMassBlock:
    """Ordered prediction masses from one resolved region."""

    masses: tuple[float, ...]
    prefix_masses: tuple[float, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        prefix = [0.0]
        for mass in self.masses:
            prefix.append(prefix[-1] + mass)
        object.__setattr__(self, "prefix_masses", tuple(prefix))


@dataclass(frozen=True, slots=True)
class BagMass:
    """Summed prediction mass for one unresolved bag."""

    mass: float


def prepare_mass_query(
    query: MassBagQuery,
    normalizer: Callable[[str], str] = normalize_il,
) -> tuple[ResolvedMassBlock | BagMass, ...]:
    """Derive resolved targets and bag sums from ordered prediction masses.

    Parameters
    ----------
    query : MassBagQuery
        Pattern and one mass per original prediction residue.
    normalizer : Callable[[str], str]
        Pattern normalizer. It affects visible provenance only.

    Returns
    -------
    tuple[ResolvedMassBlock | BagMass, ...]
        Ordered matching elements. Every bag mass is computed here by summing
        the corresponding original prediction-token masses.
    """
    prepared: list[ResolvedMassBlock | BagMass] = []
    offset = 0
    for element in parse_pattern(query.pattern, normalizer):
        length = len(element) if isinstance(element, str) else sum(element.values())
        masses = query.residue_masses[offset : offset + length]
        if isinstance(element, str):
            prepared.append(ResolvedMassBlock(masses))
        else:
            prepared.append(BagMass(sum(masses)))
        offset += length
    return tuple(prepared)


@cache
def _reference_fragment_masses(fragment: str) -> tuple[float, ...]:
    """Return every common-modification mass reachable for a short fragment."""
    masses = {0.0}
    canonical_mass = 0.0
    for residue in fragment:
        canonical_mass += AA_MASS[residue]
        previous = tuple(masses)
        for offset in previous:
            for delta in COMMON_REFERENCE_MODIFICATIONS.get(residue, ()):
                masses.add(offset + delta)
    return tuple(canonical_mass + offset for offset in masses)


@cache
def _reference_fragment_mass_catalog() -> tuple[np.ndarray, tuple[str, ...]]:
    """Build the finite mass-sorted catalog of one/two-residue explanations."""
    entries: list[tuple[float, str]] = []
    for length in range(1, MAX_RESOLVED_SEGMENT_LENGTH + 1):
        for residues in product(REFERENCE_RESIDUES, repeat=length):
            fragment = "".join(residues)
            entries.extend((mass, fragment) for mass in _reference_fragment_masses(fragment))
    entries.sort()
    return np.fromiter((mass for mass, _ in entries), dtype=np.float64), tuple(fragment for _, fragment in entries)


@cache
def _reference_fragments_matching_mass(target_mass: float) -> tuple[str, ...]:
    """Look up canonical one/two-residue explanations for a fixed mass."""
    masses, fragments = _reference_fragment_mass_catalog()
    lower = int(np.searchsorted(masses, target_mass - MASS_TOL))
    upper = int(np.searchsorted(masses, target_mass + MASS_TOL, side="right"))
    return tuple(sorted(set(fragments[lower:upper])))


@cache
def _resolved_reference_variants(masses: tuple[float, ...]) -> tuple[str, ...]:
    """Generate reference strings satisfying one short resolved prediction seed."""
    prefix_masses = [0.0]
    for mass in masses:
        prefix_masses.append(prefix_masses[-1] + mass)

    states: list[set[str]] = [set() for _ in range(len(masses) + 1)]
    states[0].add("")
    for query_start in range(len(masses)):
        if not states[query_start]:
            continue
        max_query_end = min(len(masses), query_start + MAX_RESOLVED_SEGMENT_LENGTH)
        for query_end in range(query_start + 1, max_query_end + 1):
            target_mass = prefix_masses[query_end] - prefix_masses[query_start]
            fragments = _reference_fragments_matching_mass(target_mass)
            states[query_end].update(prefix + fragment for prefix in states[query_start] for fragment in fragments)
    return tuple(sorted(states[-1]))


FANOUT_SATURATION = 10**9
"""Ceiling for the variant fan-out bound; beyond this the exact value is irrelevant."""


def _resolved_block_fanout_bound(masses: tuple[float, ...]) -> int:
    """Upper-bound the reference-variant count of one resolved block without
    materializing any variant string.

    Mirrors the segmentation DP of ``_resolved_reference_variants`` but propagates
    path counts instead of string sets, so it never allocates more than O(L) ints.
    Shared strings across paths make this an overestimate, which is the safe
    direction for scheduling decisions.
    """
    catalog_masses, _ = _reference_fragment_mass_catalog()
    prefix_masses = [0.0]
    for mass in masses:
        prefix_masses.append(prefix_masses[-1] + mass)

    counts = [0] * (len(masses) + 1)
    counts[0] = 1
    for query_start in range(len(masses)):
        if counts[query_start] == 0:
            continue
        max_query_end = min(len(masses), query_start + MAX_RESOLVED_SEGMENT_LENGTH)
        for query_end in range(query_start + 1, max_query_end + 1):
            target_mass = prefix_masses[query_end] - prefix_masses[query_start]
            lower = int(np.searchsorted(catalog_masses, target_mass - MASS_TOL))
            upper = int(np.searchsorted(catalog_masses, target_mass + MASS_TOL, side="right"))
            counts[query_end] = min(FANOUT_SATURATION, counts[query_end] + counts[query_start] * (upper - lower))
    return counts[-1]


def query_seed_variant_bound(
    query: MassBagQuery,
    normalizer: Callable[[str], str] = normalize_il,
) -> int:
    """Upper-bound the total seed-variant fan-out of a query without materializing it.

    Materializing a pathological seed's variants (and their occurrence index) can
    take tens of GiB, so schedulers must be able to identify such queries safely
    beforehand. Bounds are summed over the blocks that could serve as seeds.

    Parameters
    ----------
    query : MassBagQuery
        Query whose seed fan-out is bounded.
    normalizer : Callable[[str], str]
        Normalizer applied to the pattern, as in ``mass_bag_search``.

    Returns
    -------
    int
        Saturating upper bound on the summed variant count over eligible seeds;
        0 for queries with no eligible seed.
    """
    elements = prepare_mass_query(query, normalizer)
    resolved_count = sum(len(element.masses) for element in elements if isinstance(element, ResolvedMassBlock))
    if resolved_count < 4:
        return 0
    longest_block = max(
        (len(element.masses) for element in elements if isinstance(element, ResolvedMassBlock)),
        default=0,
    )
    minimum_seed_length = 4 if longest_block >= 4 else 3
    total = 0
    for element in elements:
        if isinstance(element, ResolvedMassBlock) and len(element.masses) >= minimum_seed_length:
            total = min(FANOUT_SATURATION, total + _resolved_block_fanout_bound(element.masses))
    return total


def clear_query_caches() -> None:
    """Drop query-derived memoization to keep long multi-batch runs bounded.

    The variant and fragment caches key on query-specific masses, so successive
    large query batches accumulate entries they will never share. Chunked callers
    clear them between batches. The fixed-size fragment catalog is kept.
    """
    _resolved_reference_variants.cache_clear()
    _reference_fragments_matching_mass.cache_clear()


@dataclass(frozen=True, slots=True)
class IndexedMassQuery:
    """Query split around a resolved seed and its reference variants."""

    reversed_prefix: tuple[ResolvedMassBlock | BagMass, ...]
    suffix: tuple[ResolvedMassBlock | BagMass, ...]
    variants: tuple[str, ...]


def _prepare_indexed_queries(
    elements: tuple[ResolvedMassBlock | BagMass, ...],
) -> tuple[IndexedMassQuery, ...]:
    """Compile every eligible resolved seed for later occurrence-based selection."""
    resolved_count = sum(len(element.masses) for element in elements if isinstance(element, ResolvedMassBlock))
    if resolved_count < 4:
        return ()

    longest_block = max(
        (len(element.masses) for element in elements if isinstance(element, ResolvedMassBlock)),
        default=0,
    )
    minimum_seed_length = 4 if longest_block >= 4 else 3
    candidates: list[IndexedMassQuery] = []
    for element_index, element in enumerate(elements):
        if not isinstance(element, ResolvedMassBlock) or len(element.masses) < minimum_seed_length:
            continue
        variants = _resolved_reference_variants(element.masses)
        if not variants:
            continue
        prefix = tuple(elements[:element_index])
        candidates.append(
            IndexedMassQuery(
                _reverse_query_elements(prefix),
                tuple(elements[element_index + 1 :]),
                variants,
            )
        )
    return tuple(candidates)


def _select_indexed_query(
    candidates: tuple[IndexedMassQuery, ...],
    positions: dict[str, np.ndarray],
) -> IndexedMassQuery:
    """Select the seed producing the fewest actual proteome occurrences."""

    def cost(candidate: IndexedMassQuery) -> tuple[int, int]:
        occurrences = sum(positions[variant].size for variant in candidate.variants if variant in positions)
        return occurrences, len(candidate.variants)

    return min(candidates, key=cost)


@dataclass(frozen=True, slots=True)
class ReferenceCursor:
    """Protein bounds and traversal direction for one verification walk."""

    proteome: MassProteome
    protein_start: int
    protein_end: int
    direction: int

    def __post_init__(self) -> None:
        if self.direction not in {-1, 1}:
            raise ValueError(f"Direction must be -1 or 1, got {self.direction}.")


def _reference_segment_matches(
    cursor: ReferenceCursor,
    start: int,
    target_mass: float,
    max_modifications: int,
    max_length: int | None = None,
) -> set[tuple[int, int]]:
    """Walk one short candidate using byte-indexed residue chemistry."""
    offsets: list[set[float]] = [set() for _ in range(max_modifications + 1)]
    offsets[0].add(0.0)
    canonical_mass = 0.0
    matches: set[tuple[int, int]] = set()
    maximum_steps = cursor.protein_end - cursor.protein_start if max_length is None else max_length
    boundary = start

    for _ in range(maximum_steps):
        residue_index = boundary if cursor.direction == 1 else boundary - 1
        if residue_index < cursor.protein_start or residue_index >= cursor.protein_end:
            break
        residue_byte = cursor.proteome.buffer[residue_index]
        residue_mass = REFERENCE_RESIDUE_MASSES[residue_byte]
        if residue_mass == 0.0:
            break

        canonical_mass += residue_mass
        delta = REFERENCE_RESIDUE_MODIFICATIONS[residue_byte]
        if delta:
            for used in range(max_modifications - 1, -1, -1):
                offsets[used + 1].update(offset + delta for offset in offsets[used])
        boundary += cursor.direction

        if canonical_mass > target_mass + MASS_TOL:
            break
        for used, possible_offsets in enumerate(offsets):
            if any(abs(canonical_mass + offset - target_mass) <= MASS_TOL for offset in possible_offsets):
                matches.add((boundary, used))
    return matches


def _resolved_block_ends(
    block: ResolvedMassBlock,
    cursor: ReferenceCursor,
    reference_start: int,
) -> set[int]:
    """Align one resolved block by local 1/2-residue mass equivalences."""
    states = {(0, reference_start)}
    complete: set[int] = set()
    while states:
        query_start, current_reference = states.pop()
        if query_start == len(block.masses):
            complete.add(current_reference)
            continue

        max_query_end = min(len(block.masses), query_start + MAX_RESOLVED_SEGMENT_LENGTH)
        for query_end in range(query_start + 1, max_query_end + 1):
            target_mass = block.prefix_masses[query_end] - block.prefix_masses[query_start]
            reference_matches = _reference_segment_matches(
                cursor,
                current_reference,
                target_mass,
                max_modifications=MAX_RESOLVED_SEGMENT_LENGTH,
                max_length=MAX_RESOLVED_SEGMENT_LENGTH,
            )
            states.update((query_end, reference_end) for reference_end, _ in reference_matches)

    return complete


def _advance_query_elements(
    elements: tuple[ResolvedMassBlock | BagMass, ...],
    cursor: ReferenceCursor,
    start: int,
) -> set[tuple[int, int]]:
    """Return endpoint and bag-budget states after matching query elements."""
    states = {(start, 0)}
    for element in elements:
        next_states: set[tuple[int, int]] = set()
        for reference_start, bag_modifications in states:
            if isinstance(element, ResolvedMassBlock):
                next_states.update(
                    (reference_end, bag_modifications)
                    for reference_end in _resolved_block_ends(element, cursor, reference_start)
                )
                continue

            remaining = MAX_BAG_VARIABLE_MODIFICATIONS - bag_modifications
            for reference_end, used in _reference_segment_matches(
                cursor,
                reference_start,
                element.mass,
                max_modifications=remaining,
            ):
                next_states.add((reference_end, bag_modifications + used))
        if not next_states:
            return set()
        states = next_states
    return states


def _query_matches_at(
    elements: tuple[ResolvedMassBlock | BagMass, ...],
    cursor: ReferenceCursor,
    start: int,
) -> bool:
    """Match one continuous reference alignment beginning at the given start."""
    return bool(_advance_query_elements(elements, cursor, start))


def _reverse_query_elements(
    elements: tuple[ResolvedMassBlock | BagMass, ...],
) -> tuple[ResolvedMassBlock | BagMass, ...]:
    """Reverse query elements for matching the prefix leftward from a seed."""
    reversed_elements: list[ResolvedMassBlock | BagMass] = []
    for element in reversed(elements):
        if isinstance(element, ResolvedMassBlock):
            reversed_elements.append(ResolvedMassBlock(tuple(reversed(element.masses))))
        else:
            reversed_elements.append(element)
    return tuple(reversed_elements)


def mass_bag_search_exhaustive(
    queries: Iterable[MassBagQuery],
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_il,
    *,
    find_any: bool = False,
) -> tuple[
    set[MassBagQuery],
    dict[MassBagQuery, set[str]],
    dict[str, set[MassBagQuery]],
]:
    """Exhaustively search fixed prediction masses against references.

    Parameters
    ----------
    queries : Iterable[MassBagQuery]
        Visible patterns paired with their original prediction-token masses.
    fasta : dict[str, str]
        Protein identifiers mapped to canonical reference sequences.
    normalizer : Callable[[str], str]
        Normalizer applied to reference sequences.
    find_any : bool
        Keep only the first matching protein in FASTA order for each query.

    Returns
    -------
    tuple[set[MassBagQuery], dict[MassBagQuery, set[str]], dict[str, set[MassBagQuery]]]
        Unmatched queries, query-to-protein matches, and protein-to-query matches.

    This is the semantic oracle for testing the indexed implementation and is not
    suitable for a full proteome.
    """
    query_list = list(queries)
    if not query_list:
        return set(), {}, {}

    prepared = {query: prepare_mass_query(query, normalizer) for query in query_list}
    proteome = build_mass_proteome(fasta, normalizer)
    query_to_proteins: dict[MassBagQuery, set[str]] = {}
    protein_to_queries: dict[str, set[MassBagQuery]] = {}
    for query, elements in prepared.items():
        for protein_index, protein in enumerate(proteome.protein_ids):
            protein_start = int(proteome.protein_starts[protein_index])
            protein_end = int(proteome.protein_ends[protein_index])
            cursor = ReferenceCursor(proteome, protein_start, protein_end, 1)
            matched = any(_query_matches_at(elements, cursor, start) for start in range(protein_start, protein_end))
            if not matched:
                continue
            query_to_proteins.setdefault(query, set()).add(protein)
            protein_to_queries.setdefault(protein, set()).add(query)
            if find_any:
                break

    return set(query_list) - set(query_to_proteins), query_to_proteins, protein_to_queries


def _indexed_seed_matches(
    indexed: IndexedMassQuery,
    seed_length: int,
    cursor: ReferenceCursor,
    seed_start: int,
) -> bool:
    """Verify both sides of one located seed and combine their bag budgets."""
    reverse_cursor = ReferenceCursor(
        cursor.proteome,
        cursor.protein_start,
        cursor.protein_end,
        -1,
    )
    left_states = _advance_query_elements(indexed.reversed_prefix, reverse_cursor, seed_start)
    if not left_states:
        return False

    suffix_start = seed_start + seed_length
    right_states = _advance_query_elements(indexed.suffix, cursor, suffix_start)
    if not right_states:
        return False

    left_budget = min(used for _, used in left_states)
    right_budget = min(used for _, used in right_states)
    return left_budget + right_budget <= MAX_BAG_VARIABLE_MODIFICATIONS


def _seed_candidates(
    indexed: IndexedMassQuery,
    positions: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return global seed positions and reference lengths in proteome order."""
    located = [(positions[variant], len(variant)) for variant in indexed.variants if variant in positions]
    if not located:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int16)
    if len(located) == 1:
        variant_positions, length = located[0]
        return variant_positions, np.full(variant_positions.size, length, dtype=np.int16)

    global_positions = np.concatenate([variant_positions for variant_positions, _ in located])
    variant_lengths = np.repeat(
        np.fromiter((length for _, length in located), dtype=np.int16, count=len(located)),
        [variant_positions.size for variant_positions, _ in located],
    )
    order = np.argsort(global_positions, kind="stable")
    return global_positions[order], variant_lengths[order]


def _bounded_mass_endpoints(
    proteome: MassProteome,
    starts: np.ndarray,
    canonical_target: float,
    direction: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bisect nearby cumulative-mass boundaries for an array of starts."""
    low = max(1, math.ceil((canonical_target - MASS_TOL) / HEAVIEST))
    high = math.floor((canonical_target + MASS_TOL) / LIGHTEST)
    if high < low:
        return starts, np.zeros(starts.size, dtype=bool)

    cummass = proteome.cummass
    target = cummass[starts] + direction * canonical_target
    lengths = np.full(starts.size, low, dtype=np.int64)
    upper = np.full(starts.size, high, dtype=np.int64)
    limit = cummass.size - 1
    while True:
        active = lengths < upper
        if not active.any():
            break
        midpoint = (lengths + upper) // 2
        probe = np.clip(starts + direction * midpoint, 0, limit)
        before_target = cummass[probe] < target if direction == 1 else cummass[probe] > target
        advance = active & before_target
        lengths = np.where(advance, midpoint + 1, lengths)
        upper = np.where(active & ~before_target, midpoint, upper)

    endpoints = np.clip(starts + direction * lengths, 0, limit)
    matched = np.abs(cummass[endpoints] - target) <= MASS_TOL
    missed = np.flatnonzero(~matched)
    if missed.size:
        shorter = np.maximum(lengths[missed] - 1, 0)
        neighbor = np.clip(starts[missed] + direction * shorter, 0, limit)
        nearby = np.abs(cummass[neighbor] - target[missed]) <= MASS_TOL
        rescued = missed[nearby]
        endpoints[rescued] = neighbor[nearby]
        matched[rescued] = True
    return endpoints, matched


def _batch_window_supports_pattern(
    proteome: MassProteome,
    starts: np.ndarray,
    ends: np.ndarray,
    pattern: ModificationPattern,
) -> np.ndarray:
    """Check modification requirements for many candidate windows."""
    low = np.minimum(starts, ends)
    high = np.maximum(starts, ends)
    valid = np.searchsorted(proteome.invalid_positions, high) == np.searchsorted(proteome.invalid_positions, low)
    for positions, required in zip(
        proteome.modification_positions,
        pattern.required_counts,
        strict=True,
    ):
        if required == 0:
            continue
        available = np.searchsorted(positions, high) - np.searchsorted(positions, low)
        valid &= available >= required
    return valid


@dataclass(frozen=True, slots=True)
class BagCandidateBatch:
    """Candidate boundaries sharing one bag target and direction."""

    proteome: MassProteome
    starts: np.ndarray
    protein_starts: np.ndarray
    protein_ends: np.ndarray
    target_mass: float
    direction: int


def _batch_bag_matches_by_length(
    batch: BagCandidateBatch,
    minimum_length: int,
    maximum_length: int,
) -> np.ndarray:
    """Test every plausible short window length with vectorized mass reads.

    A window of length L that could ever reach the target has canonical mass in
    [L*LIGHTEST, L*HEAVIEST]: any window touching a separator or non-standard
    residue carries SENTINEL_MASS and fails every mass test. Patterns whose
    offset places the target outside that band are skipped with a scalar check.
    A window residual selects at most one pattern offset per length, so the
    pending mask does not need refreshing inside the pattern loop.
    """
    matched = np.zeros(batch.starts.size, dtype=bool)
    cummass = batch.proteome.cummass
    limit = cummass.size - 1
    for length in range(minimum_length, maximum_length + 1):
        feasible = [
            pattern
            for pattern in REFERENCE_MODIFICATION_PATTERNS
            if length * LIGHTEST - MASS_TOL <= batch.target_mass - pattern.offset <= length * HEAVIEST + MASS_TOL
        ]
        if not feasible:
            continue
        ends = batch.starts + batch.direction * length
        pending = ~matched & (ends >= batch.protein_starts) & (ends <= batch.protein_ends)
        if not pending.any():
            continue
        clipped_ends = np.clip(ends, 0, limit)
        delta = np.abs(cummass[clipped_ends] - cummass[batch.starts]) - batch.target_mass
        for pattern in feasible:
            possible = np.flatnonzero(pending & (np.abs(delta + pattern.offset) <= MASS_TOL))
            if possible.size == 0:
                continue
            supported = _batch_window_supports_pattern(
                batch.proteome,
                batch.starts[possible],
                ends[possible],
                pattern,
            )
            matched[possible[supported]] = True
    return matched


def _batch_bag_matches(
    proteome: MassProteome,
    starts: np.ndarray,
    protein_indices: np.ndarray,
    target_mass: float,
    direction: int,
) -> np.ndarray:
    """Reject candidate boundaries whose adjacent bag cannot match."""
    protein_starts = proteome.protein_starts[protein_indices]
    protein_ends = proteome.protein_ends[protein_indices]
    largest_offset = max(pattern.offset for pattern in REFERENCE_MODIFICATION_PATTERNS)
    minimum_canonical_mass = max(LIGHTEST, target_mass - largest_offset)
    minimum_length = max(1, math.ceil((minimum_canonical_mass - MASS_TOL) / HEAVIEST))
    maximum_length = math.floor((target_mass + MASS_TOL) / LIGHTEST)
    if maximum_length < minimum_length:
        return np.zeros(starts.size, dtype=bool)

    batch = BagCandidateBatch(
        proteome,
        starts,
        protein_starts,
        protein_ends,
        target_mass,
        direction,
    )
    length_count = maximum_length - minimum_length + 1
    if length_count <= len(REFERENCE_MODIFICATION_PATTERNS):
        return _batch_bag_matches_by_length(batch, minimum_length, maximum_length)

    matched = np.zeros(starts.size, dtype=bool)
    for pattern in REFERENCE_MODIFICATION_PATTERNS:
        pending = np.flatnonzero(~matched)
        if pending.size == 0:
            break
        canonical_target = target_mass - pattern.offset
        if canonical_target < LIGHTEST - MASS_TOL:
            continue

        ends, valid = _bounded_mass_endpoints(
            proteome,
            starts[pending],
            canonical_target,
            direction,
        )
        valid &= ends >= protein_starts[pending]
        valid &= ends <= protein_ends[pending]
        possible = np.flatnonzero(valid)
        if possible.size == 0:
            continue

        pending_possible = pending[possible]
        supported = _batch_window_supports_pattern(
            proteome,
            starts[pending_possible],
            ends[possible],
            pattern,
        )
        matched[pending_possible[supported]] = True
    return matched


@dataclass(frozen=True, slots=True)
class LocatedSeedBatch:
    """Aligned arrays describing located seed occurrences."""

    positions: np.ndarray
    lengths: np.ndarray
    protein_indices: np.ndarray


def _filter_seed_batch(
    indexed: IndexedMassQuery,
    proteome: MassProteome,
    batch: LocatedSeedBatch,
) -> LocatedSeedBatch:
    """Apply vectorized boundary and adjacent-bag checks to one chunk."""
    protein_ends = proteome.protein_ends[batch.protein_indices]
    keep = batch.positions + batch.lengths <= protein_ends

    if indexed.reversed_prefix and isinstance(indexed.reversed_prefix[0], BagMass):
        keep &= _batch_bag_matches(
            proteome,
            batch.positions,
            batch.protein_indices,
            indexed.reversed_prefix[0].mass,
            -1,
        )
    if indexed.suffix and isinstance(indexed.suffix[0], BagMass):
        keep &= _batch_bag_matches(
            proteome,
            batch.positions + batch.lengths,
            batch.protein_indices,
            indexed.suffix[0].mass,
            1,
        )
    return LocatedSeedBatch(
        batch.positions[keep],
        batch.lengths[keep],
        batch.protein_indices[keep],
    )


def _verify_seed_batch(
    indexed: IndexedMassQuery,
    proteome: MassProteome,
    batch: LocatedSeedBatch,
    *,
    find_any: bool,
) -> set[str]:
    """Run semantic verification on candidates surviving vectorized filtering."""
    matched: set[str] = set()
    current_protein_index = -1
    cursor: ReferenceCursor | None = None
    for global_position_value, seed_length_value, protein_index_value in zip(
        batch.positions,
        batch.lengths,
        batch.protein_indices,
        strict=True,
    ):
        global_position = int(global_position_value)
        seed_length = int(seed_length_value)
        protein_index = int(protein_index_value)
        protein = proteome.protein_ids[protein_index]
        if protein in matched:
            continue
        if protein_index != current_protein_index:
            cursor = ReferenceCursor(
                proteome,
                int(proteome.protein_starts[protein_index]),
                int(proteome.protein_ends[protein_index]),
                1,
            )
            current_protein_index = protein_index
        if not _indexed_seed_matches(indexed, seed_length, cursor, global_position):
            continue
        matched.add(protein)
        if find_any:
            break
    return matched


def _matching_proteins(
    indexed: IndexedMassQuery,
    positions: dict[str, np.ndarray],
    proteome: MassProteome,
    *,
    find_any: bool,
) -> set[str]:
    """Verify candidates in order, stopping after the first matching chunk."""
    global_positions, seed_lengths = _seed_candidates(indexed, positions)
    protein_indices = np.searchsorted(proteome.protein_starts, global_positions, side="right") - 1
    chunk_size = (1 << 14) if find_any else max(1, global_positions.size)
    matched: set[str] = set()
    for chunk_start in range(0, global_positions.size, chunk_size):
        chunk_end = chunk_start + chunk_size
        batch = LocatedSeedBatch(
            global_positions[chunk_start:chunk_end],
            seed_lengths[chunk_start:chunk_end],
            protein_indices[chunk_start:chunk_end],
        )
        batch_matches = _verify_seed_batch(
            indexed,
            proteome,
            _filter_seed_batch(indexed, proteome, batch),
            find_any=find_any,
        )
        matched.update(batch_matches)
        if find_any and matched:
            break
    return matched


def mass_bag_search(
    queries: Iterable[MassBagQuery],
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_il,
    *,
    find_any: bool = False,
) -> tuple[
    set[MassBagQuery],
    dict[MassBagQuery, set[str]],
    dict[str, set[MassBagQuery]],
]:
    """Search fixed prediction masses with mass-generated resolved seed variants.

    Complete resolved blocks are eligible seeds when the existing anchor
    searchability rule is met. Keeping block boundaries intact prevents a seed from
    splitting a valid two-token/one-residue mass equivalence. Every canonical
    reference string satisfying each eligible block is located in one flat-proteome
    trie traversal, and the block with the fewest actual occurrences is selected.
    Vectorized mass filtering rejects candidates at adjacent bags before the
    semantic DP verifies both sides and combines their bag-modification counts.

    Parameters
    ----------
    queries : Iterable[MassBagQuery]
        Visible patterns paired with their original prediction-token masses.
    fasta : dict[str, str]
        Protein identifiers mapped to canonical reference sequences.
    normalizer : Callable[[str], str]
        Normalizer applied to reference sequences.
    find_any : bool
        Keep only the first matching protein in FASTA order for each query.

    Returns
    -------
    tuple[set[MassBagQuery], dict[MassBagQuery, set[str]], dict[str, set[MassBagQuery]]]
        Unmatched queries, query-to-protein matches, and protein-to-query matches.
        Queries outside the existing anchor searchability rule are unmatched.
    """
    query_list = list(dict.fromkeys(queries))
    if not query_list:
        return set(), {}, {}

    elements = {query: prepare_mass_query(query, normalizer) for query in query_list}
    indexed = {query: _prepare_indexed_queries(prepared) for query, prepared in elements.items()}
    searchable = {query: candidates for query, candidates in indexed.items() if candidates}
    if not searchable:
        return set(query_list), {}, {}

    variants = sorted(
        {variant for candidates in searchable.values() for prepared in candidates for variant in prepared.variants}
    )
    longest_variant = max(map(len, variants))
    proteome = build_mass_proteome(fasta, normalizer, pad=longest_variant)
    flat = FlatProteome(
        proteome.buffer,
        proteome.protein_ids,
        proteome.protein_starts,
        np.bincount(proteome.buffer, minlength=256),
    )
    positions = find_anchor_positions(variants, flat)
    selected = {query: _select_indexed_query(candidates, positions) for query, candidates in searchable.items()}

    query_to_proteins: dict[MassBagQuery, set[str]] = {}
    protein_to_queries: dict[str, set[MassBagQuery]] = {}
    for query, prepared in selected.items():
        matched_proteins = _matching_proteins(
            prepared,
            positions,
            proteome,
            find_any=find_any,
        )
        if matched_proteins:
            query_to_proteins[query] = matched_proteins
        for protein in matched_proteins:
            protein_to_queries.setdefault(protein, set()).add(query)

    return set(query_list) - set(query_to_proteins), query_to_proteins, protein_to_queries
