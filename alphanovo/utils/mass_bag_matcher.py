"""Match anchor-bag patterns where each bag consumes a MASS, not a residue count.

NOT WIRED IN. ``extend_fasta`` still calls ``anchor_bag_matcher.anchor_bag_search``,
so importing this module changes no results. It is a candidate replacement pending
entrapment validation: the rule can only shrink the novel-peptide set, so the
number of peptides it removes cannot by itself show that removing them is right.

A bag is a region whose total mass the model knows but whose sequence it does not.
Matching it by composition asserts more than the spectrum supports: it rejects
permutations of the bag, mass-equal decompositions such as GG for N, and bags with
a mass-equivalent pair inside them such as ``[KGG]`` for KN. Requiring only equal
mass accepts exactly what the evidence supports, and subsumes all of those as one
rule rather than a set of special cases.

Invariants the implementation depends on, each covered by a test:

* Every residue mass is positive, so ``cummass`` is strictly increasing and the
  window matching a given mass from a given start is unique. No enumeration.
* The smallest residue mass (57.02) exceeds twice the tolerance (0.02), so at most
  one window length per start can be in tolerance, and the bounded search below
  cannot skip a valid one.
* Separators and non-standard residues carry SENTINEL_MASS, so no bag can span a
  protein boundary or an unknown residue. ``LIGHTEST`` is only a valid bound while
  that holds.
* Matches are reported in ascending proteome order, so ``find_any`` is
  deterministic and returns what a full scan would have reported first.

Measured against composition matching on 36 prediction files (7.8M rows) and a
42M-residue proteome, at MASS_TOL 0.02:

* bag search 45.3s -> 120.4s; whole extend_fasta pipeline 114.6s -> 151s
* every composition match is also a mass match (containment), none are lost
* appended peptides 117,006 -> 100,068; nothing newly appended
* 84% of the additional matches survive a tolerance of 0.0001, i.e. they are
  exact-mass equivalences rather than near-degeneracies

Verification anchors at the seed occurrence and walks outward, since a bag before
the seed makes the pattern-start offset candidate-dependent.
"""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from alphanovo.utils.anchor_bag_matcher import (
    SEPARATOR,
    _select_seed_anchor,
    _select_seed_anchors_spaced,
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

FIND_ANY_CHUNK = 4096
"""Candidates per chunk when only the first match is needed."""


def residue_mass_table() -> np.ndarray:
    """Byte value -> residue mass, sentinel for anything not a standard residue."""
    table = np.full(256, SENTINEL_MASS, dtype=np.float64)
    for residue, mass in AA_MASS.items():
        table[ord(normalize_il(residue))] = mass
    return table


@dataclass(slots=True)
class MassProteome:
    """Flat proteome plus a strictly increasing cumulative mass array."""

    buffer: np.ndarray
    protein_ids: list[str]
    protein_starts: np.ndarray
    cummass: np.ndarray


def build_mass_proteome(
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_il,
    pad: int = 64,
) -> MassProteome:
    sequences = [normalizer(seq) for seq in fasta.values()]
    spans = np.fromiter((len(seq) + 1 for seq in sequences), dtype=np.int64, count=len(sequences))
    starts = np.concatenate(([0], np.cumsum(spans)[:-1]))
    text = SEPARATOR.join(sequences) + SEPARATOR * (pad + 1)
    buffer = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    cummass = np.zeros(buffer.size + 1, dtype=np.float64)
    np.cumsum(residue_mass_table()[buffer], out=cummass[1:])
    return MassProteome(buffer, list(fasta), starts, cummass)


@dataclass(slots=True)
class MassPattern:
    """Seed anchor plus one interleaved schedule of outward steps.

    Each entry is ``(side, kind, payload)``: side ``"L"``/``"R"``, kind
    ``"anchor"`` (payload bytes) or ``"bag"`` (payload mass). Order within a side
    is forced, since each step starts where the previous ended, but the two sides
    are independent, so the schedule takes the more selective head first:
    anchors before bags, longer anchors before shorter.
    """

    seed_anchor: str
    schedule: list[tuple[str, str, object]]


def prepare_mass_pattern(elements: list) -> MassPattern | None:
    seed = _select_seed_anchor(elements)
    if seed is not None:
        seed_index = seed[0]
    else:
        lengths = [len(e) if isinstance(e, str) else sum(e.values()) for e in elements]
        spaced = _select_seed_anchors_spaced(elements, lengths)
        if spaced is None:
            return None
        seed_index = spaced[0][0]

    def step(element) -> tuple[str, object] | None:  # noqa: ANN001
        if isinstance(element, str):
            return "anchor", np.frombuffer(element.encode("ascii"), dtype=np.uint8)
        residues = list(element.elements())
        if any(residue not in AA_MASS for residue in residues):
            # e.g. special tokens leaking into a bag as "[<>akms]": the mass is
            # undefined, so the pattern is unmatchable rather than approximable.
            return None
        return "bag", float(sum(AA_MASS[residue] for residue in residues))

    right = [step(e) for e in elements[seed_index + 1 :]]
    left = [step(e) for e in reversed(elements[:seed_index])]
    if any(item is None for item in right) or any(item is None for item in left):
        return None

    return MassPattern(elements[seed_index], _schedule(left, right))


def _rank(step: tuple[str, object]) -> tuple[int, int]:
    """Cheaper, more selective steps sort first."""
    kind, payload = step
    return (0, -payload.size) if kind == "anchor" else (1, 0)


def _schedule(left: list, right: list) -> list[tuple[str, str, object]]:
    """Merge the two outward walks, always taking the more selective head."""
    out: list[tuple[str, str, object]] = []
    i = j = 0
    while i < len(left) or j < len(right):
        if j >= len(right) or (i < len(left) and _rank(left[i]) <= _rank(right[j])):
            out.append(("L", *left[i]))
            i += 1
        else:
            out.append(("R", *right[j]))
            j += 1
    return out


def _advance_bag(pos: np.ndarray, mass: float, cummass: np.ndarray, *, forward: bool) -> tuple[np.ndarray, np.ndarray]:
    """Move ``pos`` across a window of the given mass. Returns (new_pos, keep)."""
    target = cummass[pos] + mass if forward else cummass[pos] - mass

    # The window length is bounded by the lightest and heaviest residue, so the
    # endpoint lies in a short interval next to the cursor. Bisecting inside that
    # interval touches a couple of cache lines beside cummass[pos], instead of the
    # ~26 dependent random probes a global searchsorted needs over 336 MB.
    low = max(1, math.ceil((mass - MASS_TOL) / HEAVIEST))
    high = math.floor((mass + MASS_TOL) / LIGHTEST)
    if high < low:
        return pos, np.zeros(pos.size, dtype=bool)

    limit = cummass.size - 1
    lengths = np.full(pos.size, low, dtype=np.int64)
    upper = np.full(pos.size, high, dtype=np.int64)
    while True:
        active = lengths < upper
        if not active.any():
            break
        mid = (lengths + upper) // 2
        probe = np.clip(pos + mid if forward else pos - mid, 0, limit)
        ahead = cummass[probe] < target if forward else cummass[probe] > target
        advance = active & ahead
        lengths = np.where(advance, mid + 1, lengths)
        upper = np.where(active & ~ahead, mid, upper)

    end = np.clip(pos + lengths if forward else pos - lengths, 0, limit)
    keep = np.abs(cummass[end] - target) <= MASS_TOL
    # Bisection lands on the first length at or past the target; the exact
    # boundary may be one shorter. Gaps are >= 57 Da against a 0.02 tolerance, so
    # only one side can qualify -- check the neighbour only where the first missed.
    missed = np.flatnonzero(~keep)
    if missed.size:
        shorter = np.maximum(lengths[missed] - 1, 0)
        neighbour = np.clip(pos[missed] + shorter if forward else pos[missed] - shorter, 0, limit)
        near = np.abs(cummass[neighbour] - target[missed]) <= MASS_TOL
        rescued = missed[near]
        end[rescued] = neighbour[near]
        keep[rescued] = True
    return end, keep


def _step(
    left: np.ndarray,
    right: np.ndarray,
    step: tuple[str, str, object],
    mp: MassProteome,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one scheduled step, keeping both cursors aligned."""
    side, kind, payload = step
    if kind == "anchor":
        anchor = payload
        if side == "L":
            left = left - anchor.size
            keep = left >= 0
            left, right = left[keep], right[keep]
            base = left
        else:
            base = right
        for offset in range(anchor.size):
            if base.size == 0:
                return left[:0], right[:0]
            keep = mp.buffer[base + offset] == anchor[offset]
            left, right, base = left[keep], right[keep], base[keep]
        return (left, base + anchor.size) if side == "R" else (left, right)

    cursor = left if side == "L" else right
    moved, keep = _advance_bag(cursor, payload, mp.cummass, forward=side == "R")
    left, right, moved = left[keep], right[keep], moved[keep]
    return (moved, right) if side == "L" else (left, moved)


def _walk(
    left: np.ndarray,
    right: np.ndarray,
    schedule: list[tuple[str, str, object]],
    mp: MassProteome,
) -> tuple[np.ndarray, np.ndarray]:
    """Run every scheduled step, pruning both cursors together."""
    for step in schedule:
        if left.size == 0:
            return left, right
        left, right = _step(left, right, step, mp)
    return left, right


def match_mass_pattern(
    prepared: MassPattern,
    positions: dict[str, np.ndarray],
    mp: MassProteome,
    *,
    find_any: bool = False,
) -> list[tuple[str, int, int]]:
    seed_positions = positions.get(prepared.seed_anchor)
    if seed_positions is None:
        return []

    seed_length = len(prepared.seed_anchor)

    def within_one_protein(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Drop spans that cross a protein boundary.

        The flat buffer makes such spans representable, so they are excluded here
        rather than by relying on the separator's mass. Applied before find_any
        truncates, so a rejected span cannot hide a later valid one.
        """
        first = np.searchsorted(mp.protein_starts, starts, side="right")
        last = np.searchsorted(mp.protein_starts, ends - 1, side="right")
        keep = first == last
        return starts[keep], ends[keep]

    if find_any:
        # Chunks are consumed in ascending order, so the match returned is the
        # same one a full scan would have reported first.
        left = right = None
        for start in range(0, seed_positions.size, FIND_ANY_CHUNK):
            chunk = seed_positions[start : start + FIND_ANY_CHUNK].astype(np.int64)
            walked = _walk(chunk, chunk + seed_length, prepared.schedule, mp)
            contained = within_one_protein(*walked)
            if contained[0].size:
                left, right = contained[0][:1], contained[1][:1]
                break
        if left is None:
            return []
    else:
        left, right = _walk(
            seed_positions.astype(np.int64),
            seed_positions.astype(np.int64) + seed_length,
            prepared.schedule,
            mp,
        )
        left, right = within_one_protein(left, right)
        if left.size == 0:
            return []

    protein_index = np.searchsorted(mp.protein_starts, left, side="right") - 1
    base = mp.protein_starts[protein_index]
    return [
        (mp.protein_ids[int(i)], int(s - b), int(e - b))
        for i, s, e, b in zip(protein_index.tolist(), left.tolist(), right.tolist(), base.tolist(), strict=True)
    ]


def mass_bag_search(
    patterns: Iterable[str],
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_il,
    *,
    find_any: bool = False,
    mp: MassProteome | None = None,
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    """Same contract as anchor_bag_search, with mass-based bag matching."""
    patterns_list = list(patterns)
    if not patterns_list:
        return set(), {}, {}

    parsed = {p: parse_pattern(p, normalizer) for p in patterns_list}
    if mp is None:
        mp = build_mass_proteome(fasta, normalizer)

    prepared = {p: prepare_mass_pattern(e) for p, e in parsed.items()}
    seeds = sorted({m.seed_anchor for m in prepared.values() if m is not None})
    positions = find_anchor_positions(seeds, mp)

    pattern_to_proteins: dict[str, set[str]] = {}
    protein_to_patterns: dict[str, set[str]] = {}
    for pattern, prep in prepared.items():
        if prep is None:
            continue
        matches = match_mass_pattern(prep, positions, mp, find_any=find_any)
        if matches:
            proteins = {m[0] for m in matches}
            pattern_to_proteins.setdefault(pattern, set()).update(proteins)
            for prot_id in proteins:
                protein_to_patterns.setdefault(prot_id, set()).add(pattern)

    return set(patterns_list) - set(pattern_to_proteins), pattern_to_proteins, protein_to_patterns
