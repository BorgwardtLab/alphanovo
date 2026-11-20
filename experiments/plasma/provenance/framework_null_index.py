"""Seed both boundaries before enumerating ordered evidence alternatives."""

from array import array
from collections import defaultdict
from dataclasses import dataclass
from itertools import product

from experiments.plasma.provenance.framework_matching import OrderedBoundaryIndex


@dataclass(frozen=True)
class PairedSeedIndex:
    """Necessary bridge and extension seeds, retaining every coherent variant ID."""

    strong: int
    side: int
    total: int
    bridge_left: dict[str, array]
    bridge_right: dict[str, array]
    extension_left: dict[str, array]
    extension_right: dict[str, array]


def build_seed_index(ordered: OrderedBoundaryIndex, total: int, side: int) -> PairedSeedIndex:
    """Index necessary boundary seeds without selecting evidence winners.

    Parameters
    ----------
    ordered : OrderedBoundaryIndex
        Prepared production variants with distinct coherent support masks.
    total, side : int
        Lowest total support threshold and minimum supported residues per bridge side.

    Returns
    -------
    PairedSeedIndex
        Compact variant IDs keyed by paired bridge seeds or single extension seeds.
    """
    if len(ordered.variants) >= 2**32:
        raise ValueError("Variant IDs exceed the seed index's unsigned integer capacity")
    strong = ordered.seed_length
    mappings = [defaultdict(list) for _ in range(4)]
    for index, variant in enumerate(ordered.variants):
        left, right = variant.sequence, variant.reversed_sequence
        keys = (left[:strong] + right[:side], left[:side] + right[:strong], left[:total], right[:total])
        for mapping, key in zip(mappings, keys, strict=True):
            mapping[key].append(index)
    return PairedSeedIndex(
        strong, side, total, *({key: array("I", ids) for key, ids in mapping.items()} for mapping in mappings)
    )


def _seeds(fragment: str, length: int) -> set[str]:
    return {fragment[start : start + length] for start in range(len(fragment) - length + 1)}


def seeded_candidates(left: str, right_reversed: str, index: PairedSeedIndex) -> set[int]:
    """Collect candidates that could reach the lowest threshold on either route.

    Parameters
    ----------
    left, right_reversed : str
        Production boundary signatures, both oriented toward a suffix boundary.
    index : PairedSeedIndex
        Fixed evidence seeds prepared at the lowest requested threshold.

    Returns
    -------
    set of int
        Candidate variant IDs. Complete positional matches, coherent masks and
        nonempty unmatched sequence still require production boundary checks.
    """
    candidates = set()
    for left_length, right_length, mapping in (
        (index.strong, index.side, index.bridge_left),
        (index.side, index.strong, index.bridge_right),
    ):
        for a, b in product(_seeds(left, left_length), _seeds(right_reversed, right_length)):
            candidates.update(mapping.get(a + b, ()))
    for fragment, mapping in ((left, index.extension_left), (right_reversed, index.extension_right)):
        for seed in _seeds(fragment, index.total):
            candidates.update(mapping.get(seed, ()))
    return candidates
