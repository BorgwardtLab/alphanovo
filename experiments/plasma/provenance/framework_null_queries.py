"""Shuffle query residue order while retaining symbolic bags and coherent masks."""

from collections import Counter
from dataclasses import replace

import numpy as np

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance.framework_matching import (
    BagBoundaryIndex,
    OrderedBoundaryIndex,
    _bag_index_associations,
    _build_bag_index,
    _build_ordered_index,
    _element_length,
    _render_bag,
    _reverse_elements,
)


def shuffle_query_indexes(
    indexes: tuple[OrderedBoundaryIndex, BagBoundaryIndex], seed: int, replicate: int
) -> tuple[OrderedBoundaryIndex, BagBoundaryIndex]:
    """Randomize query residues and rebuild their production matching indexes.

    Parameters
    ----------
    indexes : tuple of OrderedBoundaryIndex and BagBoundaryIndex
        Observed query variants with separate coherent support masks.
    seed, replicate : int
        Nonnegative seed and replicate ID.

    Returns
    -------
    tuple of OrderedBoundaryIndex and BagBoundaryIndex
        Randomized variants retaining original peptide identities, composition,
        lengths, bag positions and support masks. A position permutation is shared
        by all variants of the same normalized peptide and evidence length.
        Draws are independent of traversal order and retain identity permutations.
    """
    ordered, bags = indexes
    permutations = {}

    def shuffle(peptide: str, sequence: str) -> str:
        key = normalize_peptide_sequence(peptide), len(sequence)
        if key not in permutations:
            entropy = [seed, replicate, key[1], *map(ord, key[0])]
            permutations[key] = np.random.default_rng(np.random.SeedSequence(entropy)).permutation(key[1])
        return "".join(sequence[position] for position in permutations[key])

    randomized_ordered = _build_ordered_index(
        (replace(variant, sequence=shuffle(variant.peptide, variant.sequence)) for variant in ordered.variants),
        ordered.seed_length,
    )
    randomized_bags = []
    for variant in bags.variants:
        sequence = "".join(
            element if isinstance(element, str) else "".join(sorted(element.elements())) for element in variant.elements
        )
        sequence = shuffle(variant.peptide, sequence)
        elements, offset = [], 0
        for element in variant.elements:
            length = _element_length(element)
            segment = sequence[offset : offset + length]
            elements.append(segment if isinstance(element, str) else Counter(segment))
            offset += length
        elements = tuple(elements)
        expansion = _render_bag(elements, 0, variant.length)
        randomized_bags.append(
            replace(
                variant,
                pattern=expansion,
                elements=elements,
                reversed_elements=_reverse_elements(elements),
                expansion=expansion,
            )
        )
    variants = tuple(randomized_bags)
    randomized_bag_index = _build_bag_index(
        variants, bags.seed_length, _bag_index_associations(variants, bags.seed_length)
    )
    return randomized_ordered, randomized_bag_index
