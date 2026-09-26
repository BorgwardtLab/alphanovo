"""Bounded composition rewrites within original short bags, without moving anchors."""

from collections import Counter
from collections.abc import Iterator
from functools import cache

from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern, parse_pattern
from alphanovo.utils.mass_equivalent import build_swap_table
from experiments.metaproteomics_explorations.package_mapping_expanded_rules import canonical_pattern
from experiments.metaproteomics_explorations.package_mapping_queries import POLICY as BASE_POLICY

MODEL = "bounded_short_bag_precursor_mapping/v1"
POLICY = {
    **BASE_POLICY,
    "unmodified_swap_depth": 2,
    "bag_rewrite_depth": 2,
    "bag_eligible_original_lengths": [2, 3],
    "bag_max_result_length": None,
    "bag_rewrite_budget": "total across the original pattern, not per bag",
    "bag_rewrites": "directed package substitutions on submultisets within eligible original bags",
    "bag_boundaries": "preserved, including singleton bags; anchors and larger original bags unchanged",
    "precursor_filter": True,
    "protein_hit_cap": None,
}


@cache
def _composition_rules() -> tuple[tuple[Counter, Counter], ...]:
    pairs = {
        ("".join(sorted(source)), "".join(sorted(target)))
        for source, targets in build_swap_table().items()
        for target in targets
        if sorted(source) != sorted(target)
    }
    return tuple((Counter(source), Counter(target)) for source, target in sorted(pairs))


@cache
def _neighbors(bag: str) -> tuple[str, ...]:
    counts = Counter(bag)
    return tuple(
        sorted(
            {
                "".join(sorted((counts - source + target).elements()))
                for source, target in _composition_rules()
                if source <= counts
            }
        )
    )


@cache
def _local_variants(bag: str) -> tuple[tuple[int, str], ...]:
    seen = {bag}
    frontier = {bag}
    result = [(0, bag)]
    for depth in (1, 2):
        following = {variant for current in frontier for variant in _neighbors(current)} - seen
        result.extend((depth, variant) for variant in sorted(following))
        seen.update(following)
        frontier = following
    return tuple(result)


def bag_variants(pattern: str) -> Iterator[tuple[int, str, bool]]:
    """Yield complete short-bag expansions under a total two-rewrite budget.

    Parameters
    ----------
    pattern : str
        Original normalized anchor-bag pattern. Only bags initially containing
        two or three residues may change. Their descendants may grow.

    Yields
    ------
    tuple[int, str, bool]
        Minimum total rewrite depth, canonical pattern and native searchability.
        The original is excluded; inverse cycles and alternative paths do not
        duplicate a configuration. Resolved anchors and bag boundaries remain
        unchanged, so searchability is inherited from the original pattern.
    """
    elements = parse_pattern(pattern)
    original = canonical_pattern(elements)
    parts = [
        element if isinstance(element, str) else "[" + "".join(sorted(element.elements())) + "]" for element in elements
    ]
    eligible = [
        (index, _local_variants("".join(sorted(element.elements()))))
        for index, element in enumerate(elements)
        if isinstance(element, Counter) and sum(element.values()) in (2, 3)
    ]
    searchable = is_searchable_pattern(original)

    def compose(position: int, used: int) -> Iterator[tuple[int, str]]:
        if position == len(eligible):
            if used:
                yield used, "".join(parts)
            return
        index, options = eligible[position]
        initial = parts[index]
        for depth, variant in options:
            if used + depth <= 2:
                parts[index] = "[" + variant + "]"
                yield from compose(position + 1, used + depth)
        parts[index] = initial

    for depth, variant in sorted(compose(0, 0)):
        yield depth, variant, searchable
