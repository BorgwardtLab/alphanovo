"""Scientific boundaries of the original-short-bag bounded search."""

from itertools import permutations

import pytest

from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from experiments.metaproteomics_explorations.package_mapping_bounded_rules import bag_variants


@pytest.fixture(scope="module")
def package_swaps() -> dict[str, tuple[str, ...]]:
    return build_swap_table()


@pytest.mark.parametrize("bag", ["AG", "GG", "NN", "NQ", "AGG", "DD", "DE", "AA", "MQQ"])
def test_first_rewrite_equals_package_rules_on_every_bag_order(bag, package_swaps):
    expected = {
        "PEPT[" + "".join(sorted(variant)) + "]K"
        for ordering in set(permutations(bag))
        for variant in generate_variants("".join(ordering), package_swaps, max_substitutions=1)
        if sorted(variant) != sorted(bag)
    }
    observed = {value for depth, value, _ in bag_variants(f"PEPT[{bag}]K") if depth == 1}
    assert observed == expected


def test_two_rewrites_can_grow_an_original_short_bag_past_three_residues():
    rows = list(bag_variants("PEPT[NN]K"))
    variants = {value: depth for depth, value, _ in rows}
    assert variants["PEPT[GGN]K"] == 1
    assert variants["PEPT[GGGG]K"] == 2
    assert "PEPT[NN]K" not in variants
    assert len(variants) == len(rows)


def test_budget_is_shared_across_bags_without_merging_or_resolving_them():
    variants = {value: depth for depth, value, _ in bag_variants("PEPT[GG][GG][GG]K")}
    assert variants["PEPT[N][N][GG]K"] == 2
    assert "PEPT[N][N][N]K" not in variants
    assert "PEPT[NN][GG]K" not in variants
    assert "PEPTNN[GG]K" not in variants


def test_original_singletons_large_bags_and_resolved_anchors_are_fixed():
    variants = {value: depth for depth, value, _ in bag_variants("PEPTNQ[N][GGGG][NN]K")}
    assert variants["PEPTNQ[N][GGGG][GGGG]K"] == 2
    assert all(value.startswith("PEPTNQ[N][GGGG][") and value.endswith("]K") for value in variants)


def test_unsearchable_original_remains_unsearchable_after_singleton_replacement():
    variants = {value: (depth, searchable) for depth, value, searchable in bag_variants("A[GG]K")}
    assert variants["A[N]K"] == (1, False)


def test_deamidation_reversion_keeps_its_direction():
    forward = {value: depth for depth, value, _ in bag_variants("PEPT[DD]K")}
    reverse = {value for _, value, _ in bag_variants("PEPT[NN]K")}
    assert forward["PEPT[NN]K"] == 2
    assert "PEPT[DD]K" not in reverse
