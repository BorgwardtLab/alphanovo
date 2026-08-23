"""Mass-equivalent query expansion in the shared BCR matching core (:mod:`pipeline_core`)."""

import pipeline_core as pc


def test_exact_matching_needs_the_literal_spelling() -> None:
    """Regression: the default (``mass_equiv=False``) path is unchanged exact substring matching."""
    automaton, variant_index = pc.build_search_index(["PEPTN"])
    hits = pc.membership(automaton, ["XXPEPTGGXX"], variant_index=variant_index)

    assert hits == {}


def test_exact_matching_still_finds_the_literal_spelling() -> None:
    automaton, variant_index = pc.build_search_index(["PEPTN"], mass_equiv=False)
    hits = pc.membership(automaton, ["XXPEPTNXX"], variant_index=variant_index)

    assert hits == {"PEPTN": {1}}


def test_build_automaton_and_membership_are_unaffected_by_mass_equiv_support() -> None:
    """The pre-existing two-call pattern (no ``build_search_index``, no ``variant_index``) is untouched."""
    automaton = pc.build_automaton(["PEPTN"])
    hits = pc.membership(automaton, ["XXPEPTNXX", "XXPEPTGGXX"])

    assert hits == {"PEPTN": {1}}


def test_mass_equiv_matches_a_same_mass_substitution_the_exact_relation_misses() -> None:
    """``N`` and ``GG`` are mass-equivalent (see :func:`alphanovo.utils.mass_equivalent.build_swap_table`)."""
    automaton, variant_index = pc.build_search_index(["PEPTN"], mass_equiv=True)
    hits = pc.membership(automaton, ["XXPEPTGGXX"], variant_index=variant_index)

    assert hits == {"PEPTN": {1}}


def test_mass_equiv_still_matches_the_literal_spelling_too() -> None:
    """Mass-equivalent expansion is additive: the exact spelling remains one of the search strings."""
    automaton, variant_index = pc.build_search_index(["PEPTN"], mass_equiv=True)
    hits = pc.membership(automaton, ["XXPEPTNXX"], variant_index=variant_index)

    assert hits == {"PEPTN": {1}}


def test_mass_equiv_hits_from_different_variants_are_unioned_per_original_peptide() -> None:
    """Individual 1's pool has the exact spelling, individual 2's only the mass-equivalent variant."""
    automaton, variant_index = pc.build_search_index(["PEPTN"], mass_equiv=True)
    hits = pc.membership(automaton, ["XXPEPTNXX", "XXPEPTGGXX"], variant_index=variant_index)

    assert hits == {"PEPTN": {1, 2}}


def test_specific_total_composes_with_mass_equiv_membership() -> None:
    """A peptide owned by individual 1 and only mass-equivalently present in individual 1's pool is specific."""
    owners = {"PEPTN": {1}}
    automaton, variant_index = pc.build_search_index(owners.keys(), mass_equiv=True)
    hits = pc.membership(automaton, ["XXPEPTGGXX", "UNRELATED"], variant_index=variant_index)

    assert pc.specific_total(owners, hits) == 1
