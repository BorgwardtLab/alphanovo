from collections import Counter

import pytest

from alphanovo.cli.extend_fasta import distinct_realizations, expand_bag_pattern


def test_a_bag_of_distinct_residues_has_factorial_orderings() -> None:
    assert distinct_realizations(Counter("QV")) == 2
    assert distinct_realizations(Counter("QVS")) == 6


def test_repeated_residues_collapse_orderings() -> None:
    """A bag is a multiset, so `AAG` has three orderings and not six."""
    assert distinct_realizations(Counter("AAG")) == 3
    assert distinct_realizations(Counter("AADDEEGHS")) == 45_360


def test_expansion_returns_every_ordering_of_one_bag() -> None:
    assert expand_bag_pattern("KVP[QV]ST", 24) == ["KVPQVST", "KVPVQST"]


def test_expansion_takes_the_product_across_bags() -> None:
    assert expand_bag_pattern("[QV]P[ST]K", 24) == ["QVPSTK", "QVPTSK", "VQPSTK", "VQPTSK"]


def test_expansion_deduplicates_repeated_residues() -> None:
    assert expand_bag_pattern("A[AAG]K", 24) == ["AAAGK", "AAGAK", "AGAAK"]


def test_expansion_visits_one_ordering_for_a_large_single_residue_bag() -> None:
    repeated = "A" * 128

    assert expand_bag_pattern(f"[{repeated}]", 1) == [repeated]


def test_a_pattern_over_the_cap_yields_nothing_rather_than_a_subset() -> None:
    """A truncated expansion would assert a resolution the spectrum does not support."""
    assert expand_bag_pattern("KVP[QV]ST", 1) == []
    assert expand_bag_pattern("X[AADDEEGHS]K", 24) == []


def test_an_unbagged_pattern_expands_to_itself() -> None:
    assert expand_bag_pattern("PEPTIDE", 24) == ["PEPTIDE"]


def test_expansion_is_bounded_before_it_generates() -> None:
    """A nine-residue bag must cost arithmetic, not memory."""
    assert expand_bag_pattern("[ACDEFGHIK]", 24) == []


def test_an_unparseable_pattern_is_skipped_not_raised() -> None:
    assert expand_bag_pattern("KVP[QV", 24) == []


@pytest.mark.parametrize("cap", [0, 1, 2, 6, 24])
def test_expansion_never_exceeds_its_cap(cap: int) -> None:
    for pattern in ("KVP[QV]ST", "[QV]P[ST]K", "A[AAG]K", "PEPTIDE"):
        assert len(expand_bag_pattern(pattern, cap)) <= max(cap, 1)
