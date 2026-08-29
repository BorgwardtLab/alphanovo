"""Tests for the seeded near-match search."""

import pytest

from experiments.plasma.near_match import (
    SEED_LENGTH,
    NearMatchIndeterminate,
    ProteinText,
    anchor_coverage,
    build_protein_text,
    encode,
    longest_run,
    nearest,
)

ALBUMIN = "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVK"
IGKC = "RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSK"


@pytest.fixture
def text() -> ProteinText:
    """Two plasma proteins plus a homopolymer, indexed for near-match search."""
    return build_protein_text({"albumin": ALBUMIN, "igkc": IGKC, "poly": "PPPPPPPPPPPPPPPPPPPP"})


def test_isoleucine_and_leucine_are_indistinguishable() -> None:
    """Every comparison must be blind to I/L, which no mass spectrum can separate."""
    assert encode("AIL").tolist() == encode("ALI").tolist()


def test_a_reference_peptide_is_found_at_distance_zero(text: ProteinText) -> None:
    hit = nearest(text, "SGTASVVCLLNNFYPR", max_mismatch=0)

    assert hit is not None
    assert (hit.mismatches, hit.entry, hit.sites) == (0, "igkc", ())


def test_a_substitution_is_reported_with_its_position_and_reference_residue(text: ProteinText) -> None:
    hit = nearest(text, "SGTASVVCLLNNFYPK", max_mismatch=1)

    assert hit is not None
    assert hit.mismatches == 1
    assert hit.sites == (15,)
    assert hit.reference[15] == "R"


def test_nothing_is_reported_beyond_the_mismatch_budget(text: ProteinText) -> None:
    assert nearest(text, "SGTASVVCLLNNFDDD", max_mismatch=2) is None


def test_three_distributed_substitutions_in_a_nine_mer_are_found() -> None:
    """Every seven-residue seed differs, but the substitution distance is still exactly three."""
    text = build_protein_text({"reference": "ACDEFGHIK"})

    hit = nearest(text, "WCDAFGWIK", max_mismatch=3)

    assert hit is not None
    assert hit.mismatches == 3
    assert hit.sites == (0, 3, 6)


def test_an_exhaustive_search_over_its_work_bound_is_explicitly_indeterminate() -> None:
    text = build_protein_text({"reference": "ACDEFGHIK"})

    result = nearest(text, "WCDAFGWIK", max_mismatch=3, exhaustive_comparisons_max=0)

    assert isinstance(result, NearMatchIndeterminate)
    assert result.comparisons > result.limit
    assert "fixed-length seeds" in result.reason


def test_a_frequency_capped_seed_uses_the_exact_fallback() -> None:
    text = build_protein_text({"repetitive": "P" * 20})

    hit = nearest(text, "P" * 9, max_mismatch=0, seed_cap=1)

    assert hit is not None
    assert hit.mismatches == 0
    assert hit.offset == 0


def test_a_match_never_spans_two_entries(text: ProteinText) -> None:
    """The sentinel between entries carries a code no query can hold, so it always mismatches."""
    across = ALBUMIN[-6:] + IGKC[:6]

    assert nearest(text, across, max_mismatch=1) is None


def test_a_query_shorter_than_the_seed_is_declined(text: ProteinText) -> None:
    assert nearest(text, "A" * (SEED_LENGTH - 1), max_mismatch=0) is None


def test_the_longest_run_is_exact_below_the_seed_length(text: ProteinText) -> None:
    """Short runs are resolved from the seed index by prefix range, not approximated."""
    assert longest_run(text, "WWWWDAHKSWWWW").length == 5
    assert longest_run(text, "WWWWDAHWWWWWW").length == 3
    assert longest_run(text, "WWWWWWWWWWWW").length == 1


def test_the_longest_run_extends_past_the_seed(text: ProteinText) -> None:
    assert longest_run(text, "WWWWWDAHKSEVAHRFKDWWWWW").length == 13


def test_two_anchors_of_one_peptide_are_summed_over_a_gap(text: ProteinText) -> None:
    """The failure mode the longest run misses: right at both ends, invented in the middle."""
    query = "SGTASVVADKDTFWLNNFYPR"
    hit = anchor_coverage(text, query)

    assert hit.entry == "igkc"
    assert hit.covered == 14
    assert [(start, length) for start, length, _ in hit.runs] == [(0, 7), (14, 7)]
    assert hit.runs[1][2] - hit.runs[0][2] == 9
    assert longest_run(text, query).length == 7


def test_anchors_out_of_order_in_the_protein_are_not_chained(text: ProteinText) -> None:
    """Two runs from the wrong ends of a protein are a coincidence, not one peptide."""
    swapped = IGKC[41:48] + "WWWWWW" + IGKC[0:7]

    assert anchor_coverage(text, swapped, max_gap=256).covered == 7


def test_ordered_anchors_further_apart_than_the_gap_are_not_chained(text: ProteinText) -> None:
    ordered = IGKC[0:7] + "HHHHHH" + IGKC[41:48]

    assert anchor_coverage(text, ordered, max_gap=64).covered == 14
    assert anchor_coverage(text, ordered, max_gap=4).covered == 7


def test_an_over_frequent_seed_is_skipped_rather_than_expanded(text: ProteinText) -> None:
    """Capping a seed can only lose a hit, never invent one, which keeps the category a lower bound."""
    assert longest_run(text, "PPPPPPPPPPPP", seed_cap=1).length == SEED_LENGTH
    assert longest_run(text, "PPPPPPPPPPPP", seed_cap=4096).length == 12


def test_entry_lookup_maps_an_offset_back_to_its_protein(text: ProteinText) -> None:
    assert text.entry_of(0) == "albumin"
    assert text.entry_of(len(ALBUMIN) + 1) == "igkc"
