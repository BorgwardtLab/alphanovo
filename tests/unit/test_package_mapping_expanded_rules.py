"""Behavioral boundaries for the current-cohort composed package rewrites."""

import pytest

from experiments.metaproteomics_explorations.package_mapping_expanded_rules import (
    MAX_SOURCE_ID,
    ORDINAL_LIMIT,
    bag_variants,
    decode_query_id,
    encode_query_id,
    sequence_variants,
)


def test_sequence_minimal_depth_excludes_baseline_and_retains_three_reversions() -> None:
    variants = {value: depth for depth, value in sequence_variants("DDD")}

    assert variants["NND"] == 2
    assert variants["NNN"] == 3
    assert "DDD" not in variants
    assert "DDN" not in variants
    assert "NNN" not in {value for _, value in sequence_variants("DDD", max_depth=2)}


def test_inverse_sequence_rewrites_do_not_reemit_the_original() -> None:
    assert list(sequence_variants("N")) == []


def test_bag_composition_reaches_depth_three_without_cycle_duplicates() -> None:
    rows = list(bag_variants("PEPNQ[AG]"))
    variants = {value: depth for depth, value, _ in rows}

    assert variants["PEPNQQ"] == 1
    assert variants["PEP[GG]QQ"] == 2
    assert variants["PEP[GG][AG]Q"] == 3
    assert "PEPNQ[AG]" not in variants
    assert len(variants) == len(rows)


def test_adjacent_bags_collapse_independently_without_losing_element_order() -> None:
    variants = {value: depth for depth, value, _ in bag_variants("PEP[AG][GG]TIDE")}

    assert variants["PEPQNTIDE"] == 2
    assert variants["PEPQ[GG]TIDE"] == 1
    assert variants["PEP[AG]NTIDE"] == 1
    assert "PEPNQTIDE" not in variants


def test_unsearchable_intermediate_is_retained_even_if_later_variant_is_searchable() -> None:
    variants = {value: (depth, searchable) for depth, value, searchable in bag_variants("PEPN[AG]")}

    assert variants["PEP[GG][AG]"] == (1, False)
    assert variants["PEP[GG]Q"] == (2, True)


def test_signed64_query_boundary_round_trips_without_depth_or_source_collision() -> None:
    largest = encode_query_id(MAX_SOURCE_ID, 3, ORDINAL_LIMIT - 1)

    assert largest == (1 << 63) - 1
    assert decode_query_id(largest) == (MAX_SOURCE_ID, 3, ORDINAL_LIMIT - 1)
    assert decode_query_id(encode_query_id(1, 2, 0)) == (1, 2, 0)
    assert encode_query_id(1, 3, ORDINAL_LIMIT - 1) < encode_query_id(2, 1, 0)


@pytest.mark.parametrize(
    ("source_id", "depth", "ordinal"),
    [(0, 1, 0), (MAX_SOURCE_ID + 1, 1, 0), (1, 0, 0), (1, 4, 0), (1, 1, -1), (1, 1, ORDINAL_LIMIT)],
)
def test_query_encoding_rejects_bit_overflow(source_id: int, depth: int, ordinal: int) -> None:
    with pytest.raises(ValueError):
        encode_query_id(source_id, depth, ordinal)


@pytest.mark.parametrize("query_id", [0, -1, 1 << 32, 1 << 63])
def test_query_decoding_rejects_invalid_fields(query_id: int) -> None:
    with pytest.raises(ValueError):
        decode_query_id(query_id)
