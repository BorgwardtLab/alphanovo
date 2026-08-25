"""Tests for anchor-bag pattern parsing, searchability, and anchor location."""

from collections import Counter

import pytest

from alphanovo.utils.anchor_bag_matcher import (
    MIN_ANCHOR_LENGTH,
    MIN_SPACED_ANCHOR_LENGTH,
    _compute_element_lengths,
    _select_seed_anchors_spaced,
    build_flat_proteome,
    find_anchor_positions,
    normalize_il,
    parse_pattern,
)


def _flat(sequences: dict[str, str], pad: int = 32):
    """Flatten sequences without I/L normalization."""
    return build_flat_proteome(sequences, str, pad=pad)


def _positions(sequences: dict[str, str], anchors: list[str]) -> dict[str, list[int]]:
    """Anchor positions as plain lists of global offsets."""
    found = find_anchor_positions(anchors, _flat(sequences))
    return {anchor: array.tolist() for anchor, array in found.items()}


class TestParsePattern:
    """Test bracket notation parsing."""

    def test_parse_simple_anchor(self):
        """Single anchor without bags."""

        result = parse_pattern("PEPTIDE")
        assert result == ["PEPTIDE"]

    def test_parse_simple_bag(self):
        """Single bag without anchors."""

        result = parse_pattern("[ABC]")
        assert result == [Counter("ABC")]

    def test_parse_anchor_bag_anchor(self):
        """Pattern with bag in the middle: PE[IPT]DE."""

        result = parse_pattern("PE[IPT]DE")
        assert result == ["PE", Counter("IPT"), "DE"]

    def test_parse_bag_anchor_bag(self):
        """Pattern [FL]ELIQQ[AM]."""

        result = parse_pattern("[FL]ELIQQ[AM]", normalizer=str)
        assert result == [Counter("FL"), "ELIQQ", Counter("AM")]

    def test_parse_empty_string(self):
        """Empty pattern returns empty list."""

        result = parse_pattern("")
        assert result == []

    def test_parse_repeated_letters_in_bag(self):
        """Bag with repeated letters [AABB]."""

        result = parse_pattern("[AABB]")
        assert result == [Counter({"A": 2, "B": 2})]

    def test_parse_adjacent_bags(self):
        """Two adjacent bags [AB][CD]."""

        result = parse_pattern("[AB][CD]")
        assert result == [Counter("AB"), Counter("CD")]

    def test_parse_unmatched_open_bracket_raises(self):
        """Unmatched '[' raises ValueError."""

        with pytest.raises(ValueError, match=r"[Uu]nmatched"):
            parse_pattern("[ABC")

    def test_parse_unmatched_close_bracket_raises(self):
        """Unmatched ']' raises ValueError."""

        with pytest.raises(ValueError, match=r"[Uu]nmatched"):
            parse_pattern("ABC]")

    def test_parse_nested_brackets_raises(self):
        """Nested brackets raise ValueError."""

        with pytest.raises(ValueError, match=r"[Nn]ested"):
            parse_pattern("[[AB]]")

    def test_parse_empty_bag(self):
        """Empty bag [] is allowed (edge case)."""

        result = parse_pattern("A[]B")
        assert result == ["A", Counter(), "B"]


class TestFlatProteome:
    """Test proteome flattening."""

    def test_protein_starts_account_for_separators(self):
        """Each protein starts one past the end of the previous one."""
        flat = _flat({"P1": "ACDEF", "P2": "GHIKL"})
        assert flat.protein_ids == ["P1", "P2"]
        assert flat.protein_starts.tolist() == [0, 6]

    def test_sequences_are_normalized(self):
        """The normalizer is applied to every sequence."""
        assert build_flat_proteome({"P1": "PEPTLDE"}, str, pad=8).buffer.tobytes().startswith(b"PEPTLDE")
        assert build_flat_proteome({"P1": "PEPTLDE"}, normalize_il, pad=8).buffer.tobytes().startswith(b"PEPTIDE")

    def test_buffer_is_padded_for_bounds_free_reads(self):
        """Trailing separators let a window start at the last residue."""
        flat = _flat({"P1": "ACDEF"}, pad=10)
        assert flat.buffer.size == len("ACDEF") + 10 + 1


class TestAnchorFinder:
    """Test trie-based anchor location."""

    def test_find_single_anchor(self):
        """Find single anchor in single protein."""
        assert _positions({"P1": "XYZPEPTIDEXYZ"}, ["PEPTIDE"]) == {"PEPTIDE": [3]}

    def test_find_multiple_anchors(self):
        """Find multiple different anchors."""
        result = _positions({"P1": "ABCDEFGHIJ"}, ["ABC", "GHI"])
        assert result == {"ABC": [0], "GHI": [6]}

    def test_find_overlapping_occurrences(self):
        """Anchor appears multiple times (overlapping), in ascending order."""
        assert _positions({"P1": "AAAA"}, ["AA"]) == {"AA": [0, 1, 2]}

    def test_anchor_not_found(self):
        """Anchor not present in protein is absent from the result."""
        assert _positions({"P1": "ABCDEF"}, ["XYZ"]) == {}

    def test_empty_anchors_list(self):
        """Empty anchors list returns empty result."""
        assert _positions({"P1": "ABCDEF"}, []) == {}

    def test_positions_are_global_offsets(self):
        """Positions index the flattened proteome, not each protein."""
        # P1 occupies 0-12, its separator 13, so P2 starts at 14.
        result = _positions({"P1": "ABCPEPTIDEDEF", "P2": "XYZPEPTIDE"}, ["PEPTIDE"])
        assert result == {"PEPTIDE": [3, 17]}

    def test_anchor_at_start(self):
        """Anchor at position 0."""
        assert _positions({"P1": "PEPTIDEXYZ"}, ["PEPTIDE"]) == {"PEPTIDE": [0]}

    def test_anchor_at_end(self):
        """Anchor at end of sequence."""
        assert _positions({"P1": "XYZPEPTIDE"}, ["PEPTIDE"]) == {"PEPTIDE": [3]}

    def test_anchor_never_spans_protein_boundary(self):
        """The separator prevents matches straddling two proteins."""
        assert _positions({"P1": "XYZPEP", "P2": "TIDEXYZ"}, ["PEPTIDE"]) == {}


class TestSpacedAnchorMatching:
    """Test spaced anchor matching (patterns with max anchor 3, total resolved >= 4)."""

    def test_constants_values(self):
        """Verify constants have expected values."""
        assert MIN_ANCHOR_LENGTH == 4
        assert MIN_SPACED_ANCHOR_LENGTH == 3

    def test_select_seed_anchors_spaced_basic(self):
        """Basic spaced anchor selection with 3-char primary."""
        # Pattern: A[BC]DEF -> anchors: A@0, DEF@3
        elements = ["A", Counter("BC"), "DEF"]
        lengths = _compute_element_lengths(elements)

        result = _select_seed_anchors_spaced(elements, lengths)

        assert result is not None
        # Sorted by length: DEF first, then A
        assert len(result) == 2
        assert result[0][1] == "DEF"  # Primary anchor (longest)
        assert result[0][2] == 3  # Offset from start
        assert result[1][1] == "A"  # Secondary anchor
        assert result[1][2] == 0  # Offset from start

    def test_select_seed_anchors_spaced_insufficient_total(self):
        """Reject pattern with total resolved < 4."""
        # Pattern: A[BC]DE -> total resolved = 3 (A + DE)
        elements = ["A", Counter("BC"), "DE"]
        lengths = _compute_element_lengths(elements)

        result = _select_seed_anchors_spaced(elements, lengths)

        assert result is None

    def test_select_seed_anchors_spaced_primary_too_short(self):
        """Reject pattern with primary anchor < 3."""
        # Pattern: A[BC]D[EF]GH -> max anchor = 2
        elements = ["A", Counter("BC"), "D", Counter("EF"), "GH"]
        lengths = _compute_element_lengths(elements)

        result = _select_seed_anchors_spaced(elements, lengths)

        assert result is None  # Max anchor is 2, need >= 3

    def test_select_seed_anchors_spaced_multiple_anchors(self):
        """Multiple anchors sorted by length."""
        # Pattern: AB[C]DE[F]GHI -> anchors: AB@0, DE@3, GHI@6
        elements = ["AB", Counter("C"), "DE", Counter("F"), "GHI"]
        lengths = _compute_element_lengths(elements)

        result = _select_seed_anchors_spaced(elements, lengths)

        assert result is not None
        assert len(result) == 3
        # Sorted by length: GHI (3), then AB (2), then DE (2)
        assert result[0][1] == "GHI"
        assert result[0][2] == 6  # offset


class TestILNormalization:
    """Test I/L agnostic matching behavior."""

    def test_normalize_il_replaces_l_with_i(self):
        """normalize_il replaces all L with I."""
        assert normalize_il("PEPTIDE") == "PEPTIDE"
        assert normalize_il("PEPTLDE") == "PEPTIDE"
        assert normalize_il("LEPTIDE") == "IEPTIDE"
        assert normalize_il("LLL") == "III"
        assert normalize_il("") == ""

    def test_parse_pattern_with_il_normalizer(self):
        """parse_pattern normalizes I/L in anchors and bags."""
        # Anchor normalization
        result = parse_pattern("PEPTLDE", normalizer=normalize_il)
        assert result == ["PEPTIDE"]

        # Bag normalization - L becomes I
        result = parse_pattern("[FL]ELIQQ", normalizer=normalize_il)
        assert result == [Counter({"F": 1, "I": 1}), "EIIQQ"]
