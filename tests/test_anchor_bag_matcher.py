"""Tests for anchor-bag FASTA pattern matching.

TDD approach: tests written first, then implementation.
"""

from collections import Counter

import pytest

from alphanovo.utils.anchor_bag_matcher import (
    MIN_ANCHOR_LENGTH,
    MIN_SPACED_ANCHOR_LENGTH,
    _compute_element_lengths,
    _select_seed_anchors_spaced,
    anchor_bag_search,
    build_flat_proteome,
    find_anchor_positions,
    match_pattern,
    normalize_il,
    parse_pattern,
)
from alphanovo.utils.fasta_mapping import parse_fasta


def _flat(sequences: dict[str, str], pad: int = 32):
    """Flatten sequences without I/L normalization."""
    return build_flat_proteome(sequences, str, pad=pad)


def _positions(sequences: dict[str, str], anchors: list[str]) -> dict[str, list[int]]:
    """Anchor positions as plain lists of global offsets."""
    found = find_anchor_positions(anchors, _flat(sequences))
    return {anchor: array.tolist() for anchor, array in found.items()}


def _match(sequences: dict[str, str], elements: list, *, find_any: bool = False) -> list:
    """Match a parsed pattern against sequences, without I/L normalization."""
    flat = _flat(sequences, pad=sum(_compute_element_lengths(elements)))
    anchors = sorted({e for e in elements if isinstance(e, str)})
    return match_pattern(elements, find_anchor_positions(anchors, flat), flat, find_any=find_any)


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

    def test_bag_composition_must_match_exactly(self):
        """A window with the wrong residue counts is not a match."""
        assert _match({"P1": "AABPEPTIDE"}, [Counter("AAA"), "PEPTIDE"]) == []
        assert len(_match({"P1": "AAAPEPTIDE"}, [Counter("AAA"), "PEPTIDE"])) == 1

    def test_bag_matches_any_permutation(self):
        """Bags are unordered, so any arrangement of the residues matches."""
        assert len(_match({"P1": "YBAXXXXDCY"}, [Counter("AB"), "XXXX", Counter("CD")])) == 1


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


class TestPatternMatcher:
    """Test full pattern matching."""

    def test_match_simple_anchor_only(self):
        """Pattern with only anchors (no bags)."""
        elements = ["PEPTIDE"]
        matches = _match({"P1": "XYZPEPTIDEXYZ"}, elements)
        assert len(matches) == 1
        assert matches[0].protein_id == "P1"
        assert matches[0].start == 3
        assert matches[0].end == 10

    def test_match_bag_anchor_bag(self):
        """Pattern [FL]ELIQQ[AM]."""
        elements = [Counter("FL"), "ELIQQ", Counter("AM")]
        # XFLELIQQAMX: FL at 1-2, ELIQQ at 3-7, AM at 8-9
        matches = _match({"P1": "XFLELIQQAMX"}, elements)
        assert len(matches) == 1
        assert matches[0].start == 1
        assert matches[0].end == 10

    def test_match_anchor_bag(self):
        """Pattern PEPT[IPT]DEXYZ (anchors must be >= 4 chars)."""
        elements = ["PEPT", Counter("IPT"), "DEXY"]
        matches = _match({"P1": "XPEPTTIPDEXYZ"}, elements)
        assert len(matches) == 1
        assert matches[0].start == 1
        assert matches[0].end == 12

    def test_no_match_wrong_bag_composition(self):
        """Bag has wrong composition."""
        elements = [Counter("AAA"), "PEPTIDE"]
        matches = _match({"P1": "AABPEPTIDE"}, elements)
        assert len(matches) == 0  # AAB != AAA

    def test_match_adjacent_bags(self):
        """Pattern [AB][CD] matches any permutation."""
        # We need an anchor > 3 chars, so this test should skip
        # Let's test with anchor instead
        elements = [Counter("AB"), "XXXX", Counter("CD")]
        matches = _match({"P1": "YBAXXXXDCY"}, elements)
        assert len(matches) == 1

    def test_no_match_anchor_not_found(self):
        """Pattern anchor not in protein."""
        elements = ["NOTFOUND"]
        matches = _match({"P1": "ABCDEF"}, elements)
        assert len(matches) == 0

    def test_empty_pattern(self):
        """Empty pattern returns no matches."""
        elements: list = []
        matches = _match({"P1": "ABCDEF"}, elements)
        assert len(matches) == 0

    def test_multiple_matches_same_protein(self):
        """Pattern matches multiple times in same protein."""
        elements = ["AAAA"]
        matches = _match({"P1": "XAAAAXAAAAX"}, elements)
        assert len(matches) == 2

    def test_skip_no_long_anchor(self):
        """Skip pattern if no anchor > 3 chars."""
        # Only bags and short anchors - should be skipped
        elements = [Counter("AB"), "XX", Counter("CD")]
        matches = _match({"P1": "ABXXCD"}, elements)
        assert len(matches) == 0  # Skipped due to no anchor > 3 chars

    def test_match_at_sequence_start(self):
        """Match at position 0."""
        elements = ["PEPTIDE"]
        matches = _match({"P1": "PEPTIDEXYZ"}, elements)
        assert len(matches) == 1
        assert matches[0].start == 0

    def test_match_at_sequence_end(self):
        """Match at end of sequence."""
        elements = ["PEPTIDE"]
        matches = _match({"P1": "XYZPEPTIDE"}, elements)
        assert len(matches) == 1
        assert matches[0].end == 10  # len("XYZPEPTIDE")

    def test_match_bag_at_start(self):
        """Bag at N-terminus."""
        elements = [Counter("AB"), "PEPTIDE"]
        matches = _match({"P1": "BAPEPTIDEXYZ"}, elements)
        assert len(matches) == 1
        assert matches[0].start == 0

    def test_match_bag_at_end(self):
        """Bag at C-terminus."""
        elements = ["PEPTIDE", Counter("XY")]
        matches = _match({"P1": "ABCPEPTIDEYX"}, elements)
        assert len(matches) == 1
        assert matches[0].end == 12  # len("ABCPEPTIDEYX")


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

    def test_match_pattern_spaced_basic(self):
        """Match pattern with 3-char anchor via spaced matching."""
        # Pattern: A[BC]DEF (no anchor >= 4, but DEF is 3, total = 4)
        elements = ["A", Counter("BC"), "DEF"]
        matches = _match({"P1": "XYZACBDEFXYZ"}, elements)

        assert len(matches) == 1
        assert matches[0].protein_id == "P1"
        assert matches[0].start == 3  # "ACBDEF" starts at position 3
        assert matches[0].end == 9

    def test_match_pattern_spaced_primary_at_end(self):
        """Primary anchor at pattern end."""
        # Pattern: ABC[DE]F -> anchor ABC (3) at start, F (1) at end
        elements = ["ABC", Counter("DE"), "F"]
        matches = _match({"P1": "XYZABCEDFXYZ"}, elements)

        assert len(matches) == 1
        assert (matches[0].start, matches[0].end) == (3, 9)

    def test_match_pattern_spaced_multiple_secondary(self):
        """Multiple secondary anchors verified at expected offsets."""
        # Pattern: AB[C]DE[F]GHI -> primary=GHI, secondary=AB,DE
        elements = ["AB", Counter("C"), "DE", Counter("F"), "GHI"]
        matches = _match({"P1": "XYZABCDEFGHIXYZ"}, elements)

        assert len(matches) == 1
        assert (matches[0].start, matches[0].end) == (3, 12)

    def test_match_pattern_spaced_no_match_secondary_mismatch(self):
        """No match when secondary anchor at wrong position."""
        # Pattern: AB[C]DEF -> expects AB at start, DEF 3 positions later
        elements = ["AB", Counter("C"), "DEF"]
        # Protein has AB...DEF but with wrong spacing
        matches = _match({"P1": "XYZABXXDEFXYZ"}, elements)

        # No match: AB at 3, DEF at 7 (offset 4, not 3)
        assert len(matches) == 0

    def test_match_pattern_spaced_bag_mismatch(self):
        """No match when bag composition doesn't match."""
        # Pattern: A[BC]DEF -> expects bag with B,C
        elements = ["A", Counter("BC"), "DEF"]
        # Protein has A-XX-DEF where XX != BC
        matches = _match({"P1": "XYZAXXDEFXYZ"}, elements)

        assert len(matches) == 0

    def test_match_pattern_spaced_multiple_matches(self):
        """Multiple matches in same protein."""
        # Pattern: A[B]CDE -> primary=CDE (3), secondary=A
        elements = ["A", Counter("B"), "CDE"]
        matches = _match({"P1": "ABCDEXXABCDEXX"}, elements)

        assert len(matches) == 2

    def test_match_pattern_still_skips_max_anchor_2(self):
        """Pattern with max anchor 2 is still skipped."""
        # Pattern: A[BC]D[EF]GH -> max anchor = 2, total = 4
        elements = ["A", Counter("BC"), "D", Counter("EF"), "GH"]
        matches = _match({"P1": "ACBDFEGH"}, elements)

        # Should be skipped - primary anchor < 3
        assert len(matches) == 0

    def test_anchor_bag_search_spaced(self, tmp_path):
        """High-level API finds patterns via spaced matching."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZACBDEFXYZ\n")
        fasta = parse_fasta(fasta_path)

        # Pattern with 3-char max anchor
        patterns = ["A[BC]DEF"]
        _not_found, p2prot, _ = anchor_bag_search(patterns, fasta)

        assert "A[BC]DEF" in p2prot
        assert p2prot["A[BC]DEF"] == {"P1"}

    def test_anchor_bag_search_spaced_not_found(self, tmp_path):
        """High-level API correctly reports not found for spaced patterns."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZABCDEFXYZ\n")
        fasta = parse_fasta(fasta_path)

        # Pattern doesn't match (wrong bag composition)
        patterns = ["A[XY]DEF"]
        not_found, _, _ = anchor_bag_search(patterns, fasta)

        assert "A[XY]DEF" in not_found


class TestAnchorBagSearch:
    """Test anchor_bag_search() high-level API."""

    def test_anchor_bag_search_basic(self, tmp_path):
        """Basic search with mixed patterns."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZPEPTIDEXYZ\n>P2\nABCDEF\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["PEPTIDE", "NOTFOUND"]
        not_found, p2prot, prot2p = anchor_bag_search(patterns, fasta)

        assert "NOTFOUND" in not_found
        assert p2prot["PEPTIDE"] == {"P1"}
        assert "P1" in prot2p
        assert "PEPTIDE" in prot2p["P1"]

    def test_anchor_bag_search_with_bags(self, tmp_path):
        """Search with anchor-bag pattern."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXFLELIQQAMX\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["[FL]ELIQQ[AM]"]
        not_found, p2prot, _prot2p = anchor_bag_search(patterns, fasta)

        assert len(not_found) == 0
        assert "[FL]ELIQQ[AM]" in p2prot
        assert p2prot["[FL]ELIQQ[AM]"] == {"P1"}

    def test_anchor_bag_search_empty_patterns(self, tmp_path):
        """Empty pattern list."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nABCDEF\n")
        fasta = parse_fasta(fasta_path)

        not_found, p2prot, prot2p = anchor_bag_search([], fasta)

        assert not_found == set()
        assert p2prot == {}
        assert prot2p == {}

    def test_anchor_bag_search_multiple_proteins(self, tmp_path):
        """Search across multiple proteins."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXPEPTIDEX\n>P2\nYPEPTIDEY\n>P3\nABCDEF\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["PEPTIDE"]
        not_found, p2prot, _prot2p = anchor_bag_search(patterns, fasta)

        assert len(not_found) == 0
        assert p2prot["PEPTIDE"] == {"P1", "P2"}

    def test_anchor_bag_search_skip_short_anchors(self, tmp_path):
        """Patterns with only short anchors are skipped."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nABCD\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["[AB][CD]"]  # All bags, no long anchors
        not_found, _p2prot, _prot2p = anchor_bag_search(patterns, fasta)

        assert "[AB][CD]" in not_found  # Skipped due to no anchor >= 4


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

    def test_anchor_bag_search_il_agnostic_by_default(self, tmp_path):
        """anchor_bag_search is I/L agnostic by default."""
        fasta_path = tmp_path / "test.fasta"
        # Protein has I, pattern has L - should still match
        fasta_path.write_text(">P1\nXYZPEPTIDEXYZ\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["PEPTLDE"]  # L instead of I
        not_found, p2prot, _prot2p = anchor_bag_search(patterns, fasta)

        assert len(not_found) == 0
        assert "PEPTLDE" in p2prot
        assert p2prot["PEPTLDE"] == {"P1"}

    def test_anchor_bag_search_il_agnostic_bags(self, tmp_path):
        """Bags are also I/L agnostic."""
        fasta_path = tmp_path / "test.fasta"
        # Protein has FLEIIQQ (with I), pattern has [FL]ELIQQ (with L in bag)
        fasta_path.write_text(">P1\nXFIEIIQQAMX\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["[FL]EIIQQ[AM]"]  # L in bag
        not_found, p2prot, _prot2p = anchor_bag_search(patterns, fasta)

        assert len(not_found) == 0
        assert "[FL]EIIQQ[AM]" in p2prot

    def test_anchor_bag_search_no_normalization(self, tmp_path):
        """anchor_bag_search can disable I/L normalization."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZPEPTIDEXYZ\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["PEPTLDE"]  # L instead of I
        # Use str identity to disable I/L normalization
        not_found, _p2prot, _prot2p = anchor_bag_search(patterns, fasta, normalizer=str)

        # Should NOT match because L != I without normalization
        assert "PEPTLDE" in not_found
