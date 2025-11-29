"""Tests for anchor-bag FASTA pattern matching.

TDD approach: tests written first, then implementation.
"""

from collections import Counter

import pytest

from alphanovo.utils.anchor_bag_matcher import (
    anchor_bag_search,
    build_fasta_index,
    build_protein_index,
    find_anchor_occurrences,
    match_pattern,
    normalize_il,
    parse_pattern,
)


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

        result = parse_pattern("[FL]ELIQQ[AM]")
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

        with pytest.raises(ValueError, match="[Uu]nmatched"):
            parse_pattern("[ABC")

    def test_parse_unmatched_close_bracket_raises(self):
        """Unmatched ']' raises ValueError."""

        with pytest.raises(ValueError, match="[Uu]nmatched"):
            parse_pattern("ABC]")

    def test_parse_nested_brackets_raises(self):
        """Nested brackets raise ValueError."""

        with pytest.raises(ValueError, match="[Nn]ested"):
            parse_pattern("[[AB]]")

    def test_parse_empty_bag(self):
        """Empty bag [] is allowed (edge case)."""

        result = parse_pattern("A[]B")
        assert result == ["A", Counter(), "B"]


class TestProteinIndex:
    """Test prefix-sum indexing for O(1) window queries."""

    def test_build_index_simple(self):
        """Build index for simple sequence."""

        idx = build_protein_index("P1", "ACAC")
        assert idx.protein_id == "P1"
        assert idx.sequence == "ACAC"

    def test_window_counts_full_sequence(self):
        """Window covering entire sequence."""

        idx = build_protein_index("P1", "ACAC")
        assert idx.window_counts(0, 4) == Counter("ACAC")

    def test_window_counts_partial(self):
        """Partial windows."""

        idx = build_protein_index("P1", "ACAC")
        assert idx.window_counts(0, 2) == Counter("AC")
        assert idx.window_counts(2, 4) == Counter("AC")

    def test_window_counts_single_char(self):
        """Single character window."""

        idx = build_protein_index("P1", "ABCD")
        assert idx.window_counts(0, 1) == Counter("A")
        assert idx.window_counts(3, 4) == Counter("D")

    def test_window_counts_empty(self):
        """Empty window returns empty Counter."""

        idx = build_protein_index("P1", "ABCD")
        assert idx.window_counts(2, 2) == Counter()

    def test_matches_bag_exact(self):
        """Window exactly matches bag."""

        idx = build_protein_index("P1", "PEPTIDE")
        # positions 2-5 are "PTI"
        assert idx.matches_bag(2, 5, Counter("PTI")) is True
        assert idx.matches_bag(2, 5, Counter("TIP")) is True  # Order doesn't matter

    def test_matches_bag_wrong_counts(self):
        """Window has different counts than bag."""

        idx = build_protein_index("P1", "AAAB")
        assert idx.matches_bag(0, 4, Counter("AABB")) is False

    def test_matches_bag_different_length(self):
        """Window length differs from bag size."""

        idx = build_protein_index("P1", "ABCD")
        # Window is 2 chars, bag has 3 chars
        assert idx.matches_bag(0, 2, Counter("ABC")) is False

    def test_window_at_boundaries(self):
        """Test window at sequence boundaries."""

        idx = build_protein_index("P1", "ABCDE")
        assert idx.window_counts(0, 5) == Counter("ABCDE")
        assert idx.window_counts(4, 5) == Counter("E")


class TestAnchorFinder:
    """Test Aho-Corasick anchor finding."""

    def test_find_single_anchor(self):
        """Find single anchor in single protein."""

        indices = {"P1": build_protein_index("P1", "XYZPEPTIDEXYZ")}
        result = find_anchor_occurrences(["PEPTIDE"], indices)
        assert result["P1"]["PEPTIDE"] == [3]

    def test_find_multiple_anchors(self):
        """Find multiple different anchors."""

        indices = {"P1": build_protein_index("P1", "ABCDEFGHIJ")}
        result = find_anchor_occurrences(["ABC", "GHI"], indices)
        assert result["P1"]["ABC"] == [0]
        assert result["P1"]["GHI"] == [6]

    def test_find_overlapping_occurrences(self):
        """Anchor appears multiple times (overlapping)."""
        indices = {"P1": build_protein_index("P1", "AAAA")}
        result = find_anchor_occurrences(["AA"], indices)
        assert result["P1"]["AA"] == [0, 1, 2]

    def test_anchor_not_found(self):
        """Anchor not present in protein."""
        indices = {"P1": build_protein_index("P1", "ABCDEF")}
        result = find_anchor_occurrences(["XYZ"], indices)
        assert "P1" not in result or "XYZ" not in result.get("P1", {})

    def test_empty_anchors_list(self):
        """Empty anchors list returns empty result."""
        indices = {"P1": build_protein_index("P1", "ABCDEF")}
        result = find_anchor_occurrences([], indices)
        assert result == {}

    def test_multiple_proteins(self):
        """Search across multiple proteins."""
        indices = {
            "P1": build_protein_index("P1", "ABCPEPTIDEDEF"),
            "P2": build_protein_index("P2", "XYZPEPTIDE"),
        }
        result = find_anchor_occurrences(["PEPTIDE"], indices)
        assert result["P1"]["PEPTIDE"] == [3]
        assert result["P2"]["PEPTIDE"] == [3]

    def test_anchor_at_start(self):
        """Anchor at position 0."""
        indices = {"P1": build_protein_index("P1", "PEPTIDEXYZ")}
        result = find_anchor_occurrences(["PEPTIDE"], indices)
        assert result["P1"]["PEPTIDE"] == [0]

    def test_anchor_at_end(self):
        """Anchor at end of sequence."""
        indices = {"P1": build_protein_index("P1", "XYZPEPTIDE")}
        result = find_anchor_occurrences(["PEPTIDE"], indices)
        assert result["P1"]["PEPTIDE"] == [3]


class TestPatternMatcher:
    """Test full pattern matching."""

    def test_match_simple_anchor_only(self):
        """Pattern with only anchors (no bags)."""
        elements = ["PEPTIDE"]
        indices = {"P1": build_protein_index("P1", "XYZPEPTIDEXYZ")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 1
        assert matches[0].protein_id == "P1"
        assert matches[0].start == 3
        assert matches[0].end == 10

    def test_match_bag_anchor_bag(self):
        """Pattern [FL]ELIQQ[AM]."""
        elements = [Counter("FL"), "ELIQQ", Counter("AM")]
        # XFLELIQQAMX: FL at 1-2, ELIQQ at 3-7, AM at 8-9
        indices = {"P1": build_protein_index("P1", "XFLELIQQAMX")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 1
        assert matches[0].start == 1
        assert matches[0].end == 10

    def test_match_anchor_bag(self):
        """Pattern PEPT[IPT]DEXYZ (anchors must be >= 4 chars)."""
        elements = ["PEPT", Counter("IPT"), "DEXY"]
        indices = {"P1": build_protein_index("P1", "XPEPTTIPDEXYZ")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 1
        assert matches[0].start == 1
        assert matches[0].end == 12

    def test_no_match_wrong_bag_composition(self):
        """Bag has wrong composition."""
        elements = [Counter("AAA"), "PEPTIDE"]
        indices = {"P1": build_protein_index("P1", "AABPEPTIDE")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 0  # AAB != AAA

    def test_match_adjacent_bags(self):
        """Pattern [AB][CD] matches any permutation."""
        # We need an anchor > 3 chars, so this test should skip
        # Let's test with anchor instead
        elements_with_anchor = [Counter("AB"), "XXXX", Counter("CD")]
        indices = {"P1": build_protein_index("P1", "YBAXXXXDCY")}
        matches = match_pattern(elements_with_anchor, indices)
        assert len(matches) == 1

    def test_no_match_anchor_not_found(self):
        """Pattern anchor not in protein."""
        elements = ["NOTFOUND"]
        indices = {"P1": build_protein_index("P1", "ABCDEF")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 0

    def test_empty_pattern(self):
        """Empty pattern returns no matches."""
        elements: list = []
        indices = {"P1": build_protein_index("P1", "ABCDEF")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 0

    def test_multiple_matches_same_protein(self):
        """Pattern matches multiple times in same protein."""
        elements = ["AAAA"]
        indices = {"P1": build_protein_index("P1", "XAAAAXAAAAX")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 2

    def test_skip_no_long_anchor(self):
        """Skip pattern if no anchor > 3 chars."""
        # Only bags and short anchors - should be skipped
        elements = [Counter("AB"), "XX", Counter("CD")]
        indices = {"P1": build_protein_index("P1", "ABXXCD")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 0  # Skipped due to no anchor > 3 chars

    def test_match_at_sequence_start(self):
        """Match at position 0."""

        elements = ["PEPTIDE"]
        indices = {"P1": build_protein_index("P1", "PEPTIDEXYZ")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 1
        assert matches[0].start == 0

    def test_match_at_sequence_end(self):
        """Match at end of sequence."""
        elements = ["PEPTIDE"]
        indices = {"P1": build_protein_index("P1", "XYZPEPTIDE")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 1
        assert matches[0].end == 10  # len("XYZPEPTIDE")

    def test_match_bag_at_start(self):
        """Bag at N-terminus."""
        elements = [Counter("AB"), "PEPTIDE"]
        indices = {"P1": build_protein_index("P1", "BAPEPTIDEXYZ")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 1
        assert matches[0].start == 0

    def test_match_bag_at_end(self):
        """Bag at C-terminus."""
        elements = ["PEPTIDE", Counter("XY")]
        indices = {"P1": build_protein_index("P1", "ABCPEPTIDEYX")}
        matches = match_pattern(elements, indices)
        assert len(matches) == 1
        assert matches[0].end == 12  # len("ABCPEPTIDEYX")


class TestHighLevelAPI:
    """Test high-level search API."""

    def test_anchor_bag_search_basic(self, tmp_path):
        """Basic search with mixed patterns."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZPEPTIDEXYZ\n>P2\nABCDEF\n")

        patterns = ["PEPTIDE", "NOTFOUND"]
        not_found, p2prot, prot2p = anchor_bag_search(patterns, fasta_path)

        assert "NOTFOUND" in not_found
        assert p2prot["PEPTIDE"] == {"P1"}
        assert "P1" in prot2p
        assert "PEPTIDE" in prot2p["P1"]

    def test_anchor_bag_search_with_bags(self, tmp_path):
        """Search with anchor-bag pattern."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXFLELIQQAMX\n")

        patterns = ["[FL]ELIQQ[AM]"]
        not_found, p2prot, _prot2p = anchor_bag_search(patterns, fasta_path)

        assert len(not_found) == 0
        assert "[FL]ELIQQ[AM]" in p2prot
        assert p2prot["[FL]ELIQQ[AM]"] == {"P1"}

    def test_anchor_bag_search_empty_patterns(self, tmp_path):
        """Empty pattern list."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nABCDEF\n")

        not_found, p2prot, prot2p = anchor_bag_search([], fasta_path)

        assert not_found == set()
        assert p2prot == {}
        assert prot2p == {}

    def test_anchor_bag_search_multiple_proteins(self, tmp_path):
        """Search across multiple proteins."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXPEPTIDEX\n>P2\nYPEPTIDEY\n>P3\nABCDEF\n")

        patterns = ["PEPTIDE"]
        not_found, p2prot, _prot2p = anchor_bag_search(patterns, fasta_path)

        assert len(not_found) == 0
        assert p2prot["PEPTIDE"] == {"P1", "P2"}

    def test_anchor_bag_search_skip_short_anchors(self, tmp_path):
        """Patterns with only short anchors are skipped."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nABCD\n")

        patterns = ["[AB][CD]"]  # All bags, no long anchors
        not_found, _p2prot, _prot2p = anchor_bag_search(patterns, fasta_path)

        assert "[AB][CD]" in not_found  # Skipped due to no anchor >= 4

    def test_build_fasta_index(self, tmp_path):
        """Test building FASTA index."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nACDEF\n>P2\nGHIKL\n")

        indices = build_fasta_index(fasta_path)

        assert len(indices) == 2
        assert "P1" in indices
        assert "P2" in indices
        assert indices["P1"].sequence == "ACDEF"
        assert indices["P2"].sequence == "GHIKL"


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

    def test_build_fasta_index_with_normalizer(self, tmp_path):
        """build_fasta_index normalizes sequences when normalizer provided."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nPEPTLDE\n")

        # Without normalizer - keeps L
        indices = build_fasta_index(fasta_path, normalizer=None)
        assert indices["P1"].sequence == "PEPTLDE"

        # With I/L normalizer - L becomes I
        indices = build_fasta_index(fasta_path, normalizer=normalize_il)
        assert indices["P1"].sequence == "PEPTIDE"

    def test_anchor_bag_search_il_agnostic_by_default(self, tmp_path):
        """anchor_bag_search is I/L agnostic by default."""
        fasta_path = tmp_path / "test.fasta"
        # Protein has I, pattern has L - should still match
        fasta_path.write_text(">P1\nXYZPEPTIDEXYZ\n")

        patterns = ["PEPTLDE"]  # L instead of I
        not_found, p2prot, _prot2p = anchor_bag_search(patterns, fasta_path)

        assert len(not_found) == 0
        assert "PEPTLDE" in p2prot
        assert p2prot["PEPTLDE"] == {"P1"}

    def test_anchor_bag_search_il_agnostic_bags(self, tmp_path):
        """Bags are also I/L agnostic."""
        fasta_path = tmp_path / "test.fasta"
        # Protein has FLEIIQQ (with I), pattern has [FL]ELIQQ (with L in bag)
        fasta_path.write_text(">P1\nXFIEIIQQAMX\n")

        patterns = ["[FL]EIIQQ[AM]"]  # L in bag
        not_found, p2prot, _prot2p = anchor_bag_search(patterns, fasta_path)

        assert len(not_found) == 0
        assert "[FL]EIIQQ[AM]" in p2prot

    def test_anchor_bag_search_no_normalization(self, tmp_path):
        """anchor_bag_search can disable I/L normalization."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZPEPTIDEXYZ\n")

        patterns = ["PEPTLDE"]  # L instead of I
        # Explicitly disable normalization
        not_found, _p2prot, _prot2p = anchor_bag_search(patterns, fasta_path, normalizer=None)

        # Should NOT match because L != I without normalization
        assert "PEPTLDE" in not_found
