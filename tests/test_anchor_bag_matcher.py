"""Tests for anchor-bag FASTA pattern matching.

TDD approach: tests written first, then implementation.
"""

from collections import Counter
from itertools import islice

import pytest

from alphanovo.utils import anchor_bag_matcher, mass_equivalent
from alphanovo.utils.anchor_bag_matcher import (
    MIN_ANCHOR_LENGTH,
    MIN_SPACED_ANCHOR_LENGTH,
    _compute_element_lengths,
    _select_seed_anchors_spaced,
    anchor_bag_search,
    build_fasta_index,
    build_protein_index,
    expand_pattern_variants,
    find_anchor_occurrences,
    iter_distinct_orderings,
    match_pattern,
    normalize_il,
    parse_pattern,
)
from alphanovo.utils.fasta_mapping import parse_fasta


def _get_anchor_occurrences(elements, protein_indices):
    """Helper to compute anchor_occurrences for testing."""
    anchors = [e for e in elements if isinstance(e, str)]
    return find_anchor_occurrences(anchors, protein_indices)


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


class TestIterDistinctOrderings:
    """The one generator behind FASTA bag expansion and AIRR null planning."""

    def test_distinct_residues_yield_every_ordering_ascending(self):
        assert list(iter_distinct_orderings(Counter("QVS"))) == ["QSV", "QVS", "SQV", "SVQ", "VQS", "VSQ"]

    def test_repeated_residues_collapse_orderings_that_spell_the_same_string(self):
        """A bag is a multiset, so `AAG` has three orderings and not six."""
        assert list(iter_distinct_orderings(Counter("AAG"))) == ["AAG", "AGA", "GAA"]

    def test_one_repeated_residue_yields_a_single_ordering(self):
        assert list(iter_distinct_orderings(Counter("A" * 8))) == ["A" * 8]

    def test_an_empty_bag_yields_one_empty_ordering(self):
        assert list(iter_distinct_orderings(Counter())) == [""]

    def test_generation_is_lazy_so_a_capped_caller_never_pays_for_the_whole_bag(self):
        """Twenty A and twenty G have 137 billion orderings; taking the first three must be cheap."""
        orderings = list(islice(iter_distinct_orderings(Counter("A" * 20 + "G" * 20)), 3))

        assert orderings[0] == "A" * 20 + "G" * 20
        assert len(set(orderings)) == 3
        assert orderings == sorted(orderings)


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
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 1
        assert matches[0].protein_id == "P1"
        assert matches[0].start == 3
        assert matches[0].end == 10

    def test_match_bag_anchor_bag(self):
        """Pattern [FL]ELIQQ[AM]."""
        elements = [Counter("FL"), "ELIQQ", Counter("AM")]
        # XFLELIQQAMX: FL at 1-2, ELIQQ at 3-7, AM at 8-9
        indices = {"P1": build_protein_index("P1", "XFLELIQQAMX")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 1
        assert matches[0].start == 1
        assert matches[0].end == 10

    def test_match_anchor_bag(self):
        """Pattern PEPT[IPT]DEXYZ (anchors must be >= 4 chars)."""
        elements = ["PEPT", Counter("IPT"), "DEXY"]
        indices = {"P1": build_protein_index("P1", "XPEPTTIPDEXYZ")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 1
        assert matches[0].start == 1
        assert matches[0].end == 12

    def test_no_match_wrong_bag_composition(self):
        """Bag has wrong composition."""
        elements = [Counter("AAA"), "PEPTIDE"]
        indices = {"P1": build_protein_index("P1", "AABPEPTIDE")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 0  # AAB != AAA

    def test_match_adjacent_bags(self):
        """Pattern [AB][CD] matches any permutation."""
        # We need an anchor > 3 chars, so this test should skip
        # Let's test with anchor instead
        elements = [Counter("AB"), "XXXX", Counter("CD")]
        indices = {"P1": build_protein_index("P1", "YBAXXXXDCY")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 1

    def test_no_match_anchor_not_found(self):
        """Pattern anchor not in protein."""
        elements = ["NOTFOUND"]
        indices = {"P1": build_protein_index("P1", "ABCDEF")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 0

    def test_empty_pattern(self):
        """Empty pattern returns no matches."""
        elements: list = []
        indices = {"P1": build_protein_index("P1", "ABCDEF")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 0

    def test_multiple_matches_same_protein(self):
        """Pattern matches multiple times in same protein."""
        elements = ["AAAA"]
        indices = {"P1": build_protein_index("P1", "XAAAAXAAAAX")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 2

    def test_skip_no_long_anchor(self):
        """Skip pattern if no anchor > 3 chars."""
        # Only bags and short anchors - should be skipped
        elements = [Counter("AB"), "XX", Counter("CD")]
        indices = {"P1": build_protein_index("P1", "ABXXCD")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 0  # Skipped due to no anchor > 3 chars

    def test_match_at_sequence_start(self):
        """Match at position 0."""
        elements = ["PEPTIDE"]
        indices = {"P1": build_protein_index("P1", "PEPTIDEXYZ")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 1
        assert matches[0].start == 0

    def test_match_at_sequence_end(self):
        """Match at end of sequence."""
        elements = ["PEPTIDE"]
        indices = {"P1": build_protein_index("P1", "XYZPEPTIDE")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 1
        assert matches[0].end == 10  # len("XYZPEPTIDE")

    def test_match_bag_at_start(self):
        """Bag at N-terminus."""
        elements = [Counter("AB"), "PEPTIDE"]
        indices = {"P1": build_protein_index("P1", "BAPEPTIDEXYZ")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
        assert len(matches) == 1
        assert matches[0].start == 0

    def test_match_bag_at_end(self):
        """Bag at C-terminus."""
        elements = ["PEPTIDE", Counter("XY")]
        indices = {"P1": build_protein_index("P1", "ABCPEPTIDEYX")}
        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))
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
        indices = {"P1": build_protein_index("P1", "XYZACBDEFXYZ")}

        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))

        assert len(matches) == 1
        assert matches[0].protein_id == "P1"
        assert matches[0].start == 3  # "ACBDEF" starts at position 3
        assert matches[0].end == 9

    def test_match_pattern_spaced_primary_at_end(self):
        """Primary anchor at pattern end."""
        # Pattern: ABC[DE]F -> anchor ABC (3) at start, F (1) at end
        elements = ["ABC", Counter("DE"), "F"]
        indices = {"P1": build_protein_index("P1", "XYZABCEDFXYZ")}

        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))

        assert len(matches) == 1
        assert matches[0].matched_substring == "ABCEDF"

    def test_match_pattern_spaced_multiple_secondary(self):
        """Multiple secondary anchors verified at expected offsets."""
        # Pattern: AB[C]DE[F]GHI -> primary=GHI, secondary=AB,DE
        elements = ["AB", Counter("C"), "DE", Counter("F"), "GHI"]
        indices = {"P1": build_protein_index("P1", "XYZABCDEFGHIXYZ")}

        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))

        assert len(matches) == 1
        assert matches[0].matched_substring == "ABCDEFGHI"

    def test_match_pattern_spaced_no_match_secondary_mismatch(self):
        """No match when secondary anchor at wrong position."""
        # Pattern: AB[C]DEF -> expects AB at start, DEF 3 positions later
        elements = ["AB", Counter("C"), "DEF"]
        # Protein has AB...DEF but with wrong spacing
        indices = {"P1": build_protein_index("P1", "XYZABXXDEFXYZ")}

        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))

        # No match: AB at 3, DEF at 7 (offset 4, not 3)
        assert len(matches) == 0

    def test_match_pattern_spaced_bag_mismatch(self):
        """No match when bag composition doesn't match."""
        # Pattern: A[BC]DEF -> expects bag with B,C
        elements = ["A", Counter("BC"), "DEF"]
        # Protein has A-XX-DEF where XX != BC
        indices = {"P1": build_protein_index("P1", "XYZAXXDEFXYZ")}

        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))

        assert len(matches) == 0

    def test_match_pattern_spaced_multiple_matches(self):
        """Multiple matches in same protein."""
        # Pattern: A[B]CDE -> primary=CDE (3), secondary=A
        elements = ["A", Counter("B"), "CDE"]
        indices = {"P1": build_protein_index("P1", "ABCDEXXABCDEXX")}

        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))

        assert len(matches) == 2

    def test_match_pattern_still_skips_max_anchor_2(self):
        """Pattern with max anchor 2 is still skipped."""
        # Pattern: A[BC]D[EF]GH -> max anchor = 2, total = 4
        elements = ["A", Counter("BC"), "D", Counter("EF"), "GH"]
        indices = {"P1": build_protein_index("P1", "ACBDFEGH")}

        matches = match_pattern(elements, indices, _get_anchor_occurrences(elements, indices))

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

    def test_build_fasta_index(self, tmp_path):
        """Test building FASTA index."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nACDEF\n>P2\nGHIKL\n")
        fasta = parse_fasta(fasta_path)

        indices = build_fasta_index(fasta, normalizer=str)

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
        fasta = parse_fasta(fasta_path)

        # No normalization (str identity) - keeps L
        indices = build_fasta_index(fasta, normalizer=str)
        assert indices["P1"].sequence == "PEPTLDE"

        # With I/L normalizer - L becomes I (this is the default)
        indices = build_fasta_index(fasta, normalizer=normalize_il)
        assert indices["P1"].sequence == "PEPTIDE"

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


class TestMassEquivalenceExpansion:
    """Test mass-equivalent pattern expansion."""

    def test_expansion_uses_normalized_dynamic_swap_table(self, monkeypatch):
        """Configured directed swaps drive both expansion shapes after I/L normalization."""
        with monkeypatch.context() as patch:
            patch.setattr(mass_equivalent, "build_swap_table", lambda: [("A", "IL"), ("IL", "A"), ("BC", "DE")])
            anchor_bag_matcher._mass_equivalence_mappings.cache_clear()
            try:
                expanded = expand_pattern_variants("PAK", parse_pattern("PAK"))
                collapsed = expand_pattern_variants("P[IL]K", parse_pattern("P[IL]K"))
            finally:
                anchor_bag_matcher._mass_equivalence_mappings.cache_clear()

        assert [variant.elements for variant in expanded if variant.expansion_type == "anchor_expanded"] == [
            ("P", Counter("II"), "K")
        ]
        assert [variant.elements for variant in collapsed if variant.expansion_type == "bag_collapsed"] == [("PAK",)]

    # --- Unit tests for expand_pattern_variants ---

    def test_expand_original_always_included(self):
        """Original pattern is always in variants."""
        elements = parse_pattern("PEPTIDE")
        variants = expand_pattern_variants("PEPTIDE", elements)

        assert any(v.expansion_type == "original" for v in variants)

    def test_expand_no_expandable_positions(self):
        """Pattern without N/Q/[GG]/[AG] returns only original."""
        elements = parse_pattern("PEPTIDE")  # No N or Q
        variants = expand_pattern_variants("PEPTIDE", elements)

        assert len(variants) == 1

    def test_expand_bag_collapse_gg_to_n(self):
        """Bag [GG] collapses to anchor N."""
        elements = parse_pattern("PE[GG]TIDE")
        variants = expand_pattern_variants("PE[GG]TIDE", elements)

        collapsed = [v for v in variants if v.expansion_type == "bag_collapsed"]
        assert len(collapsed) == 1
        assert collapsed[0].elements == ("PENTIDE",)  # Merged anchor

    def test_expand_bag_collapse_ag_to_q(self):
        """Bag [AG] collapses to anchor Q."""
        elements = parse_pattern("PE[AG]TIDE")
        variants = expand_pattern_variants("PE[AG]TIDE", elements)

        collapsed = [v for v in variants if v.expansion_type == "bag_collapsed"]
        assert len(collapsed) == 1
        assert collapsed[0].elements == ("PEQTIDE",)

    def test_expand_bag_ga_same_as_ag(self):
        """[GA] is same as [AG] (bags are unordered)."""
        elements = parse_pattern("[GA]TIDE")
        variants = expand_pattern_variants("[GA]TIDE", elements)

        collapsed = [v for v in variants if v.expansion_type == "bag_collapsed"]
        assert len(collapsed) == 1
        assert collapsed[0].elements == ("QTIDE",)

    def test_expand_anchor_n_to_bag_gg(self):
        """Anchor N expands to bag [GG]."""
        elements = parse_pattern("PENTIDE")
        variants = expand_pattern_variants("PENTIDE", elements)

        expanded = [v for v in variants if v.expansion_type == "anchor_expanded"]
        assert len(expanded) == 1
        # PENTIDE -> PE + [GG] + TIDE
        assert expanded[0].elements == ("PE", Counter("GG"), "TIDE")

    def test_expand_anchor_q_to_bag_ag(self):
        """Anchor Q expands to bag [AG]."""
        elements = parse_pattern("PEQTIDE")
        variants = expand_pattern_variants("PEQTIDE", elements)

        expanded = [v for v in variants if v.expansion_type == "anchor_expanded"]
        assert len(expanded) == 1
        assert expanded[0].elements == ("PE", Counter("AG"), "TIDE")

    def test_expand_n_at_start_of_anchor(self):
        """N at position 0 of anchor."""
        elements = parse_pattern("NPTIDE")
        variants = expand_pattern_variants("NPTIDE", elements)

        expanded = [v for v in variants if v.expansion_type == "anchor_expanded"]
        assert len(expanded) == 1
        # Should become [GG] + PTIDE
        assert expanded[0].elements == (Counter("GG"), "PTIDE")

    def test_expand_n_at_end_of_anchor(self):
        """N at last position of anchor."""
        elements = parse_pattern("PEPTIDEN")
        variants = expand_pattern_variants("PEPTIDEN", elements)

        expanded = [v for v in variants if v.expansion_type == "anchor_expanded"]
        assert len(expanded) == 1
        # Should become PEPTIDE + [GG]
        assert expanded[0].elements == ("PEPTIDE", Counter("GG"))

    def test_expand_multiple_n_positions(self):
        """Multiple N positions each generate a variant."""
        elements = parse_pattern("NENTIDE")  # Two N's
        variants = expand_pattern_variants("NENTIDE", elements)

        expanded = [v for v in variants if v.expansion_type == "anchor_expanded"]
        assert len(expanded) == 2  # One variant per N position

    def test_expand_bag_not_matching_equivalence(self):
        """Bag that doesn't match any equivalence is not collapsed."""
        elements = parse_pattern("[ABC]PEPTIDE")  # ABC != GG or AG
        variants = expand_pattern_variants("[ABC]PEPTIDE", elements)

        # Only original variant
        assert len(variants) == 1

    def test_expand_preserves_il_normalization(self):
        """I/L normalization from parse_pattern is preserved through expansion."""
        elements = parse_pattern("PENLTIDE", normalizer=normalize_il)  # L->I
        variants = expand_pattern_variants("PENLTIDE", elements)

        # All anchors should have L->I normalization (from parse_pattern)
        for v in variants:
            for elem in v.elements:
                if isinstance(elem, str):
                    assert "L" not in elem

    # --- Integration tests with anchor_bag_search ---

    def test_search_finds_gg_when_pattern_has_n(self, tmp_path):
        """Pattern with N finds protein with GG."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZPEGGTIDEXYZ\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["PENTIDE"]
        _not_found, p2prot, _ = anchor_bag_search(patterns, fasta, expand_mass_equivalents=True)

        assert "PENTIDE" in p2prot
        assert p2prot["PENTIDE"] == {"P1"}

    def test_search_finds_n_when_pattern_has_gg_bag(self, tmp_path):
        """Pattern with [GG] bag finds protein with N."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZPENTIDEXYZ\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["PE[GG]TIDE"]
        _not_found, p2prot, _ = anchor_bag_search(patterns, fasta, expand_mass_equivalents=True)

        assert "PE[GG]TIDE" in p2prot
        assert p2prot["PE[GG]TIDE"] == {"P1"}

    def test_search_finds_ag_when_pattern_has_q(self, tmp_path):
        """Pattern with Q finds protein with AG."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZPEAGTIDEXYZ\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["PEQTIDE"]
        _not_found, p2prot, _ = anchor_bag_search(patterns, fasta, expand_mass_equivalents=True)

        assert "PEQTIDE" in p2prot

    def test_search_finds_q_when_pattern_has_ag_bag(self, tmp_path):
        """Pattern with [AG] bag finds protein with Q."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZPEQTIDEXYZ\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["PE[AG]TIDE"]
        _not_found, p2prot, _ = anchor_bag_search(patterns, fasta, expand_mass_equivalents=True)

        assert "PE[AG]TIDE" in p2prot

    def test_search_expansion_disabled_by_default(self, tmp_path):
        """Mass equivalence expansion is disabled by default."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZPEGGTIDEXYZ\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["PENTIDE"]
        not_found, _p2prot, _ = anchor_bag_search(patterns, fasta)

        # Should NOT find because expansion is disabled
        assert "PENTIDE" in not_found

    def test_search_finds_both_exact_and_equivalent(self, tmp_path):
        """Pattern matches both exact and mass-equivalent proteins."""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(">P1\nXYZPENTIDEXYZ\n>P2\nXYZPEGGTIDEXYZ\n")
        fasta = parse_fasta(fasta_path)

        patterns = ["PENTIDE"]
        _not_found, p2prot, _ = anchor_bag_search(patterns, fasta, expand_mass_equivalents=True)

        assert "PENTIDE" in p2prot
        assert p2prot["PENTIDE"] == {"P1", "P2"}

    def test_search_expansion_with_il_normalization(self, tmp_path):
        """Mass equivalence works together with I/L normalization."""
        fasta_path = tmp_path / "test.fasta"
        # Protein has I and GG
        fasta_path.write_text(">P1\nXYZPEGGTIDEXYZ\n")
        fasta = parse_fasta(fasta_path)

        # Pattern has L and N (both should be normalized/expanded)
        patterns = ["PENTLDE"]  # L->I, N->[GG]
        _not_found, p2prot, _ = anchor_bag_search(
            patterns,
            fasta,
            normalizer=normalize_il,
            expand_mass_equivalents=True,
        )

        assert "PENTLDE" in p2prot
