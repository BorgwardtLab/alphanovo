"""Tests for anchor-bag representation.

Tests the core anchor-bag computation: resolved_mask_from_bonds, build_anchor_bag,
and PartiallyResolvedSequence dataclass.
"""

from collections import Counter
from itertools import product

import numpy as np
import pytest

from alphanovo.utils.anchor_bag import (
    PartiallyResolvedSequence,
    build_anchor_bag,
    compute_anchor_bag,
    format_anchor_bag,
    resolved_mask_from_bonds,
)


class TestResolvedMaskFromBonds:
    """Test resolved_mask_from_bonds function."""

    def test_full_coverage(self):
        """All bonds observed -> all residues resolved."""
        bonds = np.array([True, True, True, True])
        result = resolved_mask_from_bonds(bonds)
        assert result.tolist() == [True, True, True, True, True]

    def test_no_coverage(self):
        """No bonds observed -> no residues resolved."""
        bonds = np.array([False, False, False, False])
        result = resolved_mask_from_bonds(bonds)
        assert result.tolist() == [False, False, False, False, False]

    def test_terminal_bonds_only(self):
        """Only terminal bonds -> only terminal residues resolved."""
        bonds = np.array([True, False, True])
        result = resolved_mask_from_bonds(bonds)
        assert result.tolist() == [True, False, False, True]

    def test_middle_bond_only(self):
        """Only middle bond -> no residues resolved (need both adjacent)."""
        bonds = np.array([False, True, False])
        result = resolved_mask_from_bonds(bonds)
        assert result.tolist() == [False, False, False, False]

    def test_alternating_bonds(self):
        """Alternating bonds 1,0,1,0,1."""
        bonds = np.array([True, False, True, False, True])
        result = resolved_mask_from_bonds(bonds)
        assert result.tolist() == [True, False, False, False, False, True]

    def test_two_residues_with_bond(self):
        """Two residues with bond -> both resolved."""
        bonds = np.array([True])
        result = resolved_mask_from_bonds(bonds)
        assert result.tolist() == [True, True]

    def test_two_residues_without_bond(self):
        """Two residues without bond -> neither resolved."""
        bonds = np.array([False])
        result = resolved_mask_from_bonds(bonds)
        assert result.tolist() == [False, False]

    def test_single_residue(self):
        """Single residue is always resolved."""
        bonds = np.array([], dtype=bool)
        result = resolved_mask_from_bonds(bonds)
        assert result.tolist() == [True]

    def test_empty_returns_empty(self):
        """Empty bonds (zero-length peptide edge case)."""
        bonds = np.array([], dtype=bool)
        result = resolved_mask_from_bonds(bonds)
        # Single AA is always resolved
        assert len(result) == 1


class TestBuildAnchorBag:
    """Test build_anchor_bag function."""

    def test_all_resolved(self):
        """All residues resolved -> list of single chars."""
        sequence = "ACDEF"
        resolved = np.array([True, True, True, True, True])
        bonds = np.array([True, True, True, True])
        result = build_anchor_bag(sequence, resolved, bonds)
        assert result == ["A", "C", "D", "E", "F"]

    def test_all_unresolved(self):
        """No residues resolved -> single bag."""
        sequence = "ACDEF"
        resolved = np.array([False, False, False, False, False])
        bonds = np.array([False, False, False, False])
        result = build_anchor_bag(sequence, resolved, bonds)
        assert result == [Counter("ACDEF")]

    def test_terminal_resolved_middle_bag(self):
        """Terminal residues resolved, middle is bag."""
        sequence = "ABCD"
        resolved = np.array([True, False, False, True])
        bonds = np.array([True, False, True])
        result = build_anchor_bag(sequence, resolved, bonds)
        assert result == ["A", Counter("BC"), "D"]

    def test_observed_bond_splits_bag(self):
        """Observed bond in unresolved region splits into two bags."""
        sequence = "ABCD"
        resolved = np.array([False, False, False, False])
        bonds = np.array([False, True, False])  # Middle bond observed
        result = build_anchor_bag(sequence, resolved, bonds)
        assert result == [Counter("AB"), Counter("CD")]

    def test_peptide_example(self):
        """PEPTIDE with bonds 0,1,4,5 -> PE[IPT]DE."""
        sequence = "PEPTIDE"
        bonds = np.array([True, True, False, False, True, True])
        resolved = resolved_mask_from_bonds(bonds)
        result = build_anchor_bag(sequence, resolved, bonds)
        assert result == ["P", "E", Counter("PTI"), "D", "E"]

    @pytest.mark.parametrize(
        ("bonds", "expected"),
        [
            (None, [Counter("A"), "B", Counter("CD")]),
            ([True, False, True], [Counter("A"), "B", Counter("C"), Counter("D")]),
        ],
    )
    def test_custom_resolved_mask(self, bonds, expected):
        resolved = np.array([False, True, False, False])
        coverage = None if bonds is None else np.array(bonds)
        assert build_anchor_bag("ABCD", resolved, coverage) == expected

    def test_length_mismatch_raises(self):
        """Sequence and mask length mismatch raises ValueError."""
        sequence = "ABCD"
        resolved = np.array([True, True, True])  # Wrong length
        with pytest.raises(ValueError, match="length"):
            build_anchor_bag(sequence, resolved)

    def test_empty_sequence(self):
        """Empty sequence returns empty list."""
        result = build_anchor_bag("", np.array([], dtype=bool))
        assert result == []


class TestPartiallyResolvedSequence:
    """Test PartiallyResolvedSequence dataclass."""

    def test_to_string_brackets(self):
        """Default bracket format for bags."""
        ab = PartiallyResolvedSequence(
            elements=["P", "E", Counter("IPT"), "D", "E"],
            original_sequence="PEPTIDE",
            bond_coverage=np.array([True, True, False, False, True, True]),
            resolved_mask=np.array([True, True, False, False, False, True, True]),
        )
        assert ab.to_string() == "PE[IPT]DE"
        ab.elements[2] = Counter("M")
        assert ab.to_string() == "PE[M]DE"

    def test_n_resolved(self):
        """Count of resolved residues."""
        ab = PartiallyResolvedSequence(
            elements=[],
            original_sequence="PEPTIDE",
            bond_coverage=np.array([True, True, False, False, True, True]),
            resolved_mask=np.array([True, True, False, False, False, True, True]),
        )
        assert ab.n_resolved == 4

    def test_n_unresolved(self):
        """Count of unresolved residues."""
        ab = PartiallyResolvedSequence(
            elements=[],
            original_sequence="PEPTIDE",
            bond_coverage=np.array([True, True, False, False, True, True]),
            resolved_mask=np.array([True, True, False, False, False, True, True]),
        )
        assert ab.n_unresolved == 3

    def test_n_bags(self):
        """Count of bag segments."""
        ab = PartiallyResolvedSequence(
            elements=["A", Counter("BCD"), "E", Counter("FG"), "H"],
            original_sequence="ABCDEFGH",
            bond_coverage=np.array([]),
            resolved_mask=np.array([]),
        )
        assert ab.n_bags == 2

    def test_resolution_ratio(self):
        """Fraction of resolved residues."""
        ab = PartiallyResolvedSequence(
            elements=[],
            original_sequence="PEPTIDE",
            bond_coverage=np.array([True, True, False, False, True, True]),
            resolved_mask=np.array([True, True, False, False, False, True, True]),
        )
        assert ab.resolution_ratio == pytest.approx(4 / 7)

    def test_resolution_ratio_empty(self):
        """Empty sequence has 0 resolution ratio."""
        ab = PartiallyResolvedSequence(
            elements=[],
            original_sequence="",
            bond_coverage=np.array([], dtype=bool),
            resolved_mask=np.array([], dtype=bool),
        )
        assert ab.resolution_ratio == 0.0

    def test_bond_coverage_ratio(self):
        """Fraction of observed bonds."""
        ab = PartiallyResolvedSequence(
            elements=[],
            original_sequence="PEPTIDE",
            bond_coverage=np.array([True, True, False, False, True, True]),
            resolved_mask=np.array([]),
        )
        assert ab.bond_coverage_ratio == pytest.approx(4 / 6)


class TestIntegration:
    """Integration tests for complete anchor-bag workflow."""

    @pytest.mark.parametrize(
        ("sequence", "bonds", "expected_resolved", "expected_string"),
        [
            # PEPTIDE with b1,b2,y1,y2
            ("PEPTIDE", [1, 1, 0, 0, 1, 1], [1, 1, 0, 0, 0, 1, 1], "PE[IPT]DE"),
            # Full coverage
            ("ACDEF", [1, 1, 1, 1], [1, 1, 1, 1, 1], "ACDEF"),
            # No coverage
            ("ACDEF", [0, 0, 0, 0], [0, 0, 0, 0, 0], "[ACDEF]"),
            # Only middle bond splits into two bags
            ("ABCD", [0, 1, 0], [0, 0, 0, 0], "[AB][CD]"),
            # Terminal bonds only
            ("ABCD", [1, 0, 1], [1, 0, 0, 1], "A[BC]D"),
            # Alternating bonds
            ("ABCDEF", [1, 0, 1, 0, 1], [1, 0, 0, 0, 0, 1], "A[BC][DE]F"),
            # Gap in middle
            ("KAPVTPF", [1, 1, 0, 0, 1, 1], [1, 1, 0, 0, 0, 1, 1], "KA[PTV]PF"),
            # Multiple gaps
            ("ABCDEFGHI", [1, 0, 0, 1, 1, 0, 0, 1], [1, 0, 0, 0, 1, 0, 0, 0, 1], "A[BCD]E[FGH]I"),
            # Two residues with bond
            ("AB", [1], [1, 1], "AB"),
            # Two residues without bond
            ("AB", [0], [0, 0], "[AB]"),
            # Multiple identical AAs in bag
            ("ALLGLLK", [1, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1], "A[GLLLL]K"),
            # Identical AAs split by observed bond
            ("PLLPLLR", [0, 0, 1, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1], "[LLP][LLP]R"),
        ],
    )
    def test_anchor_bag_cases(self, sequence, bonds, expected_resolved, expected_string):
        """Parametrized test for various anchor-bag scenarios."""
        bond_arr = np.array(bonds, dtype=bool)
        expected_arr = np.array(expected_resolved, dtype=bool)

        resolved = resolved_mask_from_bonds(bond_arr)
        assert resolved.tolist() == expected_arr.tolist()

        elements = build_anchor_bag(sequence, resolved, bond_arr)
        ab = PartiallyResolvedSequence(
            elements=elements,
            original_sequence=sequence,
            bond_coverage=bond_arr,
            resolved_mask=resolved,
        )
        assert ab.to_string() == expected_string

    def test_single_residue(self):
        """Single residue is always resolved."""
        bond_arr = np.array([], dtype=bool)
        resolved = resolved_mask_from_bonds(bond_arr)
        assert resolved.tolist() == [True]

        elements = build_anchor_bag("A", resolved, bond_arr)
        ab = PartiallyResolvedSequence(
            elements=elements,
            original_sequence="A",
            bond_coverage=bond_arr,
            resolved_mask=resolved,
        )
        assert ab.to_string() == "A"


def test_direct_bag_formatting_preserves_every_cleavage_pattern():
    sequence = "PEPTIDEK"
    for mask in product((False, True), repeat=len(sequence) - 1):
        coverage = np.array(mask)
        assert format_anchor_bag(sequence, coverage) == compute_anchor_bag(sequence, coverage).to_string()
