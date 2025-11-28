#!/usr/bin/env python3
"""Test script for anchor-bag representation.

Verifies the anchor-bag computation against the Monodelphis inference outputs.
"""

# Add project root to path for imports
import sys
from pathlib import Path

import numpy as np
from alphabase.spectral_library.flat import SpecLibFlat

sys.path.insert(0, str(Path(__file__).parent.parent))

from alphanovo.utils.anchor_bag import (
    AnchorBagSequence,
    build_anchor_bag,
    compute_anchor_bag_for_library,
    resolved_mask_from_bonds,
    summarize_anchor_bag_stats,
)


def format_sequence_with_bonds(sequence: str, bond_coverage: np.ndarray) -> str:
    """Format sequence and bond coverage in human-readable form.

    Example output:
        K - A - P - V - T - P - F
          1   1   0   0   1   1
    """
    # Top line: sequence with dashes
    seq_line = " - ".join(sequence)

    # Bottom line: bond observations (centered under dashes)
    bond_line = "  " + "   ".join(str(int(b)) for b in bond_coverage)

    return f"{seq_line}\n{bond_line}"


def format_resolved_mask(sequence: str, resolved_mask: np.ndarray) -> str:
    """Format resolved mask showing which residues are resolved.

    Example output:
        K - A - P - V - T - P - F
        ✓   ✓   ·   ·   ·   ✓   ✓
    """
    seq_line = " - ".join(sequence)
    mask_line = "   ".join("✓" if r else "·" for r in resolved_mask)
    return f"{seq_line}\n{mask_line}"


def test_case(
    name: str,
    sequence: str,
    bond_coverage: list[int],
    expected_resolved: list[int],
    expected_string: str,
) -> bool:
    """Run a single test case with human-readable output."""
    print(f"\n{name}")
    print("-" * 50)

    bond_arr = np.array(bond_coverage, dtype=bool)
    expected_arr = np.array(expected_resolved, dtype=bool)

    # Show input
    print(format_sequence_with_bonds(sequence, bond_arr))

    # Compute resolved mask
    resolved = resolved_mask_from_bonds(bond_arr)

    # Show resolved
    print()
    print(format_resolved_mask(sequence, resolved))

    # Build anchor-bag (pass bond_coverage to respect observed bonds as bag boundaries)
    elements = build_anchor_bag(sequence, resolved, bond_arr)
    abs_seq = AnchorBagSequence(
        elements=elements,
        original_sequence=sequence,
        bond_coverage=bond_arr,
        resolved_mask=resolved,
    )

    print(f"\nResult: {abs_seq.to_string()}")
    print(f"Resolution: {abs_seq.n_resolved}/{len(sequence)} ({abs_seq.resolution_ratio:.0%})")

    # Verify
    if not np.array_equal(resolved, expected_arr):
        print("✗ FAILED: resolved mask mismatch")
        print(f"  Expected: {expected_arr.astype(int).tolist()}")
        print(f"  Got:      {resolved.astype(int).tolist()}")
        return False

    if abs_seq.to_string() != expected_string:
        print("✗ FAILED: string mismatch")
        print(f"  Expected: {expected_string}")
        print(f"  Got:      {abs_seq.to_string()}")
        return False

    print("✓ PASSED")
    return True


def run_tests() -> bool:
    """Run all test cases."""
    print("=" * 60)
    print("ANCHOR-BAG REPRESENTATION TESTS")
    print("=" * 60)
    print("\nLegend:")
    print("  Top line:    Sequence with bonds between residues")
    print("  Second line: 1 = bond observed, 0 = bond not observed")
    print("  ✓ = resolved residue, · = unresolved residue")
    print()
    print("A residue is resolved only if BOTH adjacent bonds are observed.")
    print("Exception: N-terminus needs only right bond, C-terminus needs only left bond.")

    all_passed = True

    # Test 1: Original example from docs
    all_passed &= test_case(
        name="Test 1: PEPTIDE with b1,b2,y1,y2",
        sequence="PEPTIDE",
        bond_coverage=[1, 1, 0, 0, 1, 1],
        expected_resolved=[1, 1, 0, 0, 0, 1, 1],
        expected_string="PE[IPT]DE",
    )

    # Test 2: Another example
    all_passed &= test_case(
        name="Test 2: SREHPWL with partial coverage",
        sequence="SREHPWL",
        bond_coverage=[0, 0, 0, 1, 1, 1],
        expected_resolved=[0, 0, 0, 0, 1, 1, 1],
        expected_string="[EHRS]PWL",
    )

    # Test 3: Full coverage
    all_passed &= test_case(
        name="Test 3: Full coverage (all bonds observed)",
        sequence="ACDEF",
        bond_coverage=[1, 1, 1, 1],
        expected_resolved=[1, 1, 1, 1, 1],
        expected_string="ACDEF",
    )

    # Test 4: No coverage
    all_passed &= test_case(
        name="Test 4: No coverage (no bonds observed)",
        sequence="ACDEF",
        bond_coverage=[0, 0, 0, 0],
        expected_resolved=[0, 0, 0, 0, 0],
        expected_string="[ACDEF]",
    )

    # Test 5: Only middle bond - splits unresolved region into two bags
    all_passed &= test_case(
        name="Test 5: Only middle bond observed",
        sequence="ABCD",
        bond_coverage=[0, 1, 0],
        expected_resolved=[0, 0, 0, 0],
        expected_string="[AB][CD]",
    )

    # Test 6: Terminal bonds only
    all_passed &= test_case(
        name="Test 6: Only terminal bonds observed",
        sequence="ABCD",
        bond_coverage=[1, 0, 1],
        expected_resolved=[1, 0, 0, 1],
        expected_string="A[BC]D",
    )

    # Test 7: Alternating bonds - observed bond 2 (C|D) splits the unresolved region
    all_passed &= test_case(
        name="Test 7: Alternating bonds (1,0,1,0,1)",
        sequence="ABCDEF",
        bond_coverage=[1, 0, 1, 0, 1],
        expected_resolved=[1, 0, 0, 0, 0, 1],
        expected_string="A[BC][DE]F",
    )

    # Test 8: Gap in the middle
    all_passed &= test_case(
        name="Test 8: Gap in middle",
        sequence="KAPVTPF",
        bond_coverage=[1, 1, 0, 0, 1, 1],
        expected_resolved=[1, 1, 0, 0, 0, 1, 1],
        expected_string="KA[PTV]PF",  # bag sorted alphabetically
    )

    # Test 9: Multiple gaps
    # Bonds: A|B B|C C|D D|E E|F F|G G|H H|I
    #         1   0   0   1   1   0   0   1
    # D needs bonds 2,3 (0,1) → unresolved
    # E needs bonds 3,4 (1,1) → resolved
    all_passed &= test_case(
        name="Test 9: Multiple gaps",
        sequence="ABCDEFGHI",
        bond_coverage=[1, 0, 0, 1, 1, 0, 0, 1],
        expected_resolved=[1, 0, 0, 0, 1, 0, 0, 0, 1],
        expected_string="A[BCD]E[FGH]I",
    )

    # Test 10: Two residues with bond
    all_passed &= test_case(
        name="Test 10: Two residues with bond",
        sequence="AB",
        bond_coverage=[1],
        expected_resolved=[1, 1],
        expected_string="AB",
    )

    # Test 11: Two residues without bond
    all_passed &= test_case(
        name="Test 11: Two residues without bond",
        sequence="AB",
        bond_coverage=[0],
        expected_resolved=[0, 0],
        expected_string="[AB]",
    )

    # Test 12: Single residue
    all_passed &= test_case(
        name="Test 12: Single residue (always resolved)",
        sequence="A",
        bond_coverage=[],
        expected_resolved=[1],
        expected_string="A",
    )

    # Test 13: From the docs - KQWGWT
    all_passed &= test_case(
        name="Test 13: KQWGWT with b1,b2,y1,y2",
        sequence="KQWGWT",
        bond_coverage=[1, 1, 0, 1, 1],
        expected_resolved=[1, 1, 0, 0, 1, 1],
        expected_string="KQ[GW]WT",
    )

    # Test 14: Multiple identical AAs in bag
    all_passed &= test_case(
        name="Test 14: Multiple identical AAs in bag (ALLGLLK)",
        sequence="ALLGLLK",
        bond_coverage=[1, 0, 0, 0, 0, 1],
        expected_resolved=[1, 0, 0, 0, 0, 0, 1],
        expected_string="A[GLLLL]K",  # 4 L's and 1 G, sorted
    )

    # Test 15: Multiple identical AAs split by observed bond
    all_passed &= test_case(
        name="Test 15: Identical AAs split by bond (PLLPLLR)",
        sequence="PLLPLLR",
        bond_coverage=[0, 0, 1, 0, 0, 1],
        expected_resolved=[0, 0, 0, 0, 0, 0, 1],
        expected_string="[LLP][LLP]R",  # bond 2 splits the L's
    )

    # Test 16: All same AA in bag
    all_passed &= test_case(
        name="Test 16: All same AA in bag (KLLLLLR)",
        sequence="KLLLLLR",
        bond_coverage=[1, 0, 0, 0, 0, 1],
        expected_resolved=[1, 0, 0, 0, 0, 0, 1],
        expected_string="K[LLLLL]R",
    )

    print("\n" + "=" * 60)
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    print("=" * 60)

    return all_passed


def test_with_monodelphis_hdf() -> None:
    """Test against real inference outputs from Monodelphis."""
    print("\n" + "=" * 60)
    print("MONODELPHIS HDF INFERENCE OUTPUTS")
    print("=" * 60)

    hdf_path = Path("outputs_monodelphis/1beams/Monodelphis_domestica.hdf")
    if not hdf_path.exists():
        print(f"\n⚠ HDF file not found: {hdf_path}")
        print("  Skipping real data test. Run inference first per docs/inference_speclib_checks.md")
        return

    # Load the enriched speclib
    speclib = SpecLibFlat()
    speclib.load_hdf(str(hdf_path))

    print(f"\nLoaded {len(speclib.precursor_df)} precursors")

    # Compute anchor-bag for all precursors
    anchor_bags = compute_anchor_bag_for_library(speclib, use_dense=True)

    # Summary statistics
    stats = summarize_anchor_bag_stats(anchor_bags)
    print("\nSummary Statistics:")
    print(f"  Total sequences:      {stats['n_sequences']}")
    print(f"  Mean resolution:      {stats['resolution_ratio_mean']:.1%}")
    print(f"  Median resolution:    {stats['resolution_ratio_median']:.1%}")
    print(
        f"  Fully resolved:       {stats['fully_resolved_count']} ({stats['fully_resolved_count'] / stats['n_sequences']:.1%})"
    )
    print(
        f"  Fully unresolved:     {stats['fully_unresolved_count']} ({stats['fully_unresolved_count'] / stats['n_sequences']:.1%})"
    )
    print(f"  Mean bags/sequence:   {stats['n_bags_mean']:.2f}")
    print(f"  Max bags in one seq:  {stats['n_bags_max']}")

    # Show some examples with the human-readable format
    print("\n" + "-" * 60)
    print("Example sequences from real data:")
    print("-" * 60)

    # Pick a few interesting examples
    examples = []
    for i, ab in enumerate(anchor_bags):
        if ab.n_bags == 0 and len(examples) < 2:  # Fully resolved
            examples.append((i, ab, "fully resolved"))
        elif ab.n_bags == 1 and 0.4 < ab.resolution_ratio < 0.8 and len(examples) < 4:
            examples.append((i, ab, "one bag"))
        elif ab.n_bags >= 2 and len(examples) < 6:
            examples.append((i, ab, "multiple bags"))

    for idx, ab, desc in examples[:6]:
        print(f"\n[{idx}] {desc}:")
        print(format_sequence_with_bonds(ab.original_sequence, ab.bond_coverage))
        print()
        print(format_resolved_mask(ab.original_sequence, ab.resolved_mask))
        print(f"\nResult: {ab.to_string()}")
        print(f"Resolution: {ab.n_resolved}/{len(ab.original_sequence)} ({ab.resolution_ratio:.0%})")

    # Verify correlation with alphabase
    if "sequence_coverage" in speclib.precursor_df.columns:
        ab_coverages = [ab.bond_coverage_ratio for ab in anchor_bags]
        seq_coverages = speclib.precursor_df["sequence_coverage"].values
        correlation = np.corrcoef(ab_coverages, seq_coverages)[0, 1]
        print(f"\n✓ Correlation with alphabase sequence_coverage: {correlation:.4f}")


if __name__ == "__main__":
    all_passed = run_tests()
    test_with_monodelphis_hdf()
