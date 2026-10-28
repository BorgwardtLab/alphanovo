"""Tests for I/L normalization and shared mirror-logo similarity."""

import numpy as np
import pytest

from experiments.immunopeptidomics.shared import logo, motifs

A_IDX = motifs.AA_TO_IDX["A"]
C_IDX = motifs.AA_TO_IDX["C"]
I_IDX = motifs.AA_TO_IDX["I"]
L_IDX = motifs.AA_TO_IDX["L"]


def test_merge_il_folds_l_into_i() -> None:
    matrix = np.zeros((1, 20))
    matrix[0, L_IDX] = 0.3
    matrix[0, I_IDX] = 0.1
    merged = motifs.merge_il(matrix)
    assert merged[0, L_IDX] == 0.0
    assert merged[0, I_IDX] == pytest.approx(0.4)
    assert matrix[0, L_IDX] == 0.3  # original untouched


def test_ic_weighted_similarity_preserves_leucine_mass_and_representation() -> None:
    observed = np.zeros((1, 20))
    reference = np.zeros((1, 20))
    observed[0, [A_IDX, L_IDX]] = [0.2, 0.8]
    reference[0, [A_IDX, I_IDX]] = [0.2, 0.8]
    same = motifs.ic_weighted_similarity(observed, reference)
    assert same == pytest.approx((1.0, 0.0))
    reference[0, [A_IDX, I_IDX]] = [0.8, 0.2]
    opposing = motifs.ic_weighted_similarity(observed, reference)
    assert opposing[0] < same[0]
    assert opposing[1] > 0.5


def test_jsd_is_base_two_distance_in_unit_interval() -> None:
    observed = np.zeros((1, 20))
    reference = np.zeros((1, 20))
    observed[0, A_IDX] = 1.0
    reference[0, C_IDX] = 1.0
    _, jsd = motifs.ic_weighted_similarity(observed, reference)
    assert jsd == pytest.approx(1.0)


def test_ic_weighted_similarity_position_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="position mismatch"):
        motifs.ic_weighted_similarity(np.zeros((9, 20)), np.zeros((8, 20)))


def test_mirror_information_limit_uses_the_full_residue_alphabet():
    sequences = [f"ACD{'A' * 9}EFG"]
    assert logo.shared_mirror_ylim([(sequences, sequences)]) == pytest.approx(np.log2(20))
