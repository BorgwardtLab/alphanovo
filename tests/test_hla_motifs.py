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


def test_mirror_ceiling_folds_il_before_the_visible_glyph_cutoff() -> None:
    residues = [residue for residue in motifs.AMINO_ACIDS if residue not in "IL"]
    sequences = ["I" * 9] * 27 + ["L" * 9] * 27 + [residue * 9 for residue in residues for _ in range(7)]
    frequencies = np.array([27, 27, *([7] * len(residues))]) / len(sequences)
    unfurled_information = np.log2(20) + np.sum(frequencies * np.log2(frequencies))
    assert 27 / len(sequences) * unfurled_information < logo.MIN_LETTER_HEIGHT_BITS
    heights, _, _ = logo._aligned_sequences_to_heights(sequences, 9)
    assert heights["L"].eq(0).all()
    assert heights["I"].gt(logo.MIN_LETTER_HEIGHT_BITS).all()
    ordinary = logo.shared_mirror_ylim([(sequences, sequences)])
    displayed = logo.shared_mirror_ylim([(sequences, sequences)], isoleucine_as_leucine=True)
    assert ordinary == displayed
    assert displayed == pytest.approx(heights["I"].max())
