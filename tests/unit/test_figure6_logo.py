"""Library-normalized logos."""

import numpy as np
import pandas as pd
import pytest

from experiments.dark_immunopeptidome import logo
from experiments.dark_immunopeptidome.data import AMINO_ACIDS


def test_pooled_background_merges_il_before_counting():
    background = logo.pooled_background(["ILL", "AA"])
    assert background["I"] == 0
    assert background["L"] == 0.6
    assert background["A"] == 0.4
    assert background.sum() == pytest.approx(1)


def test_hobohm_clusters_are_greedy_not_transitive_and_order_is_preserved():
    peptides = ["AAAAAAAAAA", "AAAAAAACCC", "AAAACCCCCC"]
    weights = logo.hobohm1_weights(peptides)
    assert weights.peptide.tolist() == peptides
    assert weights.cluster.tolist() == [0, 0, 1]
    assert weights.weight.tolist() == [0.5, 0.5, 1]
    boundary = logo.hobohm1_weights(["A" * 100, "A" * 63 + "C" * 37])
    assert boundary.cluster.tolist() == [0, 1]


def test_signed_kl_uses_weighted_frequencies_with_zero_pseudocounts():
    background = pd.Series(0.0, index=AMINO_ACIDS)
    background.loc[["A", "C", "D"]] = [0.2, 0.7, 0.1]
    weights, frequencies, heights = logo.logo_values(["A", "A", "C"], background)
    assert weights.weight.tolist() == [0.5, 0.5, 1]
    assert frequencies.loc[1, "A"] == 0.5
    divergence = 0.5 * np.log2(0.5 / 0.2) + 0.5 * np.log2(0.5 / 0.7)
    assert heights.loc[1, "A"] == pytest.approx(divergence * 0.5)
    assert heights.loc[1, "C"] == pytest.approx(-divergence * 0.5)
    assert heights.loc[1, "D"] == 0
    assert np.isfinite(heights.to_numpy()).all()
    assert heights.abs().sum(axis=1).item() == pytest.approx(divergence)


def test_il_merge_precedes_hobohm_weighting_and_retains_assay_sequences():
    peptides = ["IIIAA", "LLLAA", "CCCAA"]
    weights, frequencies, heights = logo.logo_values(peptides, logo.pooled_background(peptides))
    assert weights.assay_peptide.tolist() == peptides
    assert weights.peptide.tolist() == ["LLLAA", "LLLAA", "CCCAA"]
    assert weights.cluster.tolist() == [0, 0, 1]
    assert weights.weight.tolist() == [0.5, 0.5, 1]
    assert frequencies.loc[1, "L"] == 0.5
    assert frequencies["I"].eq(0).all()
    assert heights["I"].eq(0).all()
    assert np.isfinite(heights.to_numpy()).all()
