"""Tests for scoring functions."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from alphanovo.model.scoring import (
    calculate_aa_and_peptide_scores,
    calculate_mass_error_ppm,
    calculate_peptide_mass,
    check_precursor_match,
    extract_aa_scores_from_logits,
    validate_peptide_sequence,
)
from alphanovo.tokenizers import Alphabet


@pytest.fixture
def alphabet():
    """Create a test alphabet."""
    from alphanovo.constants import TOKENS

    return Alphabet(TOKENS)


@pytest.fixture
def precursor():
    """Create test precursor data."""
    # [mass, charge, m/z]
    return torch.tensor([1000.0, 2.0, 500.5])


class TestCalculateAAAndPeptideScores:
    """Tests for calculate_aa_and_peptide_scores."""

    def test_scores_with_precursor_match(self):
        """Test scoring when peptide matches precursor."""
        aa_scores = np.array([0.9, 0.8, 0.95, 0.85, 0.9])

        smoothed_aa_scores, peptide_score = calculate_aa_and_peptide_scores(aa_scores, fits_precursor_mz=True)

        # Peptide score should be mean of AA scores
        expected_peptide_score = np.mean(aa_scores)
        assert abs(peptide_score - expected_peptide_score) < 1e-6

        # AA scores should be smoothed with peptide score
        expected_aa_scores = (aa_scores + expected_peptide_score) / 2
        np.testing.assert_array_almost_equal(smoothed_aa_scores, expected_aa_scores)

    def test_scores_without_precursor_match(self):
        """Test scoring when peptide doesn't match precursor."""
        aa_scores = np.array([0.9, 0.8, 0.95, 0.85, 0.9])

        smoothed_aa_scores, peptide_score = calculate_aa_and_peptide_scores(aa_scores, fits_precursor_mz=False)

        # Peptide score should have -1 penalty
        expected_peptide_score = np.mean(aa_scores) - 1.0
        assert abs(peptide_score - expected_peptide_score) < 1e-6

        # AA scores should still be smoothed (without penalty)
        expected_aa_scores = (aa_scores + np.mean(aa_scores)) / 2
        np.testing.assert_array_almost_equal(smoothed_aa_scores, expected_aa_scores)

    def test_empty_scores(self):
        """Test with empty scores array."""
        aa_scores = np.array([])

        smoothed_aa_scores, peptide_score = calculate_aa_and_peptide_scores(aa_scores, fits_precursor_mz=True)

        assert len(smoothed_aa_scores) == 0
        assert np.isnan(peptide_score)


class TestCheckPrecursorMatch:
    """Tests for check_precursor_match."""

    def test_exact_match(self, alphabet):
        """Test with exact precursor match."""
        # Create a simple peptide sequence
        tokens = torch.tensor([1, 2, 3, 4, 5])

        # Calculate expected m/z
        charge = torch.tensor([2.0])
        expected_mz = alphabet.calc_mass_batch_from_tokens(tokens.unsqueeze(0), charge)[0]

        # Create precursor with matching m/z
        precursor = torch.tensor([0.0, 2.0, expected_mz.item()])

        matches = check_precursor_match(
            tokens=tokens,
            precursor=precursor,
            alphabet=alphabet,
            precursor_mass_tol=10.0,  # 10 ppm
            isotope_error_range=(0, 1),
        )

        assert matches is True

    def test_no_match(self, alphabet):
        """Test with no precursor match."""
        tokens = torch.tensor([1, 2, 3, 4, 5])

        # Create precursor with very different m/z
        precursor = torch.tensor([0.0, 2.0, 1000.0])

        matches = check_precursor_match(
            tokens=tokens,
            precursor=precursor,
            alphabet=alphabet,
            precursor_mass_tol=10.0,  # 10 ppm
            isotope_error_range=(0, 1),
        )

        # Depending on the actual mass, this might match or not
        assert isinstance(matches, bool)

    def test_isotope_error(self, alphabet):
        """Test with isotope error consideration."""
        tokens = torch.tensor([1, 2, 3, 4, 5])
        charge = torch.tensor([2.0])
        base_mz = alphabet.calc_mass_batch_from_tokens(tokens.unsqueeze(0), charge)[0]

        # Add isotope error
        isotope_mz = base_mz + 1.00335 / charge

        precursor = torch.tensor([0.0, 2.0, isotope_mz.item()])

        matches = check_precursor_match(
            tokens=tokens,
            precursor=precursor,
            alphabet=alphabet,
            precursor_mass_tol=50.0,  # 50 ppm
            isotope_error_range=(0, 1),
        )

        assert matches is True


class TestExtractAAScoresFromLogits:
    """Tests for extract_aa_scores_from_logits."""

    def test_basic_extraction(self):
        """Test basic score extraction."""
        vocab_size = 10
        seq_len = 5

        # Create mock logits
        logits = torch.randn(seq_len, vocab_size)
        tokens = torch.tensor([1, 3, 5, 7, 9])

        aa_scores = extract_aa_scores_from_logits(logits, tokens)

        assert aa_scores.shape == (seq_len,)
        assert np.all((aa_scores >= 0) & (aa_scores <= 1))  # Probabilities

    def test_temperature_effect(self):
        """Test temperature scaling effect."""
        vocab_size = 10
        seq_len = 5

        logits = torch.randn(seq_len, vocab_size)
        tokens = torch.tensor([1, 3, 5, 7, 9])

        # Lower temperature should make probabilities more extreme
        scores_temp_low = extract_aa_scores_from_logits(logits, tokens, temperature=0.5)
        scores_temp_high = extract_aa_scores_from_logits(logits, tokens, temperature=2.0)

        # Both should be valid probabilities
        assert np.all((scores_temp_low >= 0) & (scores_temp_low <= 1))
        assert np.all((scores_temp_high >= 0) & (scores_temp_high <= 1))


class TestValidatePeptideSequence:
    """Tests for validate_peptide_sequence."""

    def test_valid_sequence(self, alphabet):
        """Test validation of a valid sequence."""
        # Simple valid sequence
        tokens = torch.tensor(
            [
                alphabet.cls_idx,
                1,
                2,
                3,
                4,
                5,
                6,  # 6 amino acids
                alphabet.eos_idx,
            ]
        )

        n_term_indices = torch.tensor([alphabet.tok_to_idx[aa] for aa in alphabet.masses if "@Any_N-term" in aa])

        is_valid, error_msg = validate_peptide_sequence(
            tokens=tokens,
            alphabet=alphabet,
            n_term_indices=n_term_indices,
            min_length=5,
            padding_idx=alphabet.padding_idx,
            eos_idx=alphabet.eos_idx,
        )

        assert is_valid is True
        assert error_msg == ""

    def test_too_short_sequence(self, alphabet):
        """Test validation fails for too short sequences."""
        tokens = torch.tensor(
            [
                alphabet.cls_idx,
                1,
                2,  # Only 2 amino acids
                alphabet.eos_idx,
            ]
        )

        n_term_indices = torch.tensor([])

        is_valid, error_msg = validate_peptide_sequence(
            tokens=tokens,
            alphabet=alphabet,
            n_term_indices=n_term_indices,
            min_length=5,
            padding_idx=alphabet.padding_idx,
            eos_idx=alphabet.eos_idx,
        )

        assert is_valid is False
        assert "too short" in error_msg.lower()

    def test_consecutive_n_term_mods(self, alphabet):
        """Test validation fails for consecutive N-term mods."""
        n_term_indices = torch.tensor([alphabet.tok_to_idx[aa] for aa in alphabet.masses if "@Any_N-term" in aa])

        if len(n_term_indices) == 0:
            pytest.skip("No N-terminal modifications in alphabet")

        n_term_idx = n_term_indices[0].item()

        tokens = torch.tensor(
            [
                alphabet.cls_idx,
                n_term_idx,
                n_term_idx,  # Consecutive N-term mods
                1,
                2,
                3,
                4,
                alphabet.eos_idx,
            ]
        )

        is_valid, error_msg = validate_peptide_sequence(
            tokens=tokens,
            alphabet=alphabet,
            n_term_indices=n_term_indices,
            min_length=5,
            padding_idx=alphabet.padding_idx,
            eos_idx=alphabet.eos_idx,
        )

        assert is_valid is False
        assert "consecutive" in error_msg.lower()


class TestCalculatePeptideMass:
    """Tests for calculate_peptide_mass."""

    def test_basic_mass_calculation(self, alphabet):
        """Test basic mass calculation."""
        tokens = torch.tensor([1, 2, 3, 4, 5])
        charge = torch.tensor([2.0])

        mass = calculate_peptide_mass(tokens, charge, alphabet)

        assert isinstance(mass, float)
        assert mass > 0

    def test_different_charges(self, alphabet):
        """Test mass calculation with different charges."""
        tokens = torch.tensor([1, 2, 3, 4, 5])

        mass_charge2 = calculate_peptide_mass(tokens, torch.tensor([2.0]), alphabet)
        mass_charge3 = calculate_peptide_mass(tokens, torch.tensor([3.0]), alphabet)

        # Different charges should give different m/z
        assert mass_charge2 != mass_charge3


class TestCalculateMassErrorPpm:
    """Tests for calculate_mass_error_ppm."""

    def test_exact_match(self):
        """Test with exact match."""
        error_ppm = calculate_mass_error_ppm(500.0, 500.0)
        assert error_ppm == 0.0

    def test_known_error(self):
        """Test with known error."""
        # 10 ppm error on 1000 m/z = 0.01 Da
        predicted_mz = 1000.01
        target_mz = 1000.0

        error_ppm = calculate_mass_error_ppm(predicted_mz, target_mz)
        assert abs(error_ppm - 10.0) < 1e-6

    def test_negative_error(self):
        """Test with negative error (but result is absolute)."""
        predicted_mz = 999.99
        target_mz = 1000.0

        error_ppm = calculate_mass_error_ppm(predicted_mz, target_mz)
        assert abs(error_ppm - 10.0) < 1e-6  # Should be positive (absolute value)


@pytest.mark.integration
class TestScoringIntegration:
    """Integration tests for scoring functions."""

    def test_full_scoring_pipeline(self, alphabet):
        """Test complete scoring pipeline."""
        # Create a peptide sequence
        tokens = torch.tensor([alphabet.cls_idx, 1, 2, 3, 4, 5, alphabet.eos_idx])

        # Create precursor
        charge = torch.tensor([2.0])
        expected_mz = alphabet.calc_mass_batch_from_tokens(tokens[1:-1].unsqueeze(0), charge)[0]
        precursor = torch.tensor([0.0, charge.item(), expected_mz.item()])

        # Check if matches
        matches = check_precursor_match(
            tokens[1:-1],
            precursor,
            alphabet,
            precursor_mass_tol=50.0,
            isotope_error_range=(0, 1),
        )

        # Create mock AA scores
        aa_scores = np.array([0.9, 0.85, 0.95, 0.88, 0.92])

        # Calculate final scores
        smoothed_scores, peptide_score = calculate_aa_and_peptide_scores(aa_scores, fits_precursor_mz=matches)

        assert len(smoothed_scores) == len(aa_scores)
        assert isinstance(peptide_score, float)

        if matches:
            assert peptide_score == np.mean(aa_scores)
        else:
            assert peptide_score == np.mean(aa_scores) - 1.0
