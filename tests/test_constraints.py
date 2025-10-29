"""Tests for custom generation constraints."""

from __future__ import annotations

import pytest
import torch
from transformers.generation import LogitsProcessorList

from alphanovo.constants import TOKENS
from alphanovo.model.constraints import (
    MinimumLengthLogitsProcessor,
    NTerminalModificationLogitsProcessor,
    PeptideStoppingCriteria,
    PrecursorMassLogitsProcessor,
)
from alphanovo.tokenizers import Alphabet


@pytest.fixture
def alphabet():
    """Create a test alphabet."""
    return Alphabet(tokens=TOKENS)


@pytest.fixture
def precursors():
    """Create test precursor data."""
    # [mass, charge, m/z]
    return torch.tensor([[1000.0, 2.0, 500.5], [1500.0, 3.0, 500.33]])


# Tests for MinimumLengthLogitsProcessor.


def test_masks_eos_before_min_length(alphabet):
    """Test that EOS is masked before minimum length."""
    processor = MinimumLengthLogitsProcessor(
        min_length=5,
        eos_token_id=alphabet.eos_idx,
        bos_token_id=alphabet.cls_idx,
    )

    # Sequence length: BOS + 3 tokens = 4 total (3 excluding BOS)
    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores[:, alphabet.eos_idx] = 5.0  # High score for EOS

    processed_scores = processor(input_ids, scores)

    # EOS should be masked (set to -inf)
    assert processed_scores[0, alphabet.eos_idx] == float("-inf")


def test_allows_eos_after_min_length(alphabet):
    """Test that EOS is allowed after minimum length."""
    processor = MinimumLengthLogitsProcessor(
        min_length=3,
        eos_token_id=alphabet.eos_idx,
        bos_token_id=alphabet.cls_idx,
    )

    # Sequence length: BOS + 5 tokens = 6 total (5 excluding BOS)
    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3, 4, 5]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores[:, alphabet.eos_idx] = 5.0

    processed_scores = processor(input_ids, scores)

    # EOS should NOT be masked
    assert processed_scores[0, alphabet.eos_idx] == 5.0


# Tests for NTerminalModificationLogitsProcessor.


def test_prevents_consecutive_n_term_mods(alphabet):
    """Test that consecutive N-terminal modifications are prevented."""
    # Get N-terminal modification indices
    n_term_indices = torch.tensor([alphabet.tok_to_idx[aa] for aa in alphabet.masses if "@Any_N-term" in aa])

    if len(n_term_indices) == 0:
        pytest.skip("No N-terminal modifications in alphabet")

    processor = NTerminalModificationLogitsProcessor(
        n_term_indices=n_term_indices,
        bos_token_id=alphabet.cls_idx,
    )

    # Sequence with N-term mod at the end
    input_ids = torch.tensor([[alphabet.cls_idx, n_term_indices[0].item()]])
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    # All N-term indices should be masked
    for idx in n_term_indices:
        assert processed_scores[0, idx] == float("-inf")


def test_allows_n_term_at_start(alphabet):
    """Test that N-terminal modifications are allowed at the start."""
    n_term_indices = torch.tensor([alphabet.tok_to_idx[aa] for aa in alphabet.masses if "@Any_N-term" in aa])

    if len(n_term_indices) == 0:
        pytest.skip("No N-terminal modifications in alphabet")

    processor = NTerminalModificationLogitsProcessor(
        n_term_indices=n_term_indices,
        bos_token_id=alphabet.cls_idx,
    )

    # Just BOS token
    input_ids = torch.tensor([[alphabet.cls_idx]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores[:, n_term_indices] = 5.0

    processed_scores = processor(input_ids, scores)

    # N-term should NOT be masked at the start
    for idx in n_term_indices:
        assert processed_scores[0, idx] == 5.0


# Tests for PrecursorMassLogitsProcessor.


def test_masks_tokens_exceeding_mass(alphabet, precursors):
    """Test that tokens exceeding precursor mass are masked."""
    aa_neg_mass = [None] + [aa for aa, mass in alphabet.masses.items() if mass < 0]

    processor = PrecursorMassLogitsProcessor(
        precursors=precursors[:1],  # Single precursor
        alphabet=alphabet,
        precursor_mass_tol=10.0,  # 10 ppm
        isotope_error_range=(0, 1),
        aa_neg_mass=aa_neg_mass,
        eos_token_id=alphabet.eos_idx,
    )

    # Create a sequence that's close to the precursor mass
    # For simplicity, we'll use a short sequence
    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2]])
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    # EOS should never be masked by this processor
    assert processed_scores[0, alphabet.eos_idx] != float("-inf")


def test_batch_processing(alphabet, precursors):
    """Test that processor works with batched inputs."""
    aa_neg_mass = [None] + [aa for aa, mass in alphabet.masses.items() if mass < 0]

    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,  # Multiple precursors
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isotope_error_range=(0, 1),
        aa_neg_mass=aa_neg_mass,
        eos_token_id=alphabet.eos_idx,
    )

    # Two sequences
    input_ids = torch.tensor(
        [
            [alphabet.cls_idx, 1, 2],
            [alphabet.cls_idx, 3, 4],
        ]
    )
    scores = torch.zeros(2, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    # Should return same shape
    assert processed_scores.shape == scores.shape


# Tests for PeptideStoppingCriteria.


def test_initialization(alphabet, precursors):
    """Test that stopping criteria can be initialized."""
    n_term_indices = torch.tensor([alphabet.tok_to_idx[aa] for aa in alphabet.masses if "@Any_N-term" in aa])

    criteria = PeptideStoppingCriteria(
        precursors=precursors,
        alphabet=alphabet,
        min_peptide_len=6,
        n_term_indices=n_term_indices,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        padding_idx=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )

    # Should not stop initially
    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3]])
    scores = torch.zeros(1, alphabet.vocab_size)

    should_stop = criteria(input_ids, scores)
    assert isinstance(should_stop, bool)


def test_has_invalid_n_term_mods(alphabet, precursors):
    """Test detection of invalid N-terminal modifications."""
    n_term_indices = torch.tensor([alphabet.tok_to_idx[aa] for aa in alphabet.masses if "@Any_N-term" in aa])

    if len(n_term_indices) == 0:
        pytest.skip("No N-terminal modifications in alphabet")

    criteria = PeptideStoppingCriteria(
        precursors=precursors[:1],
        alphabet=alphabet,
        min_peptide_len=3,
        n_term_indices=n_term_indices,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        padding_idx=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )

    # Test consecutive N-term mods
    n_term_idx = n_term_indices[0].item()
    seq = torch.tensor([alphabet.cls_idx, n_term_idx, n_term_idx, 1, 2])

    has_invalid = criteria._has_invalid_n_term_mods(seq)
    assert has_invalid is True

    # Test valid sequence
    seq_valid = torch.tensor([alphabet.cls_idx, n_term_idx, 1, 2, 3])
    has_invalid_valid = criteria._has_invalid_n_term_mods(seq_valid)
    assert has_invalid_valid is False


def test_matches_precursor_mz(alphabet):
    """Test precursor m/z matching."""
    # Create a precursor with known values
    test_precursor = torch.tensor([1000.0, 2.0, 500.5])

    n_term_indices = torch.tensor([alphabet.tok_to_idx[aa] for aa in alphabet.masses if "@Any_N-term" in aa])

    criteria = PeptideStoppingCriteria(
        precursors=test_precursor.unsqueeze(0),
        alphabet=alphabet,
        min_peptide_len=3,
        n_term_indices=n_term_indices,
        precursor_mass_tol=50.0,  # 50 ppm tolerance
        isotope_error_range=(0, 1),
        padding_idx=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )

    # Test with a simple sequence
    seq = torch.tensor([alphabet.cls_idx, 1, 2, 3])
    matches = criteria._matches_precursor_mz(seq, test_precursor)

    assert isinstance(matches, bool)


def test_joint_constraints_work_together(alphabet, precursors):
    """Test that multiple constraints can be applied together."""

    aa_neg_mass = [None] + [aa for aa, mass in alphabet.masses.items() if mass < 0]
    n_term_indices = torch.tensor([alphabet.tok_to_idx[aa] for aa in alphabet.masses if "@Any_N-term" in aa])

    processors = LogitsProcessorList(
        [
            MinimumLengthLogitsProcessor(
                min_length=5,
                eos_token_id=alphabet.eos_idx,
                bos_token_id=alphabet.cls_idx,
            ),
            NTerminalModificationLogitsProcessor(
                n_term_indices=n_term_indices,
                bos_token_id=alphabet.cls_idx,
            ),
            PrecursorMassLogitsProcessor(
                precursors=precursors[:1],
                alphabet=alphabet,
                precursor_mass_tol=10.0,
                isotope_error_range=(0, 1),
                aa_neg_mass=aa_neg_mass,
                eos_token_id=alphabet.eos_idx,
            ),
        ]
    )

    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3]])
    scores = torch.zeros(1, alphabet.vocab_size)

    # Apply all processors
    processed_scores = processors(input_ids, scores)

    # Should have modified some scores
    assert processed_scores.shape == scores.shape
    # EOS should be masked (min length not reached)
    assert processed_scores[0, alphabet.eos_idx] == float("-inf")
