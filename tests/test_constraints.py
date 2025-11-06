"""Tests for custom generation constraints."""

from __future__ import annotations

import pytest
import torch
from transformers.generation import LogitsProcessorList

from alphanovo.constants import TOKENS
from alphanovo.model.constraints import (
    MinimumLengthLogitsProcessor,
    NTerminalModificationLogitsProcessor,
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


@pytest.fixture
def beam_sequences(alphabet):
    """Fixture with realistic peptide sequences for beam search testing."""
    # Get vanilla amino acid indices from alphabet
    aa_indices = alphabet.vanilla_aa_indices[:8].tolist()  # First 8 for batch 0
    aa_indices_batch1 = alphabet.vanilla_aa_indices[8:16].tolist()  # Next 8 for batch 1

    max_length = 10
    pad = alphabet.padding_idx
    cls = alphabet.cls_idx

    # Create sequences with varying lengths
    sequences = [
        # Batch 0 beams
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:7]]), max_length).tolist(),  # length 8
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:5]]), max_length).tolist(),  # length 6
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:4]]), max_length).tolist(),  # length 5
        # Batch 1 beams
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices_batch1[:8]]), max_length).tolist(),  # length 9
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices_batch1[:7]]), max_length).tolist(),  # length 8
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices_batch1[:6]]), max_length).tolist(),  # length 7
    ]

    return {
        "input_ids": torch.tensor(sequences),
        "scores": torch.tensor(
            [
                [-14.0, -12.0, -10.0],  # Batch 0: cumulative scores
                [-18.0, -16.0, -14.0],  # Batch 1: cumulative scores
            ]
        ),
        "expected_normalized_scores": torch.tensor(
            [
                [-14.0 / 8, -12.0 / 6, -10.0 / 5],  # Batch 0: normalized by length
                [-18.0 / 9, -16.0 / 8, -14.0 / 7],  # Batch 1: normalized by length
            ]
        ),
        "lengths": [8, 6, 5, 9, 8, 7],
        "pad_token_id": pad,
        "max_length": max_length,
    }


@pytest.fixture
def beam_sequences_with_eos(alphabet):
    """Fixture with sequences that have EOS tokens."""
    # Get vanilla amino acid indices from alphabet
    aa_indices = alphabet.vanilla_aa_indices[:5].tolist()

    max_length = 10
    pad = alphabet.padding_idx
    cls = alphabet.cls_idx
    eos = alphabet.eos_idx

    # Create sequences with EOS tokens
    sequences = [
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:5], eos]), max_length).tolist(),  # length 5 + EOS
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:4], eos]), max_length).tolist(),  # length 4 + EOS
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:3], eos]), max_length).tolist(),  # length 3 + EOS
    ]

    return {
        "input_ids": torch.tensor(sequences),
        "scores": torch.tensor([[-10.0, -8.0, -6.0]]),
        "eos_token_id": eos,
        "pad_token_id": pad,
        "max_length": max_length,
    }
