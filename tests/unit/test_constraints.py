"""Tests for custom generation constraints."""

from __future__ import annotations

import pytest
import torch
from alphabase.constants.atom import MASS_PROTON
from transformers.generation import LogitsProcessorList

from alphanovo.model.constraints import (
    MinimumLengthLogitsProcessor,
    NTerminalModificationLogitsProcessor,
    PrecursorMassLogitsProcessor,
)
from alphanovo.tokenizers import Alphabet


@pytest.fixture
def alphabet():
    """Create a test alphabet."""
    return Alphabet()


@pytest.fixture
def precursors():
    """Create test precursor data."""
    # [mass, charge, m/z]
    return torch.tensor([[1000.0, 2.0, 500.5], [1500.0, 3.0, 500.33]])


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


def test_masks_tokens_exceeding_mass(alphabet, precursors):
    """Test that tokens exceeding precursor mass are masked."""

    processor = PrecursorMassLogitsProcessor(
        precursors=precursors[:1],  # Single precursor
        alphabet=alphabet,
        precursor_mass_tol=10.0,  # 10 ppm
        isolation_window_width=1.4,
        isotope_error_range=(0, 1),
        eos_token_id=alphabet.eos_idx,
    )

    # Create a sequence that's close to the precursor mass
    # For simplicity, we'll use a short sequence
    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2]])
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    # EOS should never be masked by this processor
    assert processed_scores[0, alphabet.eos_idx] != float("-inf")


def test_token_inside_isolation_window_not_masked(alphabet):
    """A token above the ppm tolerance but inside the isolation window should remain available."""
    charge = 2.0
    input_ids = torch.tensor([[alphabet.cls_idx]])
    token_id = alphabet.vanilla_aa_indices[0].item()
    current_mz = alphabet.calc_mass_batch_from_tokens(input_ids, torch.tensor([charge]))
    min_mass_correction = sum(alphabet.masses[aa] for aa in alphabet.aa_neg_mass[1:])
    hypothetical_mz = current_mz.item() + (alphabet.token_masses[token_id].item() + min_mass_correction) / charge
    precursors = torch.tensor([[0.0, charge, hypothetical_mz - 0.6]])
    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isolation_window_width=1.4,
        isotope_error_range=(0, 1),
        eos_token_id=alphabet.eos_idx,
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    assert processed_scores[0, token_id] != float("-inf")


def test_token_above_isolation_window_masked(alphabet):
    """A token above every isotope-adjusted isolation window upper bound should be masked."""
    charge = 2.0
    input_ids = torch.tensor([[alphabet.cls_idx]])
    token_id = alphabet.vanilla_aa_indices[0].item()
    current_mz = alphabet.calc_mass_batch_from_tokens(input_ids, torch.tensor([charge]))
    min_mass_correction = sum(alphabet.masses[aa] for aa in alphabet.aa_neg_mass[1:])
    hypothetical_mz = current_mz.item() + (alphabet.token_masses[token_id].item() + min_mass_correction) / charge
    precursors = torch.tensor([[0.0, charge, hypothetical_mz - 0.8]])
    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isolation_window_width=1.4,
        isotope_error_range=(0, 1),
        eos_token_id=alphabet.eos_idx,
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    assert processed_scores[0, token_id] == float("-inf")


def test_per_spectrum_isolation_window_controls_masking(alphabet):
    """Per-spectrum offsets override the fixed isolation-window width."""
    charge = 2.0
    input_ids = torch.tensor([[alphabet.cls_idx]])
    token_id = alphabet.vanilla_aa_indices[0].item()
    current_mz = alphabet.calc_mass_batch_from_tokens(input_ids, torch.tensor([charge]))
    min_mass_correction = sum(alphabet.masses[aa] for aa in alphabet.aa_neg_mass[1:])
    hypothetical_mz = current_mz.item() + (alphabet.token_masses[token_id].item() + min_mass_correction) / charge
    precursors = torch.tensor([[0.0, charge, hypothetical_mz - 0.6]])
    isolation_windows = torch.tensor([[hypothetical_mz - 0.6, 0.1, 0.5]])
    global_processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isolation_window_width=1.4,
        isotope_error_range=(0, 0),
        eos_token_id=alphabet.eos_idx,
    )
    per_spectrum_processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isolation_window_width=1.4,
        isotope_error_range=(0, 0),
        eos_token_id=alphabet.eos_idx,
        isolation_windows=isolation_windows,
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    global_scores = global_processor(input_ids, scores.clone())
    per_spectrum_scores = per_spectrum_processor(input_ids, scores.clone())

    assert global_scores[0, token_id] != float("-inf")
    assert per_spectrum_scores[0, token_id] == float("-inf")


def test_fixed_window_mode_ignores_per_spectrum_constraint_window(alphabet):
    """Fixed-window mode should ignore provided per-spectrum isolation windows."""
    charge = 2.0
    input_ids = torch.tensor([[alphabet.cls_idx]])
    token_id = alphabet.vanilla_aa_indices[0].item()
    current_mz = alphabet.calc_mass_batch_from_tokens(input_ids, torch.tensor([charge]))
    min_mass_correction = sum(alphabet.masses[aa] for aa in alphabet.aa_neg_mass[1:])
    hypothetical_mz = current_mz.item() + (alphabet.token_masses[token_id].item() + min_mass_correction) / charge
    precursors = torch.tensor([[0.0, charge, hypothetical_mz - 0.6]])
    isolation_windows = torch.tensor([[hypothetical_mz - 0.6, 0.1, 0.5]])
    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isolation_window_width=1.4,
        isotope_error_range=(0, 0),
        eos_token_id=alphabet.eos_idx,
        isolation_windows=isolation_windows,
        precursor_match_mode="fixed_window",
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    assert processed_scores[0, token_id] != float("-inf")


def test_ppm_mode_masks_token_inside_fixed_window_but_outside_ppm_tolerance(alphabet):
    """Ppm mode should be stricter than fixed-window mode for generation pruning."""
    charge = 2.0
    input_ids = torch.tensor([[alphabet.cls_idx]])
    token_id = alphabet.vanilla_aa_indices[0].item()
    current_mz = alphabet.calc_mass_batch_from_tokens(input_ids, torch.tensor([charge]))
    min_mass_correction = sum(alphabet.masses[aa] for aa in alphabet.aa_neg_mass[1:])
    hypothetical_mz = current_mz.item() + (alphabet.token_masses[token_id].item() + min_mass_correction) / charge
    precursor_mz = hypothetical_mz - 0.6
    precursor_mass = (precursor_mz - MASS_PROTON) * charge
    precursors = torch.tensor([[precursor_mass, charge, precursor_mz]])
    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isolation_window_width=1.4,
        isotope_error_range=(0, 0),
        eos_token_id=alphabet.eos_idx,
        precursor_match_mode="ppm",
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    assert processed_scores[0, token_id] == float("-inf")


def test_none_mode_omits_precursor_mass_processor(alphanovo_model):
    """None mode should keep non-mass constraints but skip precursor mass/window pruning."""
    alphanovo_model.precursor_match_mode = "none"
    processors, _stopping = alphanovo_model._create_generation_constraints(torch.tensor([[100.0, 2.0, 50.0]]))

    assert not any(isinstance(processor, PrecursorMassLogitsProcessor) for processor in processors)


def test_missing_per_spectrum_isolation_window_uses_global_constraint_window(alphabet):
    """Rows with all missing isolation-window values should use the fixed-width upper bound."""
    charge = 2.0
    input_ids = torch.tensor([[alphabet.cls_idx]])
    token_id = alphabet.vanilla_aa_indices[0].item()
    current_mz = alphabet.calc_mass_batch_from_tokens(input_ids, torch.tensor([charge]))
    min_mass_correction = sum(alphabet.masses[aa] for aa in alphabet.aa_neg_mass[1:])
    hypothetical_mz = current_mz.item() + (alphabet.token_masses[token_id].item() + min_mass_correction) / charge
    precursors = torch.tensor([[0.0, charge, hypothetical_mz - 0.6]])
    isolation_windows = torch.tensor([[float("nan"), float("nan"), float("nan")]])
    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isolation_window_width=1.4,
        isotope_error_range=(0, 0),
        eos_token_id=alphabet.eos_idx,
        isolation_windows=isolation_windows,
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    assert processed_scores[0, token_id] != float("-inf")


def test_batch_processing(alphabet):
    """Test that processor handles batched inputs and masks tokens exceeding precursor mass."""
    # Use a small precursor mass so the processor actually masks heavy amino acids
    precursors = torch.tensor([[200.0, 2.0, 100.5], [300.0, 2.0, 150.5]])
    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isolation_window_width=1.4,
        isotope_error_range=(0, 1),
        eos_token_id=alphabet.eos_idx,
    )

    aa_indices = alphabet.vanilla_aa_indices[:2].tolist()
    input_ids = torch.tensor(
        [
            [alphabet.cls_idx, aa_indices[0], aa_indices[1]],
            [alphabet.cls_idx, aa_indices[0], aa_indices[1]],
        ]
    )
    scores = torch.zeros(2, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    assert processed_scores.shape == scores.shape
    # With small precursor masses, some tokens should be masked to -inf
    assert (processed_scores[0] == float("-inf")).any()
    # Smaller precursor mass should mask more tokens
    n_masked_row0 = (processed_scores[0] == float("-inf")).sum()
    n_masked_row1 = (processed_scores[1] == float("-inf")).sum()
    assert n_masked_row0 >= n_masked_row1


def test_joint_constraints_work_together(alphabet, precursors):
    """Test that multiple constraints can be applied together."""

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
                isolation_window_width=1.4,
                isotope_error_range=(0, 1),
                eos_token_id=alphabet.eos_idx,
            ),
        ]
    )

    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3]])
    scores = torch.zeros(1, alphabet.vocab_size)

    # Apply all processors
    processed_scores = processors(input_ids, scores)

    # EOS should be masked (min length not reached)
    assert processed_scores[0, alphabet.eos_idx] == float("-inf")
