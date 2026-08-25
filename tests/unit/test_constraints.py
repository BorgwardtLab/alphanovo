"""Tests for custom generation constraints."""

import pytest
import torch
from alphabase.constants.atom import MASS_PROTON
from transformers.generation import LogitsProcessorList

from alphanovo.model.constraints import (
    MinimumLengthLogitsProcessor,
    PrecursorMassLogitsProcessor,
    TerminalModificationLogitsProcessor,
)


@pytest.fixture
def precursors():
    """Create test precursor data."""
    # [mass, charge, m/z]
    return torch.tensor([[1000.0, 2.0, 500.5], [1500.0, 3.0, 500.33]])


def _single_token_boundary_case(alphabet) -> tuple[float, torch.Tensor, int, float]:
    charge = 2.0
    input_ids = torch.tensor([[alphabet.cls_idx]])
    token_id = alphabet.vanilla_aa_indices[0].item()
    current_mz = alphabet.calc_mass_batch_from_tokens(input_ids, torch.tensor([charge]))
    min_mass_correction = sum(alphabet.masses[aa] for aa in alphabet.aa_neg_mass[1:])
    hypothetical_mz = current_mz.item() + (alphabet.token_masses[token_id].item() + min_mass_correction) / charge
    return charge, input_ids, token_id, hypothetical_mz


def test_masks_eos_before_min_length(alphabet):
    """Test that EOS is masked before minimum length."""
    processor = MinimumLengthLogitsProcessor(
        min_length=5,
        eos_token_id=alphabet.eos_idx,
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
    )

    # Sequence length: BOS + 5 tokens = 6 total (5 excluding BOS)
    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3, 4, 5]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores[:, alphabet.eos_idx] = 5.0

    processed_scores = processor(input_ids, scores)

    # EOS should NOT be masked
    assert processed_scores[0, alphabet.eos_idx] == 5.0


@pytest.mark.parametrize(
    ("decode_direction", "start_attr", "end_attr"),
    [
        ("n_to_c", "possible_n_term_mod_tokens", "possible_c_term_mod_tokens"),
        ("c_to_n", "possible_c_term_mod_tokens", "possible_n_term_mod_tokens"),
    ],
)
def test_terminal_modification_start_follows_decode_direction(alphabet, decode_direction, start_attr, end_attr):
    """Only the checkpoint's starting-terminal modification is available after CLS."""
    start_indices = getattr(alphabet, start_attr)
    end_indices = getattr(alphabet, end_attr)
    processor = TerminalModificationLogitsProcessor(
        n_term_indices=alphabet.possible_n_term_mod_tokens,
        c_term_indices=alphabet.possible_c_term_mod_tokens,
        eos_token_id=alphabet.eos_idx,
        min_length=1,
        decode_direction=decode_direction,
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(torch.tensor([[alphabet.cls_idx]]), scores)

    assert torch.all(processed_scores[0, start_indices] == 0)
    assert torch.all(processed_scores[0, end_indices] == float("-inf"))


def test_terminal_modification_at_end_forces_eos(alphabet):
    """An ending-terminal token cannot be followed by another residue."""
    end_token = alphabet.possible_c_term_mod_tokens[0]
    processor = TerminalModificationLogitsProcessor(
        n_term_indices=alphabet.possible_n_term_mod_tokens,
        c_term_indices=alphabet.possible_c_term_mod_tokens,
        eos_token_id=alphabet.eos_idx,
        min_length=1,
        decode_direction="n_to_c",
    )
    input_ids = torch.tensor([[alphabet.cls_idx, alphabet.tok_to_idx["A"], end_token]])
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    assert processed_scores[0, alphabet.eos_idx] == 0
    allowed = torch.isfinite(processed_scores[0]).nonzero(as_tuple=False).flatten().tolist()
    assert allowed == [alphabet.eos_idx]


def test_masks_tokens_exceeding_mass(alphabet, precursors):
    """Test that tokens exceeding precursor mass are masked."""

    processor = PrecursorMassLogitsProcessor(
        precursors=precursors[:1],  # Single precursor
        alphabet=alphabet,
        precursor_mass_tol=10.0,  # 10 ppm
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


@pytest.mark.parametrize(("offset", "masked"), [(0.6, False), (0.8, True)])
def test_isolation_window_upper_bound_masks_tokens(alphabet, offset, masked):
    """A token inside the isolation window stays available; one above the upper bound is masked."""
    charge, input_ids, token_id, hypothetical_mz = _single_token_boundary_case(alphabet)
    precursors = torch.tensor([[0.0, charge, hypothetical_mz - offset]])
    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isotope_error_range=(0, 1),
        eos_token_id=alphabet.eos_idx,
        isolation_windows=torch.tensor([[hypothetical_mz - offset, 0.7, 0.7]]),
        precursor_match_mode="window",
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    assert bool(processed_scores[0, token_id] == float("-inf")) is masked


def test_per_spectrum_isolation_window_controls_masking(alphabet):
    """The per-spectrum upper offset determines the masking bound."""
    charge, input_ids, token_id, hypothetical_mz = _single_token_boundary_case(alphabet)
    precursors = torch.tensor([[0.0, charge, hypothetical_mz - 0.6]])
    wide_window = torch.tensor([[hypothetical_mz - 0.6, 0.1, 0.7]])
    tight_window = torch.tensor([[hypothetical_mz - 0.6, 0.1, 0.5]])
    wide_processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isotope_error_range=(0, 0),
        eos_token_id=alphabet.eos_idx,
        isolation_windows=wide_window,
        precursor_match_mode="window",
    )
    tight_processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isotope_error_range=(0, 0),
        eos_token_id=alphabet.eos_idx,
        isolation_windows=tight_window,
        precursor_match_mode="window",
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    wide_scores = wide_processor(input_ids, scores.clone())
    tight_scores = tight_processor(input_ids, scores.clone())

    assert wide_scores[0, token_id] != float("-inf")
    assert tight_scores[0, token_id] == float("-inf")


def test_ppm_mode_masks_token_inside_window_but_outside_ppm_tolerance(alphabet):
    """Ppm mode should be stricter than window mode for generation pruning."""
    charge, input_ids, token_id, hypothetical_mz = _single_token_boundary_case(alphabet)
    precursor_mz = hypothetical_mz - 0.6
    precursor_mass = (precursor_mz - MASS_PROTON) * charge
    precursors = torch.tensor([[precursor_mass, charge, precursor_mz]])
    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isotope_error_range=(0, 0),
        eos_token_id=alphabet.eos_idx,
        precursor_match_mode="ppm",
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    assert processed_scores[0, token_id] == float("-inf")


def test_generation_constraints_include_precursor_mass_processor(alphanovo_model):
    """Precursor mass/window pruning is part of the generation constraints for matching modes."""
    processors, _stopping = alphanovo_model._create_generation_constraints(
        torch.tensor([[100.0, 2.0, 50.0]]),
        decode_direction=alphanovo_model.decode_direction,
    )

    assert any(isinstance(processor, PrecursorMassLogitsProcessor) for processor in processors)


def test_batch_processing(alphabet):
    """Test that processor handles batched inputs and masks tokens exceeding precursor mass."""
    # Use a small precursor mass so the processor actually masks heavy amino acids
    precursors = torch.tensor([[200.0, 2.0, 100.5], [300.0, 2.0, 150.5]])
    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isotope_error_range=(0, 1),
        eos_token_id=alphabet.eos_idx,
        precursor_match_mode="ppm",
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

    processors = LogitsProcessorList(
        [
            MinimumLengthLogitsProcessor(
                min_length=5,
                eos_token_id=alphabet.eos_idx,
            ),
            TerminalModificationLogitsProcessor(
                n_term_indices=alphabet.possible_n_term_mod_tokens,
                c_term_indices=alphabet.possible_c_term_mod_tokens,
                eos_token_id=alphabet.eos_idx,
                min_length=5,
                decode_direction="n_to_c",
            ),
            PrecursorMassLogitsProcessor(
                precursors=precursors[:1],
                alphabet=alphabet,
                precursor_mass_tol=10.0,
                isotope_error_range=(0, 1),
                eos_token_id=alphabet.eos_idx,
                precursor_match_mode="ppm",
            ),
        ]
    )

    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3]])
    scores = torch.zeros(1, alphabet.vocab_size)

    # Apply all processors
    processed_scores = processors(input_ids, scores)

    # EOS should be masked (min length not reached)
    assert processed_scores[0, alphabet.eos_idx] == float("-inf")
