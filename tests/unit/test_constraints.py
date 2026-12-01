"""Tests for custom generation constraints."""

import pytest
import torch
from alphabase.constants.atom import MASS_PROTON
from transformers.generation import LogitsProcessorList

from alphanovo.model.constraints import (
    MinimumLengthLogitsProcessor,
    PadTokenLogitsProcessor,
    PrecursorMassLogitsProcessor,
    TerminalModificationLogitsProcessor,
)


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ]
)
def device(request):
    return torch.device(request.param)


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


@pytest.mark.parametrize("direction", ["n_to_c", "c_to_n"])
def test_terminal_modification_at_end_forces_eos(alphabet, direction, device):
    """Only beams ending in a terminal modification retain just their original EOS logit."""
    n_term = alphabet.possible_n_term_mod_tokens
    c_term = alphabet.possible_c_term_mod_tokens
    start, end = (n_term, c_term) if direction == "n_to_c" else (c_term, n_term)
    input_ids = torch.tensor([[alphabet.cls_idx, token] for token in (end[0], alphabet.tok_to_idx["A"], end[-1])])
    scores = torch.arange(3 * alphabet.vocab_size, dtype=torch.float32).reshape(3, -1)
    scores[0, alphabet.eos_idx] = -torch.inf
    expected = scores.clone()
    expected[:, start] = -torch.inf
    expected[[0, 2]] = -torch.inf
    expected[:, alphabet.eos_idx] = scores[:, alphabet.eos_idx]

    for target in dict.fromkeys([torch.device("cpu"), device]):
        processor = TerminalModificationLogitsProcessor(
            n_term_indices=n_term.to(target),
            c_term_indices=c_term.to(target),
            eos_token_id=alphabet.eos_idx,
            min_length=1,
            decode_direction=direction,
        )
        actual = processor(input_ids.to(target), scores.to(target, copy=True))
        assert torch.equal(actual.cpu(), expected)


def test_pad_logit_depends_on_eos_in_each_prefix(alphabet, device):
    processor = PadTokenLogitsProcessor(alphabet.padding_idx, alphabet.eos_idx)
    prefixes = torch.tensor(
        [[alphabet.cls_idx, token] for token in (alphabet.eos_idx, alphabet.tok_to_idx["A"])], device=device
    )
    scores = torch.ones(2, alphabet.vocab_size, device=device)
    expected = scores.clone()
    expected[1, alphabet.padding_idx] = -torch.inf
    assert torch.equal(processor(prefixes, scores), expected)


def test_masks_tokens_exceeding_mass(alphabet, precursors):
    """Test that tokens exceeding precursor mass are masked."""

    processor = PrecursorMassLogitsProcessor(
        precursors=precursors[:1],  # Single precursor
        alphabet=alphabet,
        precursor_mass_tol=10.0,  # 10 ppm
        isotope_error_range=(0, 1),
        eos_token_id=alphabet.eos_idx,
        num_beams=1,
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
        num_beams=1,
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
        num_beams=1,
        isolation_windows=wide_window,
        precursor_match_mode="window",
    )
    tight_processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isotope_error_range=(0, 0),
        eos_token_id=alphabet.eos_idx,
        num_beams=1,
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
        num_beams=1,
        precursor_match_mode="ppm",
    )
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    assert processed_scores[0, token_id] == float("-inf")


def test_mass_constraint_rejects_rows_outside_its_beam_count(alphabet, precursors):
    processor = PrecursorMassLogitsProcessor(
        precursors=precursors,
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isotope_error_range=(0, 1),
        eos_token_id=alphabet.eos_idx,
        num_beams=2,
    )
    input_ids = torch.full((3, 1), alphabet.cls_idx)
    with pytest.raises(ValueError, match="2 spectra x 2 beams = 4 generation rows, got 3"):
        processor(input_ids, torch.zeros(3, alphabet.vocab_size))


def test_generation_constraints_include_precursor_mass_processor(alphanovo_model):
    """Precursor mass/window pruning is part of the generation constraints for matching modes."""
    processors, _stopping = alphanovo_model._create_generation_constraints(
        torch.tensor([[100.0, 2.0, 50.0]]),
        decode_direction=alphanovo_model.decode_direction,
    )

    assert any(isinstance(processor, PrecursorMassLogitsProcessor) for processor in processors)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_warm_constraint_list_replays_with_new_tokens(alphanovo_model):
    """All constraints must use device data throughout a captured decoding step."""
    alphabet = alphanovo_model.alphabet
    processors, _ = alphanovo_model._create_generation_constraints(
        torch.tensor([[3000.0, 2.0, 1501.0]], device="cuda"), decode_direction="n_to_c"
    )
    prefixes = torch.full((2, alphanovo_model.min_peptide_len + 1), alphabet.tok_to_idx["A"], device="cuda")
    prefixes[:, 0] = alphabet.cls_idx
    scores = torch.ones(2, alphabet.vocab_size, device="cuda")
    initial = processors(prefixes, scores.clone())

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = processors(prefixes, scores.clone())

    prefixes[0, -1] = int(alphabet.possible_c_term_mod_tokens[0])
    expected = processors(prefixes, scores.clone())
    graph.replay()
    assert not torch.equal(initial, expected)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("match_mode", ["ppm", "window"])
def test_cached_mass_constraint_matches_exact_prefix_at_boundary(alphabet, match_mode, device):
    """Compare all beam logits at an inclusive mass bound and its preceding FP32 value."""
    residues = [alphabet.tok_to_idx[aa] for aa in "PEPTIDEKTW"]
    tokens = [alphabet.cls_idx, alphabet.padding_idx, alphabet.mask_idx, *residues * 6, alphabet.eos_idx, residues[0]]
    prefixes = torch.tensor([tokens, tokens], device=device)
    charges = torch.tensor([2.0, 3.0], device=device)
    correction = sum(alphabet.masses[aa] for aa in alphabet.aa_neg_mass[1:])
    increases = alphabet.token_masses.to(device) + correction
    candidate = alphabet.tok_to_idx["T"]
    bounds = alphabet.calc_mass_batch_from_tokens(prefixes, charges) + increases[candidate] / charges
    bounds[1] = torch.nextafter(bounds[1], torch.zeros_like(bounds[1]))
    offsets = torch.zeros_like(bounds)
    precursors = torch.stack((offsets, charges, bounds), dim=1)
    windows = torch.stack((bounds, offsets, offsets), dim=1)
    if match_mode == "window":
        precursors[:, 2] += 1
    for beams in (1, 3):
        processor = PrecursorMassLogitsProcessor(
            precursors=precursors,
            alphabet=alphabet,
            precursor_mass_tol=0.0,
            isotope_error_range=(0, 1),
            eos_token_id=alphabet.eos_idx,
            num_beams=beams,
            precursor_match_mode=match_mode,
            isolation_windows=windows,
        )
        beam_charges = charges.repeat_interleave(beams)
        beam_bounds = bounds.repeat_interleave(beams)
        beam_prefixes = prefixes.repeat_interleave(beams, dim=0)
        scores = torch.arange(beam_prefixes.shape[0] * alphabet.vocab_size, dtype=torch.float32, device=device).view(
            -1, alphabet.vocab_size
        )
        for history in (beam_prefixes[:, :-3], beam_prefixes):
            mz = alphabet.calc_mass_batch_from_tokens(history, beam_charges)
            over = mz[:, None] + increases / beam_charges[:, None] > beam_bounds[:, None]
            over[:, alphabet.eos_idx] = False
            expected = scores.masked_fill(over, -torch.inf)
            assert torch.equal(processor(history, scores.clone()), expected)
        assert torch.isfinite(expected[0, candidate])
        assert torch.isneginf(expected[-1, candidate])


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
                num_beams=1,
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
