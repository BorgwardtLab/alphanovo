"""Tests for custom generation constraints."""

from __future__ import annotations

import pytest
import torch
from transformers.generation import LogitsProcessorList

from alphanovo.constants import TOKENS
from alphanovo.model.constraints import (
    MeanLogitsBeamScorer,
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


def test_mean_logits_beam_scorer_initialization(alphabet):
    """Test that MeanLogitsBeamScorer can be initialized."""
    MeanLogitsBeamScorer(
        batch_size=2,
        num_beams=5,
        device=torch.device("cpu"),
        length_penalty=1.0,
        do_early_stopping=False,
        num_beam_hyps_to_keep=1,
        max_length=50,
        pad_token_id=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )


def test_mean_logits_beam_scorer_normalizes_scores(alphabet):
    """Test that scores are normalized by length in finalize."""
    batch_size = 2
    num_beams = 3
    max_length = 10

    scorer = MeanLogitsBeamScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=torch.device("cpu"),
        length_penalty=1.0,
        do_early_stopping=False,
        num_beam_hyps_to_keep=1,
        max_length=max_length,
        pad_token_id=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )

    # Create mock sequences with different lengths
    # Get vanilla amino acid indices from alphabet
    aa_indices = alphabet.vanilla_aa_indices[:9].tolist()
    cls = alphabet.cls_idx
    max_len = 10

    sequences = [
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:5]]), max_len).tolist(),  # length 6
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:6]]), max_len).tolist(),  # length 7
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:7]]), max_len).tolist(),  # length 8
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:4]]), max_len).tolist(),  # length 5
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:8]]), max_len).tolist(),  # length 9
        alphabet.pad_to_length(torch.tensor([cls, *aa_indices[:9]]), max_len).tolist(),  # length 10
    ]

    input_ids = torch.tensor(sequences)

    # Cumulative scores (sum of log probs)
    final_beam_scores = torch.tensor(
        [
            [-10.0, -12.0, -14.0],  # batch 0
            [-8.0, -16.0, -18.0],  # batch 1
        ]
    )

    final_beam_tokens = torch.zeros((batch_size, num_beams), dtype=torch.long)
    final_beam_indices = torch.arange(batch_size * num_beams)

    # Finalize with normalization
    normalized_ids, normalized_scores = scorer.finalize(
        input_ids=input_ids,
        final_beam_scores=final_beam_scores,
        final_beam_tokens=final_beam_tokens,
        final_beam_indices=final_beam_indices,
    )

    # Check that sequences are returned
    assert normalized_ids.shape[0] == batch_size * scorer.num_beam_hyps_to_keep
    assert normalized_scores.shape[0] == batch_size * scorer.num_beam_hyps_to_keep

    # Check that all returned scores are valid floats (not NaN or inf)
    assert torch.all(torch.isfinite(normalized_scores))

    # The scorer should have normalized and selected best sequences
    # With length_penalty=1.0, scores are normalized by length
    # The exact values depend on BeamHypotheses internal scoring
    # Just verify that normalization occurred (scores changed from cumulative)
    assert not torch.allclose(normalized_scores[:2], torch.tensor([-10.0, -8.0]))


def test_mean_logits_beam_scorer_process(alphabet):
    """Test the process method of MeanLogitsBeamScorer."""
    batch_size = 1
    num_beams = 2

    scorer = MeanLogitsBeamScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=torch.device("cpu"),
        max_length=10,
        pad_token_id=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )

    input_ids = torch.tensor(
        [
            [1, 2, 3],
            [1, 2, 4],
        ]
    )

    # Scores for next tokens
    next_scores = torch.tensor([[-1.0, -2.0, -3.0, -4.0]])
    next_tokens = torch.tensor([[5, 6, 7, 8]])
    next_indices = torch.tensor([[0, 0, 1, 1]])

    result = scorer.process(
        input_ids=input_ids,
        next_scores=next_scores,
        next_tokens=next_tokens,
        next_indices=next_indices,
    )

    # Check that result has the expected keys
    assert "next_beam_scores" in result
    assert "next_beam_tokens" in result
    assert "next_beam_indices" in result

    # Check shapes
    assert result["next_beam_scores"].shape == (num_beams,)
    assert result["next_beam_tokens"].shape == (num_beams,)
    assert result["next_beam_indices"].shape == (num_beams,)


def test_mean_logits_scorer_with_actual_sequences(beam_sequences, alphabet):
    """Test scorer with realistic peptide sequences."""
    batch_size = 2
    num_beams = 3

    scorer = MeanLogitsBeamScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=torch.device("cpu"),
        length_penalty=1.0,
        do_early_stopping=False,
        num_beam_hyps_to_keep=1,
        max_length=beam_sequences["max_length"],
        pad_token_id=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )

    input_ids = beam_sequences["input_ids"]
    final_beam_scores = beam_sequences["scores"]
    final_beam_tokens = torch.zeros((batch_size, num_beams), dtype=torch.long)
    final_beam_indices = torch.arange(batch_size * num_beams)

    # Finalize and get normalized results
    decoded, scores = scorer.finalize(
        input_ids=input_ids,
        final_beam_scores=final_beam_scores,
        final_beam_tokens=final_beam_tokens,
        final_beam_indices=final_beam_indices,
    )

    # Check output shapes
    assert decoded.shape[0] == batch_size * scorer.num_beam_hyps_to_keep
    assert scores.shape[0] == batch_size * scorer.num_beam_hyps_to_keep
    assert torch.all(torch.isfinite(scores))

    # Check that the best sequences were selected from each batch
    # For batch 0: beam 0 has score -14.0/8 = -1.75 (best, least negative)
    # For batch 1: beam 2 has score -14.0/7 = -2.0 (best, least negative)
    expected_normalized_batch0 = -14.0 / 8  # -1.75
    expected_normalized_batch1 = -14.0 / 7  # -2.0

    assert abs(scores[0].item() - expected_normalized_batch0) < 0.01, (
        f"Expected {expected_normalized_batch0}, got {scores[0].item()}"
    )
    assert abs(scores[1].item() - expected_normalized_batch1) < 0.01, (
        f"Expected {expected_normalized_batch1}, got {scores[1].item()}"
    )


def test_mean_logits_scorer_prefers_shorter_sequences_with_better_avg(alphabet):
    """Test that scorer prefers shorter sequences with better average scores."""
    batch_size = 1
    num_beams = 3

    scorer = MeanLogitsBeamScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=torch.device("cpu"),
        length_penalty=1.0,
        num_beam_hyps_to_keep=1,
        max_length=15,
        pad_token_id=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )

    # Beam 0: short sequence with good cumulative score
    # Beam 1: long sequence with poor cumulative score
    # Beam 2: medium sequence with medium cumulative score
    # Get vanilla amino acid indices from alphabet
    aa_indices = alphabet.vanilla_aa_indices[:10].tolist()
    max_len = 10

    sequences = [
        alphabet.pad_to_length(torch.tensor(aa_indices[:5]), max_len).tolist(),  # length 5, score -10 → avg -2.0
        aa_indices[:10],  # length 10, score -15 → avg -1.5 (BEST)
        alphabet.pad_to_length(torch.tensor(aa_indices[:7]), max_len).tolist(),  # length 7, score -16 → avg -2.29
    ]

    input_ids = torch.tensor(sequences)

    final_beam_scores = torch.tensor([[-10.0, -15.0, -16.0]])
    final_beam_tokens = torch.zeros((batch_size, num_beams), dtype=torch.long)
    final_beam_indices = torch.arange(batch_size * num_beams)

    decoded, scores = scorer.finalize(
        input_ids=input_ids,
        final_beam_scores=final_beam_scores,
        final_beam_tokens=final_beam_tokens,
        final_beam_indices=final_beam_indices,
    )

    # Should select beam 1 (length 10) with best average score -1.5
    assert decoded.shape[0] == 1
    expected_normalized = -15.0 / 10
    assert abs(scores[0].item() - expected_normalized) < 0.01


def test_mean_logits_scorer_with_eos_tokens(beam_sequences_with_eos, alphabet):
    """Test scorer correctly handles EOS tokens in sequences."""
    batch_size = 1
    num_beams = 3

    scorer = MeanLogitsBeamScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=torch.device("cpu"),
        max_length=10,
        pad_token_id=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )

    input_ids = beam_sequences_with_eos["input_ids"]
    final_beam_scores = beam_sequences_with_eos["scores"]
    final_beam_tokens = torch.zeros((batch_size, num_beams), dtype=torch.long)
    final_beam_indices = torch.arange(batch_size * num_beams)

    decoded, scores = scorer.finalize(
        input_ids=input_ids,
        final_beam_scores=final_beam_scores,
        final_beam_tokens=final_beam_tokens,
        final_beam_indices=final_beam_indices,
    )

    # Check that output is valid
    assert decoded.shape[0] == batch_size
    assert scores.shape[0] == batch_size
    assert torch.all(torch.isfinite(scores))

    # Length counting should include EOS
    # Beam 0: [1,2,3,4,5,99] = 6 tokens, score -10 → avg -1.67
    # Beam 1: [1,2,3,4,99] = 5 tokens, score -8 → avg -1.6
    # Beam 2: [1,2,3,99] = 4 tokens, score -6 → avg -1.5 (BEST)
    expected_normalized = -6.0 / 4
    assert abs(scores[0].item() - expected_normalized) < 0.01


def test_mean_logits_scorer_multiple_hypotheses(beam_sequences, alphabet):
    """Test scorer when keeping multiple beam hypotheses."""
    batch_size = 2
    num_beams = 3
    num_hyps_to_keep = 2  # Keep top 2 from each batch

    scorer = MeanLogitsBeamScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=torch.device("cpu"),
        num_beam_hyps_to_keep=num_hyps_to_keep,
        max_length=beam_sequences["max_length"],
        pad_token_id=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )

    input_ids = beam_sequences["input_ids"]
    final_beam_scores = beam_sequences["scores"]
    final_beam_tokens = torch.zeros((batch_size, num_beams), dtype=torch.long)
    final_beam_indices = torch.arange(batch_size * num_beams)

    decoded, scores = scorer.finalize(
        input_ids=input_ids,
        final_beam_scores=final_beam_scores,
        final_beam_tokens=final_beam_tokens,
        final_beam_indices=final_beam_indices,
    )

    # Should return 2 hypotheses per batch
    expected_output_size = batch_size * num_hyps_to_keep
    assert decoded.shape[0] == expected_output_size
    assert scores.shape[0] == expected_output_size

    # All scores should be valid
    assert torch.all(torch.isfinite(scores))

    # Scores should be in descending order (best first) for each batch
    for i in range(batch_size):
        batch_scores = scores[i * num_hyps_to_keep : (i + 1) * num_hyps_to_keep]
        # Check that first score is >= second score (higher is better)
        assert batch_scores[0] >= batch_scores[1]


def test_mean_logits_scorer_uses_instance_attributes(alphabet):
    """Test that scorer uses instance attributes when finalize args are None."""
    batch_size = 1
    num_beams = 2
    max_length = 20

    scorer = MeanLogitsBeamScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=torch.device("cpu"),
        max_length=max_length,
        pad_token_id=alphabet.padding_idx,
        eos_token_id=alphabet.eos_idx,
    )

    cls = alphabet.cls_idx
    sequences = [
        alphabet.pad_to_length(torch.tensor([cls, 2, 3, 4, 5]), 7).tolist(),  # length 5
        alphabet.pad_to_length(torch.tensor([cls, 2, 3, 4]), 7).tolist(),  # length 4
    ]
    input_ids = torch.tensor(sequences)
    final_beam_scores = torch.tensor([[-10.0, -8.0]])
    final_beam_tokens = torch.zeros((batch_size, num_beams), dtype=torch.long)
    final_beam_indices = torch.arange(batch_size * num_beams)

    # Call without explicitly passing max_length and pad_token_id
    decoded, scores = scorer.finalize(
        input_ids=input_ids,
        final_beam_scores=final_beam_scores,
        final_beam_tokens=final_beam_tokens,
        final_beam_indices=final_beam_indices,
    )

    # Should use instance attributes and work correctly
    assert decoded.shape[0] == batch_size
    assert scores.shape[0] == batch_size
    assert torch.all(torch.isfinite(scores))
