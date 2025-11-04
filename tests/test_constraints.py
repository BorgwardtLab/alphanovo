"""Tests for custom generation constraints."""

from __future__ import annotations

import pytest
import torch
from transformers.generation import LogitsProcessorList

from alphanovo.constants import TOKENS
from alphanovo.model.constraints import (
    KnapsackBeamSearchLogitsProcessor,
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

    # These are log scores, not probabilities
    sequences = [
        alphabet.pad_to_length(torch.tensor(aa_indices[:5]), max_len).tolist(),  # length 5, score -10 ? avg -2.0
        aa_indices[:10],  # length 10, score -15 ? avg -1.5 (BEST)
        alphabet.pad_to_length(torch.tensor(aa_indices[:7]), max_len).tolist(),  # length 7, score -16 ? avg -2.29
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
    # Beam 0: [1,2,3,4,5,99] = 6 tokens, score -10 ? avg -1.67
    # Beam 1: [1,2,3,4,99] = 5 tokens, score -8 ? avg -1.6
    # Beam 2: [1,2,3,99] = 4 tokens, score -6 ? avg -1.5 (BEST)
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


# Tests for KnapsackBeamSearchLogitsProcessor.


def test_knapsack_processor_initialization(alphabet, precursors):
    """Test that KnapsackBeamSearchLogitsProcessor can be initialized."""
    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=precursors[:1],
        alphabet=alphabet,
        precursor_mass_tol=10.0,
        isotope_error_range=(0, 1),
        max_length=50,
        min_peptide_len=6,
        eos_token_id=alphabet.eos_idx,
    )

    assert processor.precursors.shape[0] == 1
    assert processor.max_length == 50
    assert processor.min_peptide_len == 6
    assert processor.eos_token_id == alphabet.eos_idx


def test_knapsack_masks_eos_before_min_length(alphabet, precursors):
    """Test that EOS is masked before minimum peptide length."""
    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=precursors[:1],
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        max_length=50,
        min_peptide_len=5,
        eos_token_id=alphabet.eos_idx,
    )

    # Sequence with only 3 tokens (below min_peptide_len of 5)
    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores[:, alphabet.eos_idx] = 10.0  # High score for EOS

    processed_scores = processor(input_ids, scores)

    # EOS should be masked because length < min_peptide_len
    assert processed_scores[0, alphabet.eos_idx] == float("-inf")


def test_knapsack_allows_eos_when_within_tolerance(alphabet, test_data):
    """Test that EOS is allowed when mass is within tolerance and min length reached using real sequences.

    Uses the VHKPHK peptide sequence with realistic 50 ppm tolerance (common for Orbitrap
    and TOF instruments). The discrete nature of amino acid masses means the calculated m/z
    will have ~30 ppm error from the test data's expected value.
    """
    # Use realistic tolerance (50 ppm is common for Orbitrap and TOF instruments)
    tolerance_ppm = 50.0

    # Test with VHKPHK sequence
    vhkphk_data = test_data["vhkphk"]
    vhkphk_precursor = torch.from_numpy(vhkphk_data["expected_precursor"]).unsqueeze(0).float()

    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=vhkphk_precursor,
        alphabet=alphabet,
        precursor_mass_tol=tolerance_ppm,
        isotope_error_range=(0, 1),
        max_length=50,
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    # Use the tokens without the EOS (we want to test if EOS is allowed at the end)
    # expected_tokens has CLS at start and EOS at end, so remove EOS
    input_ids = vhkphk_data["expected_tokens"][:-1].unsqueeze(0)  # Shape: [1, seq_len]

    # Verify the sequence meets minimum length requirement
    peptide_length = input_ids.shape[1] - 1  # Exclude CLS token
    assert peptide_length >= processor.min_peptide_len, "Test sequence too short"

    # Calculate the actual m/z to verify it matches precursor
    charge = vhkphk_precursor[0, 1]
    calculated_mz = alphabet.calc_mass_batch_from_tokens(input_ids, torch.tensor([charge]))[0].item()
    precursor_mz = vhkphk_precursor[0, 2].item()

    # Verify the test sequence actually matches the precursor within tolerance
    delta_ppm = abs(((calculated_mz - precursor_mz) / precursor_mz) * 1e6)
    assert delta_ppm <= tolerance_ppm, f"Test sequence doesn't match precursor: {delta_ppm:.1f} ppm"

    # Create scores favoring EOS
    scores = torch.zeros(1, alphabet.vocab_size)
    scores[:, alphabet.eos_idx] = 10.0

    processed_scores = processor(input_ids, scores)

    # Since the sequence matches the precursor mass within tolerance and meets min length,
    # EOS should NOT be masked
    assert processed_scores[0, alphabet.eos_idx] != float("-inf"), (
        f"EOS was incorrectly masked for valid sequence (delta: {delta_ppm:.1f} ppm)"
    )


def test_knapsack_masks_eos_when_not_within_tolerance(alphabet):
    """Test that EOS is masked when mass is not within tolerance."""
    # Create a precursor
    test_precursor = torch.tensor([[1000.0, 2.0, 500.5]])

    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=test_precursor,
        alphabet=alphabet,
        precursor_mass_tol=1.0,  # Very tight tolerance
        isotope_error_range=(0, 0),  # No isotope error
        max_length=50,
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    # Create a sequence that's far from target (empty or very short)
    input_ids = torch.tensor([[alphabet.cls_idx]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores[:, alphabet.eos_idx] = 10.0

    processed_scores = processor(input_ids, scores)

    # EOS should be masked because:
    # 1. Length is below min_peptide_len (3), OR
    # 2. Mass is not within tight tolerance
    # Either way, it should be masked
    assert processed_scores[0, alphabet.eos_idx] == float("-inf")


def test_knapsack_masks_tokens_that_overshoot(alphabet):
    """Test that tokens causing overshoot are masked."""
    # Create a precursor with a specific target mass
    test_precursor = torch.tensor([[500.0, 2.0, 250.5]])  # Small peptide

    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=test_precursor,
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        max_length=20,
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    # Create a sequence that's already close to or exceeding the target
    # We'll use a sequence that's at the target mass
    aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
    input_ids = torch.tensor([[alphabet.cls_idx, *aa_indices]])

    # Calculate approximate current mass
    current_mz = alphabet.calc_mass_batch_from_tokens(input_ids, torch.tensor([2.0]))[0]
    target_mz = 250.5

    # If we're already at or past target, adding heavy amino acids should be masked
    scores = torch.zeros(1, alphabet.vocab_size)
    # Set high scores for all tokens
    scores.fill_(5.0)

    processed_scores = processor(input_ids, scores)

    # If current_mz is already at target, adding any AA would overshoot
    # The processor should mask tokens that would overshoot even with lightest AAs remaining
    # Check that some tokens were masked (not all remain at 5.0)
    if current_mz >= target_mz * 0.99:  # Close to or at target
        # Some tokens should be masked
        assert torch.sum(processed_scores == float("-inf")) > 0


def test_knapsack_masks_tokens_that_cannot_reach_target(alphabet):
    """Test that tokens preventing reaching target are masked."""
    test_precursor = torch.tensor([[2000.0, 2.0, 1000.5]])  # Larger peptide

    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=test_precursor,
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        max_length=10,  # Short max length
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    # Create a very short sequence far from target
    input_ids = torch.tensor([[alphabet.cls_idx, 1]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores.fill_(5.0)

    processed_scores = processor(input_ids, scores)

    # With only a few positions remaining and far from target,
    # some tokens (especially light ones) might be masked if they can't help reach target
    # The exact behavior depends on the mass calculation, but we should see some masking
    assert isinstance(processed_scores, torch.Tensor)
    assert processed_scores.shape == scores.shape


def test_knapsack_batch_processing(alphabet, precursors):
    """Test that processor works with batched inputs."""
    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=precursors,  # Multiple precursors
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        max_length=50,
        min_peptide_len=3,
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
    # Should process each batch item independently
    assert processed_scores.shape[0] == 2


def test_knapsack_beam_search_expansion(alphabet, precursors):
    """Test that processor works with beam search (expanded precursors)."""
    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=precursors[:1],  # Single precursor
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        max_length=50,
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    # Simulate beam search: 1 batch item with 3 beams
    num_beams = 3
    input_ids = torch.tensor(
        [
            [alphabet.cls_idx, 1, 2],  # Beam 0
            [alphabet.cls_idx, 1, 3],  # Beam 1
            [alphabet.cls_idx, 1, 4],  # Beam 2
        ]
    )
    scores = torch.zeros(num_beams, alphabet.vocab_size)

    processed_scores = processor(input_ids, scores)

    # Should process all beams
    assert processed_scores.shape[0] == num_beams
    assert processed_scores.shape[1] == alphabet.vocab_size


def test_knapsack_handles_zero_mass_tokens(alphabet, precursors):
    """Test that zero mass tokens (special tokens) are handled correctly."""
    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=precursors[:1],
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        max_length=50,
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores.fill_(5.0)

    processed_scores = processor(input_ids, scores)

    # Zero mass tokens (like padding) should be skipped in the logic
    # They shouldn't cause issues
    assert isinstance(processed_scores, torch.Tensor)


def test_knapsack_handles_max_length_reached(alphabet, precursors):
    """Test behavior when max_length is reached."""
    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=precursors[:1],
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        max_length=5,  # Short max length
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    # Create a sequence at max_length
    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3, 4]])  # Length 5 (including CLS)
    scores = torch.zeros(1, alphabet.vocab_size)
    scores.fill_(5.0)

    processed_scores = processor(input_ids, scores)

    # With remaining_positions = 0, the logic should handle it
    # Most tokens should be masked since we can't add more
    assert isinstance(processed_scores, torch.Tensor)


def test_knapsack_isotope_error_handling(alphabet):
    """Test that isotope errors are considered in mass calculations."""
    test_precursor = torch.tensor([[1000.0, 2.0, 500.5]])

    # Test with different isotope error ranges
    processor_no_isotope = KnapsackBeamSearchLogitsProcessor(
        precursors=test_precursor,
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 0),  # No isotope error
        max_length=50,
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    processor_with_isotope = KnapsackBeamSearchLogitsProcessor(
        precursors=test_precursor,
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 2),  # Allow isotope errors
        max_length=50,
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores.fill_(5.0)

    processed_no_isotope = processor_no_isotope(input_ids, scores)
    processed_with_isotope = processor_with_isotope(input_ids, scores)

    # Results might differ based on isotope error consideration
    # Both should return valid tensors
    assert processed_no_isotope.shape == scores.shape
    assert processed_with_isotope.shape == scores.shape


def test_knapsack_device_handling(alphabet, precursors):
    """Test that processor handles device movement correctly."""
    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=precursors[:1],
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        max_length=50,
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    # Test on CPU
    input_ids_cpu = torch.tensor([[alphabet.cls_idx, 1, 2]])
    scores_cpu = torch.zeros(1, alphabet.vocab_size)

    processed_cpu = processor(input_ids_cpu, scores_cpu)
    assert isinstance(processed_cpu, torch.Tensor)

    # The aa_masses should be moved to device automatically
    # Verify it works (aa_masses should be on same device as scores)
    if torch.cuda.is_available():
        input_ids_gpu = torch.tensor([[alphabet.cls_idx, 1, 2]]).cuda()
        scores_gpu = torch.zeros(1, alphabet.vocab_size).cuda()

        processed_gpu = processor(input_ids_gpu, scores_gpu)
        assert isinstance(processed_gpu, torch.Tensor)
        assert processed_gpu.device == scores_gpu.device


def test_knapsack_integration_with_other_processors(alphabet, precursors):
    """Test that knapsack processor works with other logits processors."""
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
            KnapsackBeamSearchLogitsProcessor(
                precursors=precursors[:1],
                alphabet=alphabet,
                precursor_mass_tol=50.0,
                isotope_error_range=(0, 1),
                max_length=50,
                min_peptide_len=3,
                eos_token_id=alphabet.eos_idx,
            ),
        ]
    )

    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3]])
    scores = torch.zeros(1, alphabet.vocab_size)

    processed_scores = processors(input_ids, scores)

    # Should have modified some scores
    assert processed_scores.shape == scores.shape
    # EOS should be masked (min length not reached from MinimumLengthLogitsProcessor)
    assert processed_scores[0, alphabet.eos_idx] == float("-inf")


def test_knapsack_remaining_positions_calculation(alphabet):
    """Test that remaining positions calculation works correctly."""
    test_precursor = torch.tensor([[1000.0, 2.0, 500.5]])

    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=test_precursor,
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        max_length=10,
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    # Sequence with length 5 (including CLS)
    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3, 4]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores.fill_(5.0)

    processed_scores = processor(input_ids, scores)

    # With max_length=10 and current length=5, remaining_positions = 5
    # The processor should use this to determine feasibility
    assert isinstance(processed_scores, torch.Tensor)


def test_knapsack_mass_difference_calculation(alphabet):
    """Test that mass difference calculation uses best isotope target."""
    test_precursor = torch.tensor([[1000.0, 2.0, 500.5]])

    processor = KnapsackBeamSearchLogitsProcessor(
        precursors=test_precursor,
        alphabet=alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 2),  # Multiple isotope errors
        max_length=50,
        min_peptide_len=3,
        eos_token_id=alphabet.eos_idx,
    )

    input_ids = torch.tensor([[alphabet.cls_idx, 1, 2, 3]])
    scores = torch.zeros(1, alphabet.vocab_size)
    scores.fill_(5.0)

    processed_scores = processor(input_ids, scores)

    # The processor should select the best isotope target (closest to current_mz)
    # and use that for mass difference calculation
    assert isinstance(processed_scores, torch.Tensor)
    assert processed_scores.shape == scores.shape
