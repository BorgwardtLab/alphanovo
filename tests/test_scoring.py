"""Tests for scoring functions."""

from __future__ import annotations

import pytest
import torch

from alphanovo.model.scoring import MeanLogitsBeamScorer


class TestMeanLogitsBeamScorer:
    """Tests for MeanLogitsBeamScorer."""

    @pytest.fixture
    def scorer_params(self, alphabet):
        """Create parameters for beam scorer."""
        return {
            "batch_size": 2,
            "num_beams": 4,
            "device": torch.device("cpu"),
            "pad_token_id": alphabet.padding_idx,
            "eos_token_id": alphabet.eos_idx,
            "max_length": 20,
            "length_penalty": 1.0,
            "do_early_stopping": False,
            "num_beam_hyps_to_keep": 1,
            "num_beam_groups": 1,
        }

    def test_initialization(self, alphabet, scorer_params):
        """Test beam scorer initialization."""
        scorer = MeanLogitsBeamScorer(**scorer_params)

        assert scorer.max_length == scorer_params["max_length"]
        assert scorer.pad_token_id == scorer_params["pad_token_id"]
        assert scorer.eos_token_id == scorer_params["eos_token_id"]
        assert scorer.num_beams == scorer_params["num_beams"]

    def test_process(self, alphabet, scorer_params):
        """Test process method for beam selection."""
        scorer = MeanLogitsBeamScorer(**scorer_params)
        batch_size = scorer_params["batch_size"]
        num_beams = scorer_params["num_beams"]

        # Create mock input tensors
        input_ids = torch.randint(0, alphabet.vocab_size, (batch_size * num_beams, 10))
        next_scores = torch.randn(batch_size, 2 * num_beams).sort(dim=1, descending=True)[0]
        next_tokens = torch.randint(0, alphabet.vocab_size, (batch_size, 2 * num_beams))
        next_indices = torch.arange(2 * num_beams).unsqueeze(0).expand(batch_size, -1)

        result = scorer.process(input_ids, next_scores, next_tokens, next_indices)

        # Check output structure
        assert "next_beam_scores" in result
        assert "next_beam_tokens" in result
        assert "next_beam_indices" in result

        # Check output shapes
        assert result["next_beam_scores"].shape == (batch_size * num_beams,)
        assert result["next_beam_tokens"].shape == (batch_size * num_beams,)
        assert result["next_beam_indices"].shape == (batch_size * num_beams,)

    def test_compute_sequence_lengths(self, alphabet, scorer_params):
        """Test sequence length computation."""
        scorer = MeanLogitsBeamScorer(**scorer_params)
        batch_size = scorer_params["batch_size"]
        num_beams = scorer_params["num_beams"]

        # Create sequences with varying lengths
        input_ids = torch.full((batch_size * num_beams, 15), alphabet.padding_idx)
        # First sequence: 5 tokens + EOS
        input_ids[0, :6] = torch.tensor([alphabet.cls_idx, 1, 2, 3, 4, alphabet.eos_idx])
        # Second sequence: 8 tokens + EOS
        input_ids[1, :9] = torch.tensor([alphabet.cls_idx, 1, 2, 3, 4, 5, 6, 7, alphabet.eos_idx])

        lengths, is_not_pad = scorer._compute_sequence_lengths(input_ids, batch_size * num_beams)

        # Check lengths are computed correctly (excluding CLS and EOS)
        assert lengths[0] == 5  # 6 non-pad tokens - 1 EOS
        assert lengths[1] == 8  # 9 non-pad tokens - 1 EOS

    def test_compute_mean_scores(self, alphabet, scorer_params):
        """Test mean score computation."""
        scorer = MeanLogitsBeamScorer(**scorer_params)
        batch_size = scorer_params["batch_size"]
        num_beams = scorer_params["num_beams"]
        num_total_beams = batch_size * num_beams

        # Create cumulative scores and lengths
        final_beam_scores = torch.tensor([-5.0, -10.0, -15.0, -20.0, -8.0, -12.0, -16.0, -24.0])
        lengths = torch.tensor([5, 10, 15, 20, 8, 12, 16, 24], dtype=torch.float32)

        mean_scores_per_batch, sorted_indices = scorer._compute_mean_scores(
            final_beam_scores, lengths, batch_size, num_total_beams
        )

        # Check shapes
        assert mean_scores_per_batch.shape == (batch_size, num_beams)
        assert sorted_indices.shape == (batch_size, num_beams)

        # Check that mean scores are computed correctly (cumulative / length)
        expected_means = final_beam_scores[:num_total_beams] / lengths
        expected_per_batch = expected_means.reshape(batch_size, num_beams)
        torch.testing.assert_close(mean_scores_per_batch, expected_per_batch)

    def test_finalize_with_simple_sequences(self, alphabet, scorer_params):
        """Test finalize method with simple sequences."""
        scorer = MeanLogitsBeamScorer(**scorer_params)
        batch_size = scorer_params["batch_size"]
        num_beams = scorer_params["num_beams"]

        # Create simple input sequences
        input_ids = torch.full((batch_size * num_beams, 10), alphabet.padding_idx)
        for i in range(batch_size * num_beams):
            seq_len = 5 + i % 3  # Varying lengths
            input_ids[i, 0] = alphabet.cls_idx
            input_ids[i, 1:seq_len] = torch.randint(1, alphabet.vocab_size - 2, (seq_len - 1,))
            input_ids[i, seq_len] = alphabet.eos_idx

        # Create cumulative beam scores (negative log likelihoods)
        final_beam_scores = torch.randn(batch_size, num_beams) * -5
        final_beam_tokens = torch.randint(0, alphabet.vocab_size, (batch_size, num_beams))
        final_beam_indices = torch.arange(num_beams).unsqueeze(0).expand(batch_size, -1)

        decoded, best_scores = scorer.finalize(input_ids, final_beam_scores, final_beam_tokens, final_beam_indices)

        # Check output shapes
        assert decoded.shape[0] == batch_size * scorer_params["num_beam_hyps_to_keep"]
        assert best_scores.shape[0] == batch_size * scorer_params["num_beam_hyps_to_keep"]

    def test_finalize_normalizes_by_length(self, alphabet, scorer_params):
        """Test that finalize properly normalizes scores by sequence length."""
        scorer = MeanLogitsBeamScorer(**scorer_params)
        batch_size = 1
        num_beams = 2

        # Override params for simpler test
        scorer_params["batch_size"] = batch_size
        scorer_params["num_beams"] = num_beams
        scorer = MeanLogitsBeamScorer(**scorer_params)

        # Create two sequences: one short, one long
        input_ids = torch.full((batch_size * num_beams, 15), alphabet.padding_idx)

        # Short sequence (length 5)
        input_ids[0, :6] = torch.tensor([alphabet.cls_idx, 1, 2, 3, 4, alphabet.eos_idx])
        # Long sequence (length 10)
        input_ids[1, :11] = torch.tensor([alphabet.cls_idx, 1, 2, 3, 4, 5, 6, 7, 8, 9, alphabet.eos_idx])

        # Same cumulative scores
        final_beam_scores = torch.tensor([[-10.0, -10.0]])
        final_beam_tokens = torch.randint(0, alphabet.vocab_size, (batch_size, num_beams))
        final_beam_indices = torch.arange(num_beams).unsqueeze(0)

        decoded, best_scores = scorer.finalize(input_ids, final_beam_scores, final_beam_tokens, final_beam_indices)

        # The short sequence should have a worse mean score (more negative per token)
        # Length 5: -10 / 5 = -2.0
        # Length 10: -10 / 10 = -1.0
        # So the long sequence should be selected (higher/less negative mean score)
        assert best_scores[0] > -2.5  # Should be closer to -1.0

    def test_select_beam_hypothesis(self, alphabet, scorer_params):
        """Test selecting individual beam hypothesis."""
        scorer = MeanLogitsBeamScorer(**scorer_params)

        # Create context
        input_ids = torch.full((8, 10), alphabet.padding_idx)
        input_ids[:, 0] = alphabet.cls_idx
        input_ids[:, 1:5] = torch.randint(1, alphabet.vocab_size - 2, (8, 4))
        input_ids[:, 5] = alphabet.eos_idx

        is_not_pad = input_ids != alphabet.padding_idx
        context = scorer._BeamContext(input_ids=input_ids, is_not_pad=is_not_pad, num_total_beams=8)

        batch_mean_scores = torch.tensor([-1.0, -2.0, -3.0, -4.0])

        result = scorer._select_beam_hypothesis(0, 0, context, batch_mean_scores)

        assert result is not None
        seq, score = result
        assert isinstance(seq, torch.Tensor)
        assert isinstance(score, float)
        assert score == -1.0

    def test_select_beam_hypothesis_invalid(self, alphabet, scorer_params):
        """Test selecting beam hypothesis with invalid index."""
        scorer = MeanLogitsBeamScorer(**scorer_params)

        input_ids = torch.full((4, 10), alphabet.padding_idx)
        is_not_pad = input_ids != alphabet.padding_idx
        context = scorer._BeamContext(input_ids=input_ids, is_not_pad=is_not_pad, num_total_beams=4)

        batch_mean_scores = torch.tensor([-1.0, -2.0])

        # Try to select out of bounds
        result = scorer._select_beam_hypothesis(1, 0, context, batch_mean_scores)

        assert result is None

    def test_build_output_tensors(self, alphabet, scorer_params):
        """Test building output tensors."""
        scorer = MeanLogitsBeamScorer(**scorer_params)
        batch_size = 2

        # Create mock hypotheses
        best_hyps = [
            torch.tensor([1, 2, 3, 4, alphabet.eos_idx]),
            torch.tensor([5, 6, 7, alphabet.eos_idx]),
        ]
        best_scores_list = [-1.5, -2.3]

        decoded, best_scores = scorer._build_output_tensors(
            best_hyps, best_scores_list, batch_size, torch.device("cpu"), torch.float32
        )

        assert decoded.shape[0] == len(best_hyps)
        assert decoded.shape[1] >= max(len(hyp) for hyp in best_hyps)
        assert best_scores.shape[0] == len(best_scores_list)
        torch.testing.assert_close(best_scores, torch.tensor(best_scores_list))

    def test_build_output_tensors_empty(self, alphabet, scorer_params):
        """Test building output tensors with empty hypotheses."""
        scorer = MeanLogitsBeamScorer(**scorer_params)
        batch_size = 2

        decoded, best_scores = scorer._build_output_tensors([], [], batch_size, torch.device("cpu"), torch.float32)

        # When empty lists are passed, decoded has batch_size rows but 0 columns
        assert decoded.shape[0] == batch_size * scorer_params["num_beam_hyps_to_keep"]
        assert decoded.shape[1] == 0
        assert best_scores.shape[0] == 0  # Empty score list results in empty tensor

    def test_with_exact_match_peptides(self, alphabet, exact_match_peptides_single_sequence):
        """Test scorer with exact match peptide sequences from fixtures."""
        scorer_params = {
            "batch_size": 1,
            "num_beams": 2,
            "device": torch.device("cpu"),
            "pad_token_id": alphabet.padding_idx,
            "eos_token_id": alphabet.eos_idx,
            "max_length": 30,
            "length_penalty": 1.0,
            "do_early_stopping": False,
            "num_beam_hyps_to_keep": 1,
            "num_beam_groups": 1,
        }
        scorer = MeanLogitsBeamScorer(**scorer_params)

        # Encode peptide from fixture
        peptide_seq, _ = exact_match_peptides_single_sequence[0]
        encoded = alphabet.encode(peptide_seq, "", "")
        tokens = torch.tensor([alphabet.cls_idx, *encoded, alphabet.eos_idx])

        # Create beam sequences
        input_ids = torch.full((2, 20), alphabet.padding_idx)
        input_ids[0, : len(tokens)] = tokens
        input_ids[1, : len(tokens)] = tokens

        final_beam_scores = torch.tensor([[-5.0, -6.0]])
        final_beam_tokens = torch.zeros((1, 2), dtype=torch.long)
        final_beam_indices = torch.arange(2).unsqueeze(0)

        decoded, best_scores = scorer.finalize(input_ids, final_beam_scores, final_beam_tokens, final_beam_indices)

        assert decoded.shape[0] == 1
        assert best_scores.shape[0] == 1

    def test_with_substring_peptides(self, alphabet, substring_peptides_single_sequence):
        """Test scorer with peptides of different lengths from fixtures."""
        scorer_params = {
            "batch_size": 1,
            "num_beams": 2,
            "device": torch.device("cpu"),
            "pad_token_id": alphabet.padding_idx,
            "eos_token_id": alphabet.eos_idx,
            "max_length": 30,
            "length_penalty": 1.0,
            "do_early_stopping": False,
            "num_beam_hyps_to_keep": 1,
            "num_beam_groups": 1,
        }
        scorer = MeanLogitsBeamScorer(**scorer_params)

        # Encode both peptides from fixture
        long_peptide, short_peptide = substring_peptides_single_sequence[0]
        long_encoded = alphabet.encode(long_peptide, "", "")
        short_encoded = alphabet.encode(short_peptide, "", "")

        long_tokens = torch.tensor([alphabet.cls_idx, *long_encoded, alphabet.eos_idx])
        short_tokens = torch.tensor([alphabet.cls_idx, *short_encoded, alphabet.eos_idx])

        # Create beam sequences with different lengths
        max_len = max(len(long_tokens), len(short_tokens)) + 5
        input_ids = torch.full((2, max_len), alphabet.padding_idx)
        input_ids[0, : len(long_tokens)] = long_tokens
        input_ids[1, : len(short_tokens)] = short_tokens

        # Same cumulative scores - mean scorer should favor shorter sequence
        final_beam_scores = torch.tensor([[-10.0, -10.0]])
        final_beam_tokens = torch.zeros((1, 2), dtype=torch.long)
        final_beam_indices = torch.arange(2).unsqueeze(0)

        decoded, best_scores = scorer.finalize(input_ids, final_beam_scores, final_beam_tokens, final_beam_indices)

        assert decoded.shape[0] == 1
        # The shorter sequence should have better (higher/less negative) mean score
        assert best_scores[0] > -5.0
