"""Tests for sequence-level confidence score computation.

Verifies that ``_compute_sequence_scores_from_token_scores`` returns the
**sum** (not average) of per-token log-probabilities, and that
``_compute_beam_confidence`` converts these into the product of per-token
probabilities.
"""

import pytest
import torch
from torch.nn import functional

from alphanovo.model.alphanovo import AlphaNovo


class TestComputeSequenceScoresFromTokenScores:
    """Tests for the raw log-prob summation path."""

    def test_returns_sum_of_log_probs(self, alphanovo_model: AlphaNovo):
        """Score equals the sum of per-token log-probs (not the average)."""
        alphabet = alphanovo_model.alphabet
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()

        # predictions: (batch=1, beams=1, seq_len_with_bos)
        predictions = torch.tensor([[[alphabet.cls_idx, *aa_indices]]])

        # Build per-step logits where the correct token gets a known score.
        # We use one-hot-ish logits so log_softmax gives a predictable value.
        logits_per_step = []
        for token_id in aa_indices:
            logits = torch.full((1, alphabet.vocab_size), -10.0)
            logits[0, token_id] = 5.0
            logits_per_step.append(logits)

        gen_output = {"scores": tuple(logits_per_step)}

        scores = alphanovo_model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=predictions,
            batch_size=1,
        )

        # Manually compute expected sum of log-probs
        expected = 0.0
        for step, token_id in enumerate(aa_indices):
            lp = functional.log_softmax(logits_per_step[step], dim=-1)
            expected += lp[0, token_id].item()

        assert scores.shape == (1,)
        assert abs(scores[0].item() - expected) < 1e-5

    def test_not_length_normalized(self, alphanovo_model: AlphaNovo):
        """Longer sequences get lower (more negative) scores, not averaged."""
        alphabet = alphanovo_model.alphabet
        aa = alphabet.vanilla_aa_indices[0].item()

        short_len = 3
        long_len = 6

        def _score_for_length(length):
            predictions = torch.tensor([[[alphabet.cls_idx] + [aa] * length]])
            logits = torch.full((1, alphabet.vocab_size), -10.0)
            logits[0, aa] = 5.0
            gen_output = {"scores": tuple(logits.clone() for _ in range(length))}
            return alphanovo_model._compute_sequence_scores_from_token_scores(
                gen_output=gen_output,
                predictions=predictions,
                batch_size=1,
            )

        short_score = _score_for_length(short_len)
        long_score = _score_for_length(long_len)

        # Since log-probs are negative and we sum (not average), longer = more negative
        ratio = long_score[0].item() / short_score[0].item()
        assert abs(ratio - long_len / short_len) < 1e-5

    def test_padding_positions_ignored(self, alphanovo_model: AlphaNovo):
        """Padding tokens contribute 0 to the sum."""
        alphabet = alphanovo_model.alphabet
        aa = alphabet.vanilla_aa_indices[:2].tolist()

        # Sequence with 2 real tokens, padded to length 4 (including BOS)
        predictions = torch.tensor([[[alphabet.cls_idx, aa[0], aa[1], alphabet.padding_idx]]])

        # Provide 3 steps of logits (for positions after BOS)
        logits_per_step = []
        for i in range(3):
            logits = torch.full((1, alphabet.vocab_size), -10.0)
            if i < 2:
                logits[0, aa[i]] = 5.0
            else:
                logits[0, alphabet.padding_idx] = 5.0
            logits_per_step.append(logits)

        gen_output = {"scores": tuple(logits_per_step)}

        score_with_pad = alphanovo_model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=predictions,
            batch_size=1,
        )

        # Score from just the 2 real tokens
        predictions_no_pad = torch.tensor([[[alphabet.cls_idx, aa[0], aa[1]]]])
        logits_no_pad = logits_per_step[:2]
        gen_output_no_pad = {"scores": tuple(logits_no_pad)}

        score_no_pad = alphanovo_model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output_no_pad,
            predictions=predictions_no_pad,
            batch_size=1,
        )

        assert abs(score_with_pad[0].item() - score_no_pad[0].item()) < 1e-5

    def test_raises_without_token_scores(self, alphanovo_model: AlphaNovo):
        """Raises ValueError when gen_output has no token-level scores."""
        predictions = torch.tensor([[[alphanovo_model.alphabet.cls_idx, 5]]])
        gen_output_none = {"scores": None}
        gen_output_empty = {"scores": ()}

        with pytest.raises(ValueError):
            alphanovo_model._compute_sequence_scores_from_token_scores(
                gen_output=gen_output_none, predictions=predictions, batch_size=1
            )
        with pytest.raises(ValueError):
            alphanovo_model._compute_sequence_scores_from_token_scores(
                gen_output=gen_output_empty, predictions=predictions, batch_size=1
            )

    def test_multi_beam(self, alphanovo_model: AlphaNovo):
        """Correctly handles multiple beams per spectrum."""
        alphabet = alphanovo_model.alphabet
        aa = alphabet.vanilla_aa_indices[:4].tolist()

        # 1 spectrum, 2 beams, different sequences
        predictions = torch.tensor(
            [
                [
                    [alphabet.cls_idx, aa[0], aa[1], alphabet.padding_idx],
                    [alphabet.cls_idx, aa[2], aa[3], alphabet.padding_idx],
                ]
            ]
        )

        # 3 decoding steps (after BOS), 2 flat sequences
        logits_per_step = []
        for step in range(3):
            logits = torch.full((2, alphabet.vocab_size), -10.0)
            if step < 2:
                logits[0, aa[step]] = 5.0
                logits[1, aa[step + 2]] = 5.0
            else:
                logits[:, alphabet.padding_idx] = 5.0
            logits_per_step.append(logits)

        gen_output = {"scores": tuple(logits_per_step)}

        scores = alphanovo_model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=predictions,
            batch_size=1,
        )

        assert scores.shape == (2,)
        # Both beams have 2 real tokens with the same logit structure
        assert abs(scores[0].item() - scores[1].item()) < 1e-5


class TestComputeBeamConfidence:
    """Tests for the full confidence pipeline (log-prob sum -> exp -> penalty)."""

    def test_confidence_is_product_of_token_probs(self, alphanovo_model: AlphaNovo):
        """Confidence equals exp(sum(log_probs)), i.e. the product of token probabilities."""
        alphabet = alphanovo_model.alphabet
        num_beams = alphanovo_model.generation_config.num_return_sequences
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()

        # predictions: (batch=1, num_beams, seq_len)
        beam_seq = [alphabet.cls_idx, *aa_indices]
        predictions = torch.tensor([[beam_seq] * num_beams])

        # Use uniform logits so each token prob = 1/vocab_size.
        # Flat batch dim = num_beams (1 spectrum * num_beams beams).
        logits_per_step = []
        for _ in aa_indices:
            logits = torch.zeros(num_beams, alphabet.vocab_size)
            logits_per_step.append(logits)

        gen_output = {"scores": tuple(logits_per_step)}

        # Compute a matching precursor m/z from the predicted tokens so no penalty is applied.
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursors = torch.tensor([[calc_mz.item() * charge, charge, calc_mz.item()]])

        conf, beam_margin, beam_entropy = alphanovo_model._compute_beam_confidence(
            gen_output=gen_output,
            batch_size=1,
            precursors=precursors,
            predictions=predictions,
        )

        # With uniform logits, each token prob = 1/V, product = (1/V)^n_tokens
        vocab_size = alphabet.vocab_size
        expected_conf = (1.0 / vocab_size) ** len(aa_indices)

        assert conf.shape == (1, num_beams)
        assert abs(conf[0, 0].item() - expected_conf) < 1e-5

        # Beam features should be available when num_return_sequences >= 2
        if num_beams >= 2:
            assert beam_margin is not None
            assert beam_entropy is not None
            assert beam_margin.shape == (1,)
            assert beam_entropy.shape == (1,)

    def test_precursor_mismatch_applies_penalty(self, alphanovo_model: AlphaNovo):
        """Confidence is penalized by 1.0 when precursor mass doesn't match."""
        alphabet = alphanovo_model.alphabet
        num_beams = alphanovo_model.generation_config.num_return_sequences
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()

        beam_seq = [alphabet.cls_idx, *aa_indices]
        predictions = torch.tensor([[beam_seq] * num_beams])

        logits_per_step = []
        for _ in aa_indices:
            logits = torch.zeros(num_beams, alphabet.vocab_size)
            logits_per_step.append(logits)

        gen_output = {"scores": tuple(logits_per_step)}

        # Deliberately wrong precursor mass
        precursors = torch.tensor([[99999.0, 1.0, 99999.0]])

        conf, _, _ = alphanovo_model._compute_beam_confidence(
            gen_output=gen_output,
            batch_size=1,
            precursors=precursors,
            predictions=predictions,
        )

        # exp(sum_log_probs) - 1.0 penalty
        vocab_size = alphabet.vocab_size
        raw_conf = (1.0 / vocab_size) ** len(aa_indices)
        expected_conf = raw_conf - 1.0

        assert conf.shape == (1, num_beams)
        assert abs(conf[0, 0].item() - expected_conf) < 1e-5


class TestComputePrecursorMatchMask:
    """Tests for isotope-aware precursor m/z matching."""

    def test_exact_mass_match(self, alphanovo_model: AlphaNovo):
        """Peptide whose calculated m/z equals the precursor should match."""
        alphabet = alphanovo_model.alphabet
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursors = torch.tensor([[0.0, charge, calc_mz.item()]])

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors)

        assert mask.shape == (1, 1)
        assert mask[0, 0].item() is True

    def test_wrong_mass_no_match(self, alphanovo_model: AlphaNovo):
        """Wildly wrong precursor m/z should not match."""
        alphabet = alphanovo_model.alphabet
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        precursors = torch.tensor([[0.0, 1.0, 99999.0]])

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors)

        assert mask.shape == (1, 1)
        assert mask[0, 0].item() is False

    def test_multi_beam_mixed(self, alphanovo_model: AlphaNovo):
        """With two beams, one matching and one not, mask reflects both."""
        alphabet = alphanovo_model.alphabet
        aa1 = alphabet.vanilla_aa_indices[:3].tolist()
        aa2 = alphabet.vanilla_aa_indices[3:6].tolist()
        seq1 = [alphabet.cls_idx, *aa1]
        seq2 = [alphabet.cls_idx, *aa2]

        max_len = max(len(seq1), len(seq2))
        seq1_padded = seq1 + [alphabet.padding_idx] * (max_len - len(seq1))
        seq2_padded = seq2 + [alphabet.padding_idx] * (max_len - len(seq2))

        predictions = torch.tensor([[seq1_padded, seq2_padded]])

        charge = 2.0
        calc_mz_seq1 = alphabet.calc_mass_batch_from_tokens(torch.tensor([seq1_padded]), torch.tensor([charge]))
        precursors = torch.tensor([[0.0, charge, calc_mz_seq1.item()]])

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors)

        assert mask.shape == (1, 2)
        assert mask[0, 0].item() is True
        assert mask[0, 1].item() is False

    def test_batch_dimension(self, alphanovo_model: AlphaNovo):
        """Mask is computed independently per batch element."""
        alphabet = alphanovo_model.alphabet
        aa1 = alphabet.vanilla_aa_indices[:3].tolist()
        aa2 = alphabet.vanilla_aa_indices[3:6].tolist()
        seq1 = [alphabet.cls_idx, *aa1]
        seq2 = [alphabet.cls_idx, *aa2]

        max_len = max(len(seq1), len(seq2))
        seq1_padded = seq1 + [alphabet.padding_idx] * (max_len - len(seq1))
        seq2_padded = seq2 + [alphabet.padding_idx] * (max_len - len(seq2))

        predictions = torch.tensor([[seq1_padded], [seq2_padded]])

        charge = 2.0
        calc_mz1 = alphabet.calc_mass_batch_from_tokens(torch.tensor([seq1_padded]), torch.tensor([charge]))
        calc_mz2 = alphabet.calc_mass_batch_from_tokens(torch.tensor([seq2_padded]), torch.tensor([charge]))
        precursors = torch.tensor(
            [
                [0.0, charge, calc_mz1.item()],
                [0.0, charge, calc_mz2.item()],
            ]
        )

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors)

        assert mask.shape == (2, 1)
        assert mask[0, 0].item() is True
        assert mask[1, 0].item() is True
