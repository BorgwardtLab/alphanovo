"""Tests for sequence-level confidence score computation.

The constrained/beam path computes confidence as the **geometric mean** of
per-token probabilities: ``_compute_sequence_scores_from_token_scores`` recovers
the selected-token log-probabilities via ``compute_transition_scores`` and returns
their mean over non-pad positions, and ``_compute_beam_confidence`` exponentiates
that mean (``exp(mean log p) = (∏ p)^(1/L)``) before subtracting a penalty of 1.0
for any beam whose mass falls outside the precursor isolation window. The greedy
path (``_autoregressive_greedy_decode``) deliberately uses the arithmetic mean
instead and is covered elsewhere.
"""

import pytest
import torch
from alphabase.constants.atom import MASS_ISOTOPE, MASS_PROTON
from torch.nn import functional
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.errors import IsolationWindowInvalid, IsolationWindowMissing
from alphanovo.model.alphanovo import AlphaNovo


def _onehot_logits(vocab_size: int, token_id: int, n_rows: int = 1) -> torch.Tensor:
    """Logits that place almost all probability mass on ``token_id``."""
    logits = torch.full((n_rows, vocab_size), -10.0)
    logits[:, token_id] = 5.0
    return logits


def _expected_mean_log_prob(logits_per_step: list[torch.Tensor], token_ids: list[int]) -> float:
    """Arithmetic mean of the selected tokens' log-probabilities under log_softmax."""
    log_probs = []
    for logits, token_id in zip(logits_per_step, token_ids, strict=True):
        lp = functional.log_softmax(logits, dim=-1)
        log_probs.append(lp[0, token_id].item())
    return sum(log_probs) / len(log_probs)


def test_greedy_decode_requires_isolation_windows_in_window_mode(greedy_alphanovo_model: AlphaNovo):
    """Greedy validation decode follows the same window-mode contract as constrained decode."""
    model = greedy_alphanovo_model
    model.precursor_match_mode = "window"
    batch = {
        "spectra": torch.zeros(1, 2, 2),
        "precursors": torch.tensor([[0.0, 2.0, 500.0]]),
        "gt_tokens": None,
        "spec_idx": torch.tensor([0]),
    }

    with pytest.raises(IsolationWindowMissing, match="batch carries no isolation windows"):
        model._autoregressive_greedy_decode(
            BaseModelOutput(last_hidden_state=torch.zeros(1, 1, 1)),
            torch.ones(1, 1, dtype=torch.bool),
            batch,
            decode_direction=model.decode_direction,
        )


def test_greedy_decode_rejects_malformed_isolation_windows(greedy_alphanovo_model: AlphaNovo):
    """Greedy decode validates window values, not just presence, before scoring.

    A NaN row (missing/partial window) or an infinite value would otherwise flow into
    ``InferenceOutput`` and reach dataset metrics as a silent non-match.
    """
    model = greedy_alphanovo_model
    model.precursor_match_mode = "window"
    base_batch = {
        "spectra": torch.zeros(1, 2, 2),
        "precursors": torch.tensor([[0.0, 2.0, 500.0]]),
        "gt_tokens": None,
        "spec_idx": torch.tensor([0]),
    }

    with pytest.raises(IsolationWindowMissing, match="must not contain NaN"):
        model._autoregressive_greedy_decode(
            BaseModelOutput(last_hidden_state=torch.zeros(1, 1, 1)),
            torch.ones(1, 1, dtype=torch.bool),
            {**base_batch, "isolation_windows": torch.tensor([[500.0, float("nan"), 0.5]])},
            decode_direction=model.decode_direction,
        )

    with pytest.raises(IsolationWindowInvalid, match="must not contain infinite"):
        model._autoregressive_greedy_decode(
            BaseModelOutput(last_hidden_state=torch.zeros(1, 1, 1)),
            torch.ones(1, 1, dtype=torch.bool),
            {**base_batch, "isolation_windows": torch.tensor([[500.0, float("inf"), 0.5]])},
            decode_direction=model.decode_direction,
        )


def test_ppm_mode_ignores_malformed_isolation_windows(greedy_alphanovo_model: AlphaNovo):
    model = greedy_alphanovo_model
    model.precursor_match_mode = "ppm"
    isolation_windows = torch.tensor([[500.0, float("nan"), 0.5]])
    batch = {
        "spectra": torch.zeros(1, 2, 2),
        "isolation_windows": isolation_windows,
    }

    assert model._resolve_isolation_windows(batch) is isolation_windows


class TestComputeSequenceScoresFromTokenScores:
    """Tests for the mean-log-probability computation."""

    def test_returns_mean_log_prob(self, greedy_alphanovo_model: AlphaNovo):
        """Score equals the mean of the selected tokens' log-probabilities."""
        model = greedy_alphanovo_model
        alphabet = model.alphabet
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()

        sequences = torch.tensor([[alphabet.cls_idx, *aa_indices]])
        predictions = sequences.unsqueeze(1)  # (batch=1, beams=1, seq_len)

        logits_per_step = [_onehot_logits(alphabet.vocab_size, token_id) for token_id in aa_indices]
        gen_output = {"scores": tuple(logits_per_step), "sequences": sequences}

        scores, token_probs = model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=predictions,
            batch_size=1,
        )

        expected = _expected_mean_log_prob(logits_per_step, aa_indices)
        assert scores.shape == (1,)
        assert abs(scores[0].item() - expected) < 1e-5
        assert token_probs.shape == sequences.shape
        assert torch.isnan(token_probs[0, 0])
        assert torch.allclose(
            token_probs[0, 1:].log(),
            torch.tensor(
                [
                    functional.log_softmax(step, dim=-1)[0, tok]
                    for step, tok in zip(logits_per_step, aa_indices, strict=True)
                ]
            ),
            atol=1e-5,
        )

    def test_ignores_padding(self, greedy_alphanovo_model: AlphaNovo):
        """Padding tokens are excluded from both the sum and the token count."""
        model = greedy_alphanovo_model
        alphabet = model.alphabet
        aa = alphabet.vanilla_aa_indices[:2].tolist()

        sequences = torch.tensor([[alphabet.cls_idx, aa[0], aa[1], alphabet.padding_idx]])
        predictions = sequences.unsqueeze(1)
        logits_per_step = [
            _onehot_logits(alphabet.vocab_size, aa[0]),
            _onehot_logits(alphabet.vocab_size, aa[1]),
            _onehot_logits(alphabet.vocab_size, alphabet.padding_idx),
        ]
        gen_output = {"scores": tuple(logits_per_step), "sequences": sequences}
        score_with_pad, _ = model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=predictions,
            batch_size=1,
        )

        sequences_no_pad = torch.tensor([[alphabet.cls_idx, aa[0], aa[1]]])
        gen_output_no_pad = {"scores": tuple(logits_per_step[:2]), "sequences": sequences_no_pad}
        score_no_pad, _ = model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output_no_pad,
            predictions=sequences_no_pad.unsqueeze(1),
            batch_size=1,
        )

        assert abs(score_with_pad[0].item() - score_no_pad[0].item()) < 1e-5

    def test_ignores_eos_filler_after_first_eos(self, greedy_alphanovo_model: AlphaNovo):
        """Filler tokens beyond the first EOS do not enter the token count.

        Beam search pads finished hypotheses to the batch's longest generation, and
        that filler can be EOS tokens rather than padding. Counting it shrinks the
        mean log-probability toward zero and inflates the exponentiated confidence.
        """
        model = greedy_alphanovo_model
        alphabet = model.alphabet
        aa = alphabet.vanilla_aa_indices[:2].tolist()

        def soft_logits(token_id: int, strength: float) -> torch.Tensor:
            logits = torch.full((1, alphabet.vocab_size), -1.0)
            logits[:, token_id] = strength
            return logits

        real_tokens = [aa[0], aa[1], alphabet.eos_idx]
        sequences = torch.tensor([[alphabet.cls_idx, *real_tokens, alphabet.eos_idx, alphabet.eos_idx]])
        # Filler steps carry a different log-probability than the real tokens so an
        # implementation that averages over them produces a visibly different mean.
        logits_per_step = [
            *[soft_logits(token_id, 2.0) for token_id in real_tokens],
            soft_logits(alphabet.eos_idx, 8.0),
            soft_logits(alphabet.eos_idx, 8.0),
        ]
        gen_output = {"scores": tuple(logits_per_step), "sequences": sequences}

        score_with_filler, filler_token_probs = model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=sequences.unsqueeze(1),
            batch_size=1,
        )

        expected = _expected_mean_log_prob(logits_per_step[: len(real_tokens)], real_tokens)
        assert abs(score_with_filler[0].item() - expected) < 1e-4
        assert torch.isnan(filler_token_probs[0, -2:]).all()

    def test_independent_per_row_scores(self, alphanovo_model: AlphaNovo):
        """Each beam's score is gathered from its own row with its own probabilities.

        Uses the two-beam ``alphanovo_model`` fixture. Beam 0 confidently picks
        ``token_a`` while beam 1 picks a different ``token_b`` at a lower confidence,
        so distinct tokens and distinct per-row logits would yield wrong scores under
        any cross-row gathering or broadcasting bug.
        """
        alphabet = alphanovo_model.alphabet
        token_a, token_b = alphabet.vanilla_aa_indices[:2].tolist()

        n_steps = 2
        seq_a = [alphabet.cls_idx] + [token_a] * n_steps
        seq_b = [alphabet.cls_idx] + [token_b] * n_steps
        sequences = torch.tensor([seq_a, seq_b])
        predictions = sequences.unsqueeze(0)  # (batch=1, n=2, seq_len)

        logits_per_step = []
        for _ in range(n_steps):
            logits = torch.zeros(2, alphabet.vocab_size)
            logits[0, token_a] = 4.0  # beam 0: high confidence
            logits[1, token_b] = 1.0  # beam 1: lower confidence
            logits_per_step.append(logits)
        gen_output = {"scores": tuple(logits_per_step), "sequences": sequences}

        scores, _ = alphanovo_model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=predictions,
            batch_size=1,
        )

        expected = []
        for row, token_id in ((0, token_a), (1, token_b)):
            step_log_probs = [functional.log_softmax(step[row], dim=-1)[token_id].item() for step in logits_per_step]
            expected.append(sum(step_log_probs) / len(step_log_probs))

        assert scores.shape == (2,)
        assert abs(scores[0].item() - expected[0]) < 1e-5
        assert abs(scores[1].item() - expected[1]) < 1e-5
        # Confidences genuinely differ -- this is not merely a shape check.
        assert abs(scores[0].item() - scores[1].item()) > 1e-2

    @pytest.mark.parametrize(
        ("case", "match"),
        [
            ("no_scores", "token-level scores"),
            ("empty_scores", "token-level scores"),
            ("no_sequences", "sequences"),
        ],
    )
    def test_raises_on_incomplete_gen_output(self, greedy_alphanovo_model: AlphaNovo, case: str, match: str):
        """Missing token scores or sequences both fail loudly."""
        model = greedy_alphanovo_model
        predictions = torch.tensor([[[model.alphabet.cls_idx, 5]]])
        sequences = torch.tensor([[model.alphabet.cls_idx, 5]])
        valid_scores = (torch.zeros(1, model.alphabet.vocab_size),)
        gen_output = {
            "no_scores": {"scores": None, "sequences": sequences},
            "empty_scores": {"scores": (), "sequences": sequences},
            "no_sequences": {"scores": valid_scores, "sequences": None},
        }[case]

        with pytest.raises(ValueError, match=match):
            model._compute_sequence_scores_from_token_scores(
                gen_output=gen_output, predictions=predictions, batch_size=1
            )


class TestComputeBeamConfidence:
    """Tests for the full confidence pipeline (geometric mean -> precursor penalty)."""

    def test_confidence_is_geometric_mean_without_penalty(self, alphanovo_model: AlphaNovo):
        """Confidence equals exp(mean log p), the geometric mean, when the precursor matches."""
        alphabet = alphanovo_model.alphabet
        num_return_sequences = alphanovo_model.generation_config.num_return_sequences
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        sequences = torch.tensor([beam_seq] * num_return_sequences)
        predictions = sequences.unsqueeze(0)
        logits_per_step = [
            _onehot_logits(alphabet.vocab_size, token_id, n_rows=num_return_sequences) for token_id in aa_indices
        ]
        gen_output = {"scores": tuple(logits_per_step), "sequences": sequences}

        # Matching precursor m/z for every beam so no penalty is applied.
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursors = torch.tensor([[calc_mz.item() * charge, charge, calc_mz.item()]])

        conf, token_probs = alphanovo_model._compute_beam_confidence(
            gen_output=gen_output,
            batch_size=1,
            precursors=precursors,
            predictions=predictions,
            isolation_windows=torch.tensor([[calc_mz.item(), 0.1, 0.1]]),
        )

        expected = torch.tensor(_expected_mean_log_prob(logits_per_step, aa_indices)).exp().item()
        assert conf.shape == (1, num_return_sequences)
        assert abs(conf[0, 0].item() - expected) < 1e-5
        assert token_probs.shape == predictions.shape
        assert torch.isnan(token_probs[0, :, 0]).all()

    def test_precursor_mismatch_applies_penalty(self, alphanovo_model: AlphaNovo):
        """Confidence is penalized by 1.0 when the precursor mass does not match."""
        alphabet = alphanovo_model.alphabet
        num_return_sequences = alphanovo_model.generation_config.num_return_sequences
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        sequences = torch.tensor([beam_seq] * num_return_sequences)
        predictions = sequences.unsqueeze(0)
        logits_per_step = [
            _onehot_logits(alphabet.vocab_size, token_id, n_rows=num_return_sequences) for token_id in aa_indices
        ]
        gen_output = {"scores": tuple(logits_per_step), "sequences": sequences}

        # Deliberately wrong precursor mass for every beam.
        precursors = torch.tensor([[99999.0, 1.0, 99999.0]])

        conf, _ = alphanovo_model._compute_beam_confidence(
            gen_output=gen_output,
            batch_size=1,
            precursors=precursors,
            predictions=predictions,
            isolation_windows=torch.tensor([[99999.0, 0.1, 0.1]]),
        )

        expected = torch.tensor(_expected_mean_log_prob(logits_per_step, aa_indices)).exp().item() - 1.0
        assert conf.shape == (1, num_return_sequences)
        assert abs(conf[0, 0].item() - expected) < 1e-5


class TestSortPredictionsByConfidence:
    """Tests for adjusted-confidence beam ordering."""

    def test_highest_adjusted_confidence_becomes_first_beam(self, alphanovo_model: AlphaNovo):
        """Predictions are sorted with the highest adjusted confidence first."""
        predictions = torch.tensor([[[1, 2, 3], [4, 5, 6]]])
        conf = torch.tensor([[-0.25, 0.10]])
        token_scores = torch.tensor([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]])

        sorted_predictions, sorted_conf, sorted_token_scores = alphanovo_model._sort_predictions_by_confidence(
            predictions, conf, token_scores
        )

        assert torch.allclose(sorted_conf, torch.tensor([[0.10, -0.25]]))
        assert torch.equal(sorted_predictions, torch.tensor([[[4, 5, 6], [1, 2, 3]]]))
        assert torch.allclose(sorted_token_scores, torch.tensor([[[0.4, 0.5, 0.6], [0.1, 0.2, 0.3]]]))


class TestComputePrecursorMatchMask:
    """Tests for isotope-aware precursor isolation window matching."""

    @pytest.mark.parametrize(
        ("match_mode", "isotope_error_range", "expected_match"),
        [("window", (0, 1), True), ("ppm", (0, 0), False)],
    )
    def test_ppm_mode_is_stricter_than_isolation_window(
        self, alphanovo_model: AlphaNovo, match_mode, isotope_error_range, expected_match
    ):
        """A peptide 0.4 m/z inside the isolation window matches in window mode but not under tight ppm."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.precursor_match_mode = match_mode
        alphanovo_model.precursor_mass_tol = 1.0
        alphanovo_model.isotope_error_range = isotope_error_range
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursor_mz = calc_mz.item() + 0.4
        precursor_mass = (precursor_mz - MASS_PROTON) * charge
        precursors = torch.tensor([[precursor_mass, charge, precursor_mz]])

        mask = alphanovo_model._compute_precursor_match_mask(
            predictions, precursors, torch.tensor([[precursor_mz, 0.7, 0.7]])
        )

        assert mask[0, 0].item() is expected_match

    def test_per_spectrum_window_overrides_precursor_mz(self, alphanovo_model: AlphaNovo):
        """A per-spectrum window supplies both the center (target m/z) and the offsets, so it can
        match a peptide the (bogus) precursor m/z alone would not, and reject one outside it."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.precursor_match_mode = "window"
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]
        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge])).item()
        match = alphanovo_model._compute_precursor_match_mask

        # Per-spectrum target m/z is used in place of the (bogus) precursor m/z.
        on_target = torch.tensor([[calc_mz, 0.05, 0.05]])
        assert match(predictions, torch.tensor([[0.0, charge, 99999.0]]), on_target)[0, 0].item() is True
        # Tight per-spectrum offsets reject a peptide just outside the window.
        near = torch.tensor([[0.0, charge, calc_mz + 0.8]])
        assert match(predictions, near, torch.tensor([[calc_mz + 0.8, 0.1, 0.1]]))[0, 0].item() is False

    def test_isotope_adjusted_isolation_window_matches(self, alphanovo_model: AlphaNovo):
        """A peptide inside an isotope-shifted isolation window should match."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.precursor_match_mode = "window"
        alphanovo_model.isotope_error_range = (0, 1)
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursor_mz = calc_mz.item() + float(MASS_ISOTOPE) / charge
        precursors = torch.tensor([[0.0, charge, precursor_mz]])

        mask = alphanovo_model._compute_precursor_match_mask(
            predictions, precursors, torch.tensor([[precursor_mz, 0.1, 0.1]])
        )

        assert mask.shape == (1, 1)
        assert mask[0, 0].item() is True

    def test_multi_beam_mixed(self, alphanovo_model: AlphaNovo):
        """With two beams, one matching and one not, mask reflects both."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.precursor_match_mode = "window"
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

        mask = alphanovo_model._compute_precursor_match_mask(
            predictions, precursors, torch.tensor([[calc_mz_seq1.item(), 0.1, 0.1]])
        )

        assert mask.shape == (1, 2)
        assert mask[0, 0].item() is True
        assert mask[0, 1].item() is False
