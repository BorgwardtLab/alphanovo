"""Tests for sequence-level confidence score computation.

The constrained/beam path computes confidence as the **geometric mean** of
per-token probabilities: ``_compute_sequence_scores_from_token_scores`` recovers
the selected-token log-probabilities via ``compute_transition_scores`` and returns
their mean over non-pad positions, and ``_compute_beam_confidence`` exponentiates
that mean (``exp(mean log p) = (∏ p)^(1/L)``) before subtracting a penalty of 1.0
for any beam whose mass does not match the precursor. The greedy path
(``_autoregressive_greedy_decode``) deliberately uses the arithmetic mean instead
and is covered elsewhere.
"""

import pytest
import torch
from alphabase.constants.atom import MASS_ISOTOPE, MASS_PROTON
from torch.nn import functional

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

        scores = model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=predictions,
            batch_size=1,
        )

        expected = _expected_mean_log_prob(logits_per_step, aa_indices)
        assert scores.shape == (1,)
        assert abs(scores[0].item() - expected) < 1e-5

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
        score_with_pad = model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=predictions,
            batch_size=1,
        )

        sequences_no_pad = torch.tensor([[alphabet.cls_idx, aa[0], aa[1]]])
        gen_output_no_pad = {"scores": tuple(logits_per_step[:2]), "sequences": sequences_no_pad}
        score_no_pad = model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output_no_pad,
            predictions=sequences_no_pad.unsqueeze(1),
            batch_size=1,
        )

        assert abs(score_with_pad[0].item() - score_no_pad[0].item()) < 1e-5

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

        scores = alphanovo_model._compute_sequence_scores_from_token_scores(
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

    def test_raises_without_token_scores(self, greedy_alphanovo_model: AlphaNovo):
        """Raises when gen_output has no token-level scores."""
        model = greedy_alphanovo_model
        predictions = torch.tensor([[[model.alphabet.cls_idx, 5]]])
        sequences = torch.tensor([[model.alphabet.cls_idx, 5]])

        for token_scores in (None, ()):
            with pytest.raises(ValueError, match="token-level scores"):
                model._compute_sequence_scores_from_token_scores(
                    gen_output={"scores": token_scores, "sequences": sequences},
                    predictions=predictions,
                    batch_size=1,
                )

    def test_raises_without_sequences(self, greedy_alphanovo_model: AlphaNovo):
        """Raises when gen_output has scores but no sequences."""
        model = greedy_alphanovo_model
        predictions = torch.tensor([[[model.alphabet.cls_idx, 5]]])
        gen_output = {"scores": (torch.zeros(1, model.alphabet.vocab_size),), "sequences": None}

        with pytest.raises(ValueError, match="sequences"):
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

        conf = alphanovo_model._compute_beam_confidence(
            gen_output=gen_output,
            batch_size=1,
            precursors=precursors,
            predictions=predictions,
        )

        expected = torch.tensor(_expected_mean_log_prob(logits_per_step, aa_indices)).exp().item()
        assert conf.shape == (1, num_return_sequences)
        assert abs(conf[0, 0].item() - expected) < 1e-5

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

        conf = alphanovo_model._compute_beam_confidence(
            gen_output=gen_output,
            batch_size=1,
            precursors=precursors,
            predictions=predictions,
        )

        expected = torch.tensor(_expected_mean_log_prob(logits_per_step, aa_indices)).exp().item() - 1.0
        assert conf.shape == (1, num_return_sequences)
        assert abs(conf[0, 0].item() - expected) < 1e-5

    def test_raw_sequence_scores_match_unconstrained_decoder(self, alphanovo_model: AlphaNovo, create_test_batch):
        """Raw scoring gathers log-probabilities from decoder logits before generation processors."""
        alphabet = alphanovo_model.alphabet
        batch = create_test_batch(batch_size=1, n_peaks=10)
        aa_indices = alphabet.vanilla_aa_indices[:2].tolist()
        prediction = torch.tensor(
            [[[alphabet.cls_idx, *aa_indices, alphabet.eos_idx, alphabet.padding_idx]]],
            dtype=torch.long,
        )

        alphanovo_model.eval()
        with torch.no_grad():
            context = alphanovo_model._get_context(batch)
            encoder_outputs, encoder_attention_mask, encoder_mz = alphanovo_model.encode_inputs(
                batch["spectra"],
                context=context,
                peak_features=batch.get("peak_features"),
            )
            scores = alphanovo_model._compute_raw_sequence_scores(
                encoder_outputs=encoder_outputs,
                encoder_attention_mask=encoder_attention_mask,
                precursors=batch["precursors"],
                predictions=prediction,
                context=context,
                encoder_mz=encoder_mz,
            )

            decoder_input = prediction.reshape(1, -1)[:, :-1]
            target_tokens = prediction.reshape(1, -1)[:, 1:]
            logits, _ = alphanovo_model.decoder(
                decoder_input,
                batch["precursors"],
                encoder_outputs.last_hidden_state,
                encoder_attention_mask,
                encoder_mz,
                context=context,
            )
            log_probs = functional.log_softmax(logits[:, 1:, :], dim=-1)
            expected = log_probs.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
            expected = expected.masked_fill(target_tokens == alphabet.padding_idx, 0.0).sum(dim=1)

        assert scores.shape == (1, 1)
        assert torch.allclose(scores.squeeze(), expected.squeeze(), atol=1e-6)

    def test_beam_confidence_uses_raw_sequence_scores_when_provided(self, alphanovo_model: AlphaNovo):
        """Provided raw sequence scores bypass generation-processed logits."""
        alphabet = alphanovo_model.alphabet
        num_beams = alphanovo_model.generation_config.num_return_sequences
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]
        predictions = torch.tensor([[beam_seq] * num_beams])

        logits_per_step = []
        for _ in aa_indices:
            logits = torch.full((num_beams, alphabet.vocab_size), -100.0)
            logits[:, alphabet.padding_idx] = 100.0
            logits_per_step.append(logits)
        gen_output = {"scores": tuple(logits_per_step)}

        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursors = torch.tensor([[0.0, charge, calc_mz.item()]])
        sequence_scores = torch.full((1, num_beams), torch.log(torch.tensor(0.25)).item())

        conf = alphanovo_model._compute_beam_confidence(
            gen_output=gen_output,
            batch_size=1,
            precursors=precursors,
            predictions=predictions,
            sequence_scores=sequence_scores,
        )

        assert torch.allclose(conf, torch.full((1, num_beams), 0.25), atol=1e-6)

    def test_beam_confidence_rejects_misaligned_raw_sequence_scores(self, alphanovo_model: AlphaNovo):
        """Raw sequence scores must align with the generated beam tensor."""
        alphabet = alphanovo_model.alphabet
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]
        predictions = torch.tensor([[beam_seq] * alphanovo_model.generation_config.num_return_sequences])
        gen_output = {"scores": tuple(torch.zeros(2, alphabet.vocab_size) for _ in aa_indices)}
        precursors = torch.tensor([[0.0, 2.0, 500.0]])

        with pytest.raises(ValueError, match="sequence_scores must have shape"):
            alphanovo_model._compute_beam_confidence(
                gen_output=gen_output,
                batch_size=1,
                precursors=precursors,
                predictions=predictions,
                sequence_scores=torch.zeros(1, 1),
            )


class TestSortPredictionsByConfidence:
    """Tests for adjusted-confidence beam ordering."""

    def test_highest_adjusted_confidence_becomes_first_beam(self, alphanovo_model: AlphaNovo):
        """Predictions are sorted with the highest adjusted confidence first."""
        predictions = torch.tensor([[[1, 2, 3], [4, 5, 6]]])
        conf = torch.tensor([[-0.25, 0.10]])

        sorted_predictions, sorted_conf = alphanovo_model._sort_predictions_by_confidence(predictions, conf)

        assert torch.allclose(sorted_conf, torch.tensor([[0.10, -0.25]]))
        assert torch.equal(sorted_predictions, torch.tensor([[[4, 5, 6], [1, 2, 3]]]))


class TestComputePrecursorMatchMask:
    """Tests for isotope-aware precursor isolation window matching."""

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

    def test_outside_ppm_tolerance_inside_isolation_window_matches(self, alphanovo_model: AlphaNovo):
        """Peptides inside the isolation window match even when outside ppm tolerance."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.precursor_mass_tol = 1.0
        alphanovo_model.isolation_window_width = 1.4
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursor_mz = calc_mz.item() + 0.4
        precursor_mass = (precursor_mz - MASS_PROTON) * charge
        precursors = torch.tensor([[precursor_mass, charge, precursor_mz]])

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors)

        assert mask.shape == (1, 1)
        assert mask[0, 0].item() is True

    def test_ppm_match_mode_rejects_outside_ppm_tolerance(self, alphanovo_model: AlphaNovo):
        """Ppm mode should be stricter than the physical isolation-window mode."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.precursor_match_mode = "ppm"
        alphanovo_model.precursor_mass_tol = 1.0
        alphanovo_model.isotope_error_range = (0, 0)
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursor_mz = calc_mz.item() + 0.4
        precursor_mass = (precursor_mz - MASS_PROTON) * charge
        precursors = torch.tensor([[precursor_mass, charge, precursor_mz]])

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors)

        assert mask[0, 0].item() is False

    def test_per_spectrum_isolation_target_mz_is_used(self, alphanovo_model: AlphaNovo):
        """Per-spectrum isolation windows use their target m/z instead of precursor_mz."""
        alphabet = alphanovo_model.alphabet
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursors = torch.tensor([[0.0, charge, 99999.0]])
        isolation_windows = torch.tensor([[calc_mz.item(), 0.05, 0.05]])

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors, isolation_windows)

        assert mask.shape == (1, 1)
        assert mask[0, 0].item() is True

    def test_per_spectrum_isolation_window_overrides_global_width(self, alphanovo_model: AlphaNovo):
        """Per-spectrum offsets control matching when provided."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.isolation_window_width = 2.0
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursors = torch.tensor([[0.0, charge, calc_mz.item() + 0.8]])
        isolation_windows = torch.tensor([[calc_mz.item() + 0.8, 0.1, 0.1]])

        alphanovo_model.precursor_match_mode = "fixed_window"
        global_mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors, isolation_windows)
        alphanovo_model.precursor_match_mode = "per_spectrum_window"
        per_spectrum_mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors, isolation_windows)

        assert global_mask[0, 0].item() is True
        assert per_spectrum_mask[0, 0].item() is False

    def test_none_match_mode_accepts_all_predictions(self, alphanovo_model: AlphaNovo):
        """None mode should disable precursor mismatch penalties."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.precursor_match_mode = "none"
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        precursors = torch.tensor([[0.0, 2.0, 1.0]])
        isolation_windows = torch.tensor([[1.0, 0.01, 0.01]])

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors, isolation_windows)

        assert mask[0, 0].item() is True

    def test_missing_per_spectrum_isolation_window_uses_global_fallback(self, alphanovo_model: AlphaNovo):
        """Rows with all missing isolation-window values should use the global window."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.isolation_window_width = 1.4
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursors = torch.tensor([[0.0, charge, calc_mz.item() + 0.6]])
        isolation_windows = torch.tensor([[float("nan"), float("nan"), float("nan")]])

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors, isolation_windows)

        assert mask[0, 0].item() is True

    def test_mixed_isolation_window_batch_uses_row_wise_fallback(self, alphanovo_model: AlphaNovo):
        """Finite and missing rows should be interpreted independently within one batch."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.isolation_window_width = 1.4
        alphanovo_model.isotope_error_range = (0, 0)
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq], [beam_seq]])
        charges = torch.tensor([2.0, 2.0])
        calc_mzs = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq, beam_seq]), charges)
        precursors = torch.tensor(
            [
                [0.0, charges[0].item(), calc_mzs[0].item() + 0.6],
                [0.0, charges[1].item(), calc_mzs[1].item() + 0.6],
            ]
        )
        isolation_windows = torch.tensor(
            [
                [calc_mzs[0].item() + 0.6, 0.1, 0.1],
                [float("nan"), float("nan"), float("nan")],
            ]
        )

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors, isolation_windows)

        assert mask[0, 0].item() is False
        assert mask[1, 0].item() is True

    def test_partial_missing_isolation_window_raises(self, alphanovo_model: AlphaNovo):
        """Rows with partial isolation-window metadata should fail before scoring."""
        alphabet = alphanovo_model.alphabet
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        precursors = torch.tensor([[0.0, 2.0, 500.0]])
        isolation_windows = torch.tensor([[500.0, float("nan"), 0.7]])

        with pytest.raises(ValueError, match="fully specified or fully missing"):
            alphanovo_model._compute_precursor_match_mask(predictions, precursors, isolation_windows)

    @pytest.mark.parametrize(
        ("isolation_windows", "match"),
        [
            (torch.tensor([[500.0, float("inf"), 0.7]]), "must not contain infinite values"),
            (torch.tensor([[500.0, -0.1, 0.7]]), "offsets must be non-negative"),
        ],
    )
    def test_malformed_runtime_isolation_window_values_raise(
        self,
        alphanovo_model: AlphaNovo,
        isolation_windows: torch.Tensor,
        match: str,
    ):
        """Runtime isolation-window tensors should reject malformed finite rows."""
        alphabet = alphanovo_model.alphabet
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        precursors = torch.tensor([[0.0, 2.0, 500.0]])

        with pytest.raises(ValueError, match=match):
            alphanovo_model._compute_precursor_match_mask(predictions, precursors, isolation_windows)

    @pytest.mark.parametrize("offset", [-0.7, 0.7])
    def test_isolation_window_boundaries_are_inclusive(self, alphanovo_model: AlphaNovo, offset: float):
        """Predicted m/z values exactly on either isolation boundary should match."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.isolation_window_width = 1.4
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursors = torch.tensor([[0.0, charge, calc_mz.item() - offset]])

        mask = alphanovo_model._compute_precursor_match_mask(predictions, precursors)

        assert mask.shape == (1, 1)
        assert mask[0, 0].item() is True

    def test_isotope_adjusted_isolation_window_matches(self, alphanovo_model: AlphaNovo):
        """A peptide inside an isotope-shifted isolation window should match."""
        alphabet = alphanovo_model.alphabet
        alphanovo_model.isolation_window_width = 0.2
        alphanovo_model.isotope_error_range = (0, 1)
        aa_indices = alphabet.vanilla_aa_indices[:3].tolist()
        beam_seq = [alphabet.cls_idx, *aa_indices]

        predictions = torch.tensor([[beam_seq]])
        charge = 2.0
        calc_mz = alphabet.calc_mass_batch_from_tokens(torch.tensor([beam_seq]), torch.tensor([charge]))
        precursor_mz = calc_mz.item() + float(MASS_ISOTOPE) / charge
        precursors = torch.tensor([[0.0, charge, precursor_mz]])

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
