"""Tests for AlphaNovo beam-search confidence scoring."""

from __future__ import annotations

import pytest
import torch

from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.scoring import MeanLogitsBeamScorer
from alphanovo.tokenizers import Alphabet


def _build_model(**kwargs) -> AlphaNovo:
    alphabet = Alphabet()
    torch.manual_seed(0)
    return AlphaNovo(alphabet=alphabet, **kwargs)


class TestMeanLogitsBeamScorer:
    """Unit tests for the custom beam scorer."""

    @pytest.fixture
    def scorer_params(self, alphabet):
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

    def test_initialization(self, scorer_params):
        scorer = MeanLogitsBeamScorer(**scorer_params)
        assert scorer.max_length == scorer_params["max_length"]
        assert scorer.pad_token_id == scorer_params["pad_token_id"]
        assert scorer.eos_token_id == scorer_params["eos_token_id"]
        assert scorer.num_beams == scorer_params["num_beams"]

    def test_process(self, alphabet, scorer_params):
        scorer = MeanLogitsBeamScorer(**scorer_params)
        batch_size = scorer_params["batch_size"]
        num_beams = scorer_params["num_beams"]

        input_ids = torch.randint(0, alphabet.vocab_size, (batch_size * num_beams, 10))
        next_scores = torch.randn(batch_size, 2 * num_beams).sort(dim=1, descending=True)[0]
        next_tokens = torch.randint(0, alphabet.vocab_size, (batch_size, 2 * num_beams))
        next_indices = torch.arange(2 * num_beams).unsqueeze(0).expand(batch_size, -1)

        result = scorer.process(input_ids, next_scores, next_tokens, next_indices)
        assert result["next_beam_scores"].shape == (batch_size * num_beams,)
        assert result["next_beam_tokens"].shape == (batch_size * num_beams,)
        assert result["next_beam_indices"].shape == (batch_size * num_beams,)

    def test_compute_sequence_lengths(self, alphabet, scorer_params):
        scorer = MeanLogitsBeamScorer(**scorer_params)
        num_total_beams = scorer_params["batch_size"] * scorer_params["num_beams"]
        input_ids = torch.full((num_total_beams, 15), alphabet.padding_idx)
        input_ids[0, :6] = torch.tensor([alphabet.cls_idx, 1, 2, 3, 4, alphabet.eos_idx])
        input_ids[1, :9] = torch.tensor([alphabet.cls_idx, 1, 2, 3, 4, 5, 6, 7, alphabet.eos_idx])

        lengths, is_not_pad = scorer._compute_sequence_lengths(input_ids, num_total_beams)
        assert lengths[0] == 5
        assert lengths[1] == 8
        assert int(is_not_pad[0].sum()) == 6
        assert int(is_not_pad[1].sum()) == 9

    def test_compute_mean_scores(self, scorer_params):
        scorer = MeanLogitsBeamScorer(**scorer_params)
        batch_size = scorer_params["batch_size"]
        num_beams = scorer_params["num_beams"]
        num_total_beams = batch_size * num_beams
        final_beam_scores = torch.tensor([-5.0, -10.0, -15.0, -20.0, -8.0, -12.0, -16.0, -24.0])
        lengths = torch.tensor([5, 10, 15, 20, 8, 12, 16, 24], dtype=torch.float32)

        mean_scores_per_batch, sorted_indices = scorer._compute_mean_scores(
            final_beam_scores, lengths, batch_size, num_total_beams
        )
        assert mean_scores_per_batch.shape == (batch_size, num_beams)
        assert sorted_indices.shape == (batch_size, num_beams)

    def test_finalize_with_simple_sequences(self, alphabet, scorer_params):
        scorer = MeanLogitsBeamScorer(**scorer_params)
        batch_size = scorer_params["batch_size"]
        num_beams = scorer_params["num_beams"]
        input_ids = torch.full((batch_size * num_beams, 10), alphabet.padding_idx)
        for i in range(batch_size * num_beams):
            seq_len = 5 + i % 3
            input_ids[i, 0] = alphabet.cls_idx
            input_ids[i, 1:seq_len] = torch.randint(1, alphabet.vocab_size - 2, (seq_len - 1,))
            input_ids[i, seq_len] = alphabet.eos_idx

        final_beam_scores = torch.randn(batch_size, num_beams) * -5

        decoded, best_scores = scorer.finalize(
            input_ids=input_ids,
            final_beam_scores=final_beam_scores,
            final_beam_tokens=torch.randint(0, alphabet.vocab_size, (batch_size, num_beams)),
            final_beam_indices=torch.arange(num_beams).unsqueeze(0).expand(batch_size, -1),
        )
        assert decoded.shape[0] == batch_size * scorer_params["num_beam_hyps_to_keep"]
        assert best_scores.shape[0] == batch_size * scorer_params["num_beam_hyps_to_keep"]

    def test_finalize_normalizes_by_length(self, alphabet, scorer_params):
        params = {**scorer_params, "batch_size": 1, "num_beams": 2}
        scorer = MeanLogitsBeamScorer(**params)
        input_ids = torch.full((params["batch_size"] * params["num_beams"], 15), alphabet.padding_idx)
        input_ids[0, :6] = torch.tensor([alphabet.cls_idx, 1, 2, 3, 4, alphabet.eos_idx])
        input_ids[1, :11] = torch.tensor([alphabet.cls_idx, 1, 2, 3, 4, 5, 6, 7, 8, 9, alphabet.eos_idx])
        final_beam_scores = torch.tensor([[-10.0, -10.0]])
        decoded, best_scores = scorer.finalize(
            input_ids=input_ids,
            final_beam_scores=final_beam_scores,
            final_beam_tokens=torch.randint(0, alphabet.vocab_size, (params["batch_size"], params["num_beams"])),
            final_beam_indices=torch.arange(params["num_beams"]).unsqueeze(0),
        )
        assert decoded.shape[0] == params["batch_size"] * params["num_beam_hyps_to_keep"]
        assert best_scores[0] > -2.5  # closer to -1.0 after normalization

    def test_select_beam_hypothesis(self, alphabet, scorer_params):
        scorer = MeanLogitsBeamScorer(**scorer_params)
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
        scorer = MeanLogitsBeamScorer(**scorer_params)
        input_ids = torch.full((4, 10), alphabet.padding_idx)
        is_not_pad = input_ids != alphabet.padding_idx
        context = scorer._BeamContext(input_ids=input_ids, is_not_pad=is_not_pad, num_total_beams=4)
        batch_mean_scores = torch.tensor([-1.0, -2.0])

        result = scorer._select_beam_hypothesis(1, 0, context, batch_mean_scores)
        assert result is None


def test_compute_beam_confidence_uses_token_scores_when_sequence_scores_missing():
    """Greedy decoding falls back to token-level scores for confidence estimation."""
    model = _build_model(
        n_beams=1,
        num_return_sequences=1,
        use_constraints=False,
        dim_model=32,
        n_head=4,
        dim_feedforward=64,
        n_layers=1,
        max_length=6,
        min_peptide_len=1,
    )
    model.eval()
    model.generation_config.max_length = 6
    model.generation_config.min_length = 1

    batch_size = 1
    n_peaks = 4
    spectra = torch.zeros(batch_size, n_peaks, 2)
    precursors = torch.tensor([[450.0, 2.0, 900.0]], dtype=torch.float32)

    encoder_outputs, encoder_attention_mask = model.encode_inputs(spectra)
    decoder_start = torch.full((batch_size, 1), model.alphabet.cls_idx, dtype=torch.long)

    torch.manual_seed(0)
    with torch.inference_mode():
        gen_output = model.generate(
            decoder_input_ids=decoder_start,
            encoder_outputs=encoder_outputs,
            encoder_attention_mask=encoder_attention_mask,
            precursors=precursors,
            generation_config=model.generation_config,
            return_dict_in_generate=True,
            output_scores=True,
        )

    assert gen_output.get("sequences_scores", None) is None

    predictions = gen_output.sequences.reshape(batch_size, model.generation_config.num_return_sequences, -1)
    predictions, _ = model.alphabet.trim_after_eos(predictions)  # type: ignore[attr-defined]

    conf = model._compute_beam_confidence(
        gen_output=gen_output,
        batch_size=batch_size,
        precursors=precursors,
        predictions=predictions,
    )

    manual_scores = torch.exp(
        model._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=predictions,
            batch_size=batch_size,
        ).reshape(batch_size, model.generation_config.num_return_sequences)
    )

    matches = model._compute_precursor_match_mask(predictions, precursors)
    penalty = (~matches).to(dtype=manual_scores.dtype)
    torch.testing.assert_close(conf, manual_scores * torch.exp(-penalty))


def test_constrained_inference_uses_beam_scorer(monkeypatch: pytest.MonkeyPatch) -> None:
    """inference_step wires MeanLogitsBeamScorer into generate()."""
    alphabet = Alphabet()
    torch.manual_seed(0)
    model = AlphaNovo(
        alphabet=alphabet,
        n_beams=2,
        num_return_sequences=2,
        use_constraints=False,
        dim_model=32,
        n_head=4,
        dim_feedforward=64,
        n_layers=1,
        max_length=6,
        min_peptide_len=1,
    )
    model.eval()
    model.generation_config.max_length = 6
    model.generation_config.min_length = 1

    batch_size = 1
    n_peaks = 4
    spectra = torch.zeros(batch_size, n_peaks, 2)
    precursors = torch.tensor([[500.0, 2.0, 1000.0]], dtype=torch.float32)
    gt_tokens = torch.full((batch_size, model.max_length), alphabet.padding_idx, dtype=torch.long)
    spec_idx = torch.arange(batch_size)
    batch: BatchDict = {
        "spectra": spectra,
        "precursors": precursors,
        "gt_tokens": gt_tokens,
        "spec_idx": spec_idx,
    }

    class RecordingBeamSearchScorer(MeanLogitsBeamScorer):
        created_count = 0

        def __init__(self, *args, **kwargs):
            RecordingBeamSearchScorer.created_count += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("alphanovo.model.mixins.MeanLogitsBeamScorer", RecordingBeamSearchScorer)

    torch.manual_seed(0)
    with torch.inference_mode():
        outputs = model.inference_step(batch, prediction_method="constrained")

    assert RecordingBeamSearchScorer.created_count >= 1

    torch.manual_seed(0)
    encoder_outputs, encoder_attention_mask = model.encode_inputs(spectra)
    decoder_start = torch.full((batch_size, 1), alphabet.cls_idx, dtype=torch.long)
    manual_scorer = RecordingBeamSearchScorer(
        batch_size=batch_size,
        num_beams=model.generation_config.num_beams,
        device=spectra.device,
        pad_token_id=model.alphabet.padding_idx,
        eos_token_id=model.alphabet.eos_idx,
        max_length=model.generation_config.max_length,
        length_penalty=model.generation_config.length_penalty,
        do_early_stopping=model.generation_config.early_stopping,
        num_beam_hyps_to_keep=model.generation_config.num_return_sequences,
        num_beam_groups=model.generation_config.num_beam_groups,
    )
    with torch.inference_mode():
        gen_output = model.generate(
            decoder_input_ids=decoder_start,
            encoder_outputs=encoder_outputs,
            encoder_attention_mask=encoder_attention_mask,
            precursors=precursors,
            generation_config=model.generation_config,
            return_dict_in_generate=True,
            output_scores=True,
            beam_scorer=manual_scorer,
        )

    assert RecordingBeamSearchScorer.created_count >= 2
    matches = model._compute_precursor_match_mask(outputs.prediction, precursors)
    penalty = (~matches).to(outputs.conf.dtype)
    log_scores = gen_output.sequences_scores.reshape(batch_size, model.generation_config.num_return_sequences) - penalty
    expected = torch.exp(log_scores)

    torch.testing.assert_close(outputs.conf, expected)

    # Verify the generated token ids match a direct generate() call.
    expected_predictions = gen_output.sequences.reshape(batch_size, model.generation_config.num_return_sequences, -1)
    expected_predictions, _ = model.alphabet.trim_after_eos(expected_predictions)  # type: ignore[attr-defined]
    torch.testing.assert_close(outputs.prediction, expected_predictions)

    decoded = []
    for seq in outputs.prediction.squeeze(0):
        filtered = alphabet.remove_special_tokens(seq)
        decoded.append(alphabet.decode(filtered, remove_special_tokens=False))

    assert len(decoded) == model.generation_config.num_return_sequences
    assert all(isinstance(pep, str) and len(pep) > 0 for pep in decoded)


def test_generate_scores_match_compute_confidence() -> None:
    """Direct generate() call returns scores consistent with _compute_beam_confidence."""
    model = _build_model(
        n_beams=2,
        num_return_sequences=2,
        use_constraints=False,
        dim_model=32,
        n_head=4,
        dim_feedforward=64,
        n_layers=1,
        max_length=6,
        min_peptide_len=1,
    )
    model.eval()
    model.generation_config.max_length = 6
    model.generation_config.min_length = 1

    batch_size = 1
    n_peaks = 4
    spectra = torch.zeros(batch_size, n_peaks, 2)
    precursors = torch.tensor([[400.0, 2.0, 800.0]], dtype=torch.float32)

    encoder_outputs, encoder_attention_mask = model.encode_inputs(spectra)
    decoder_start = torch.full((batch_size, 1), model.alphabet.cls_idx, dtype=torch.long)

    torch.manual_seed(0)
    with torch.inference_mode():
        gen_output = model.generate(
            decoder_input_ids=decoder_start,
            encoder_outputs=encoder_outputs,
            encoder_attention_mask=encoder_attention_mask,
            precursors=precursors,
            generation_config=model.generation_config,
            return_dict_in_generate=True,
            output_scores=True,
        )

    scores = gen_output.sequences_scores
    assert scores.shape == (batch_size * model.generation_config.num_return_sequences,)

    predictions = gen_output.sequences.reshape(batch_size, model.generation_config.num_return_sequences, -1)
    conf = model._compute_beam_confidence(
        gen_output=gen_output,
        batch_size=batch_size,
        precursors=precursors,
        predictions=predictions,
    )
    matches = model._compute_precursor_match_mask(predictions, precursors)
    penalty = (~matches).to(conf.dtype)
    log_scores = scores.reshape(batch_size, model.generation_config.num_return_sequences) - penalty
    expected = torch.exp(log_scores)
    torch.testing.assert_close(conf, expected)

    expected_sequences = gen_output.sequences.reshape(batch_size, model.generation_config.num_return_sequences, -1)
    expected_sequences, _ = model.alphabet.trim_after_eos(expected_sequences)  # type: ignore[attr-defined]
    assert torch.all(expected_sequences[..., 0] == model.alphabet.cls_idx)
    assert expected_sequences.shape[-1] <= model.generation_config.max_length


def test_precursor_match_mask_uses_mass_calculation() -> None:
    """_compute_precursor_match_mask mirrors tokenizer mass calculations."""
    alphabet = Alphabet()
    torch.manual_seed(0)
    model = AlphaNovo(
        alphabet=alphabet,
        n_beams=2,
        num_return_sequences=2,
        use_constraints=False,
        dim_model=32,
        n_head=4,
        dim_feedforward=64,
        n_layers=1,
        max_length=6,
        min_peptide_len=1,
    )
    model.eval()

    cls = alphabet.cls_idx
    pad = alphabet.padding_idx
    token_a = alphabet.tok_to_idx["A"]
    token_g = alphabet.tok_to_idx["G"]

    predictions = torch.tensor(
        [
            [
                [cls, token_a, token_a, pad, pad, pad],
                [cls, token_a, token_a, token_g, pad, pad],
            ]
        ],
        dtype=torch.long,
    )
    flat_predictions = predictions.view(-1, predictions.size(-1))
    charges = torch.tensor([2.0, 2.0], dtype=torch.float32)
    masses = alphabet.calc_mass_batch_from_tokens(flat_predictions, charges)

    matching_mz = masses[0].item()
    precursors = torch.tensor([[0.0, 2.0, matching_mz]], dtype=torch.float32)

    mask = model._compute_precursor_match_mask(predictions, precursors)
    assert mask.shape == (1, 2)
    assert bool(mask[0, 0]) is True
    assert bool(mask[0, 1]) is False
