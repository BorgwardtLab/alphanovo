"""Tests for AlphaNovo beam-search confidence scoring."""

from __future__ import annotations

import pytest
import torch
from transformers.generation.beam_search import BeamSearchScorer as HFBeamSearchScorer

from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.tokenizers import Alphabet


def _build_model(**kwargs) -> AlphaNovo:
    alphabet = Alphabet()
    torch.manual_seed(0)
    return AlphaNovo(alphabet=alphabet, **kwargs)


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
    """inference_step wires HuggingFace BeamSearchScorer into generate()."""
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

    class RecordingBeamSearchScorer(HFBeamSearchScorer):
        created_count = 0

        def __init__(self, *args, **kwargs):
            RecordingBeamSearchScorer.created_count += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("alphanovo.model.mixins.BeamSearchScorer", RecordingBeamSearchScorer)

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
        length_penalty=model.generation_config.length_penalty,
        do_early_stopping=model.generation_config.early_stopping,
        num_beam_hyps_to_keep=model.generation_config.num_return_sequences,
        num_beam_groups=model.generation_config.num_beam_groups,
        max_length=model.generation_config.max_length,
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
