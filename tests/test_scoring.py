"""Tests for Hugging Face beam search scorer."""

from __future__ import annotations

import pytest
import torch
from transformers.generation.beam_search import BeamHypotheses, BeamSearchScorer

from alphanovo.tokenizers import Alphabet


def test_hf_initialization_exposes_basic_config():
    """BeamSearchScorer exposes fundamental configuration attributes."""
    batch_size, num_beams = 2, 4
    device = torch.device("cpu")
    scorer = BeamSearchScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=device,
        length_penalty=2.0,
        do_early_stopping=False,
        num_beam_hyps_to_keep=2,
        max_length=32,
    )

    assert scorer.num_beams == num_beams
    assert scorer.group_size == num_beams  # num_beam_groups defaults to 1
    assert scorer.device == device
    assert scorer.length_penalty == 2.0


def test_hf_process_topk_selection():
    """process returns the highest-scoring beams per batch with correct indices."""
    batch_size, num_beams = 2, 4
    device = torch.device("cpu")
    alphabet = Alphabet()
    scorer = BeamSearchScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=device,
        length_penalty=1.0,
        do_early_stopping=False,
        num_beam_hyps_to_keep=1,
        max_length=20,
    )

    pad_token_id = alphabet.padding_idx
    eos_token_id = alphabet.eos_idx

    valid_tokens = alphabet.vanilla_aa_indices.to(device)

    input_ids = torch.stack([valid_tokens.roll(-shift)[:6] for shift in range(batch_size * num_beams)], dim=0)

    raw_scores = torch.linspace(-0.1, -0.8, steps=2 * num_beams, device=device, dtype=torch.float32)
    raw_scores = raw_scores.reshape(1, -1).repeat(batch_size, 1)
    next_scores, _ = raw_scores.sort(dim=1, descending=True)

    token_pool = valid_tokens[6 : 6 + 2 * num_beams]
    if token_pool.numel() < 2 * num_beams:
        repeats = 2 * num_beams - token_pool.numel()
        token_pool = torch.cat([token_pool, valid_tokens[:repeats]])
    next_tokens = token_pool.reshape(1, -1).repeat(batch_size, 1)
    parent_beams = torch.arange(num_beams, device=device).reshape(1, -1).repeat(batch_size, 1)
    next_indices = torch.cat([parent_beams, parent_beams], dim=1)

    output = scorer.process(
        input_ids=input_ids,
        next_scores=next_scores,
        next_tokens=next_tokens,
        next_indices=next_indices,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        beam_indices=None,
        group_index=0,
        decoder_prompt_len=0,
    )

    expected_scores = next_scores[:, :num_beams].reshape(-1)
    expected_tokens = next_tokens[:, :num_beams].reshape(-1)
    batch_offsets = torch.arange(batch_size, device=device).unsqueeze(1) * num_beams
    expected_indices = (next_indices[:, :num_beams] + batch_offsets).reshape(-1)

    torch.testing.assert_close(output["next_beam_scores"], expected_scores)
    torch.testing.assert_close(output["next_beam_tokens"], expected_tokens)
    torch.testing.assert_close(output["next_beam_indices"], expected_indices)


def test_hf_finalize_applies_length_penalty():
    """finalize ranks beams using mean log probability when length_penalty=1."""
    device = torch.device("cpu")
    batch_size, num_beams, num_keep = 1, 2, 2
    length_penalty = 1.0
    scorer = BeamSearchScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=device,
        length_penalty=length_penalty,
        do_early_stopping=False,
        num_beam_hyps_to_keep=num_keep,
        max_length=20,
    )

    alphabet = Alphabet()
    pad_token = torch.tensor(alphabet.padding_idx, device=device)
    cls_token = torch.tensor(alphabet.cls_idx, device=device)
    eos_token = torch.tensor(alphabet.eos_idx, device=device)

    token_pool = alphabet.vanilla_aa_indices.to(device)
    if token_pool.numel() < 13:
        pytest.skip("Alphabet does not provide enough vanilla amino acid tokens for length-penalty test.")

    def build_sequence(start: int, generated_length: int) -> torch.Tensor:
        body = token_pool[start : start + generated_length]
        if body.numel() < generated_length:
            repeats = generated_length - body.numel()
            body = torch.cat([body, token_pool[:repeats]], dim=0)
        return torch.cat(
            (
                cls_token.unsqueeze(0),
                body,
                eos_token.unsqueeze(0),
            )
        )

    short_generated_len, long_generated_len = 4, 9
    short_sequence = build_sequence(0, short_generated_len)
    long_sequence = build_sequence(short_generated_len, long_generated_len)

    scorer._done[:] = True  # prevent finalize from re-adding open hypotheses
    beam_hyp: BeamHypotheses = scorer._beam_hyps[0]
    beam_hyp.add(short_sequence, sum_logprobs=-5.0, generated_len=short_generated_len)
    beam_hyp.add(long_sequence, sum_logprobs=-9.0, generated_len=long_generated_len)

    dummy_shape = (batch_size * num_beams, 1)
    input_ids = torch.full(dummy_shape, pad_token, device=device, dtype=torch.long)
    final_scores = torch.zeros(dummy_shape[0], device=device)
    final_tokens = torch.zeros_like(final_scores, dtype=torch.long)
    final_indices = torch.zeros_like(final_scores, dtype=torch.long)

    result = scorer.finalize(
        input_ids=input_ids,
        final_beam_scores=final_scores,
        final_beam_tokens=final_tokens,
        final_beam_indices=final_indices,
        pad_token_id=pad_token.item(),
        eos_token_id=eos_token.item(),
        max_length=20,
        decoder_prompt_len=1,
    )

    expected_scores = torch.tensor(
        [
            -9.0 / (long_generated_len**length_penalty),
            -5.0 / (short_generated_len**length_penalty),
        ],
        device=device,
    )
    torch.testing.assert_close(result["sequence_scores"], expected_scores)

    decoded_sequences = result["sequences"]
    torch.testing.assert_close(decoded_sequences[0, : long_sequence.size(0)], long_sequence)
    torch.testing.assert_close(decoded_sequences[1, : short_sequence.size(0)], short_sequence)
