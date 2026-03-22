"""Tests for the peptide encoder."""

import pytest
import torch
from torch import nn

from alphanovo.model.peptide_encoder import PeptideEncoder


@pytest.fixture
def vocab_embedding():
    return nn.Embedding(30, 16, padding_idx=0)


@pytest.fixture
def token_masses():
    masses = torch.zeros(30)
    masses[6] = 71.037
    masses[8] = 115.027
    masses[10] = 147.068
    masses[14] = 128.095
    masses[21] = 156.101
    masses[22] = 87.032
    return masses


@pytest.fixture
def tiny_encoder(vocab_embedding, token_masses):
    return PeptideEncoder(
        dim_model=16,
        n_head=2,
        dim_feedforward=32,
        n_layers=1,
        vocab_embedding=vocab_embedding,
        token_masses=token_masses,
    )


@pytest.fixture
def sample_tokens():
    """Batch of 2: [CLS=2, K=14, R=21, S=22, EOS=4, PAD=0]."""
    return torch.tensor(
        [
            [2, 14, 21, 22, 4, 0],
            [2, 14, 21, 22, 4, 0],
        ]
    )


@pytest.fixture
def sample_precursors():
    return torch.tensor(
        [
            [800.0, 2.0, 400.5],
            [900.0, 3.0, 300.3],
        ]
    )


class TestPeptideEncoder:
    def test_output_shape(self, tiny_encoder, sample_tokens, sample_precursors):
        out = tiny_encoder(sample_tokens, sample_precursors)
        b, seq_len = sample_tokens.shape
        assert out.shape == (b, seq_len + 1, 16)

    def test_gradient_flow(self, tiny_encoder, sample_tokens, sample_precursors):
        out = tiny_encoder(sample_tokens, sample_precursors)
        loss = out.sum()
        loss.backward()
        for name, p in tiny_encoder.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"

    def test_different_sequences_different_outputs(self, tiny_encoder, sample_precursors):
        tokens_a = torch.tensor([[2, 14, 21, 22, 4, 0]])
        tokens_b = torch.tensor([[2, 22, 21, 14, 4, 0]])
        precursors = sample_precursors[:1]

        tiny_encoder.eval()
        out_a = tiny_encoder(tokens_a, precursors)
        out_b = tiny_encoder(tokens_b, precursors)
        assert not torch.allclose(out_a, out_b, atol=1e-5)

    def test_different_precursors_different_pep_token(self, tiny_encoder, sample_tokens):
        prec_a = torch.tensor([[800.0, 2.0, 400.0]])
        prec_b = torch.tensor([[1200.0, 3.0, 400.0]])
        tokens = sample_tokens[:1]

        tiny_encoder.eval()
        out_a = tiny_encoder(tokens, prec_a)
        out_b = tiny_encoder(tokens, prec_b)
        assert not torch.allclose(out_a[:, 0], out_b[:, 0], atol=1e-5)

    def test_weight_sharing(self, token_masses):
        shared_emb = nn.Embedding(30, 16, padding_idx=0)
        encoder = PeptideEncoder(
            dim_model=16,
            n_head=2,
            dim_feedforward=32,
            n_layers=1,
            vocab_embedding=shared_emb,
            token_masses=token_masses,
        )
        assert encoder.vocab_embedding.weight is shared_emb.weight
