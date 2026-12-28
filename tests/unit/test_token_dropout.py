"""Tests for token dropout in the decoder."""

from unittest.mock import patch

import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig
from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.rope import MassBasis


@pytest.fixture
def decoder_factory(alphabet):
    """Return a factory that builds a tiny PeptideDecoder with a given token_dropout."""

    def _make(token_dropout: float = 0.0, token_dropout_row_fraction: float = 1.0) -> PeptideDecoder:
        torch.manual_seed(42)
        return PeptideDecoder(
            dim_model=16,
            n_head=4,
            dim_feedforward=32,
            n_layers=1,
            dropout=0.0,
            max_charge=5,
            max_length=20,
            alphabet=alphabet,
            token_dropout=token_dropout,
            token_dropout_row_fraction=token_dropout_row_fraction,
        )

    return _make


@pytest.fixture
def sample_tokens(alphabet):
    """A (2, 7) token tensor: [cls, A, C, D, E, F, eos] per row."""
    aa_indices = [alphabet.tok_to_idx[aa] for aa in "ACDEF"]
    row = [alphabet.cls_idx, *aa_indices, alphabet.eos_idx]
    return torch.tensor([row, row])


@pytest.fixture
def sample_tokens_padded(alphabet):
    """A (2, 8) tensor where one row has padding at the end."""
    aa_indices = [alphabet.tok_to_idx[aa] for aa in "ACDEF"]
    row_full = [alphabet.cls_idx, *aa_indices, alphabet.eos_idx]
    row_short = [alphabet.cls_idx, *aa_indices[:3], alphabet.eos_idx, alphabet.padding_idx, alphabet.padding_idx]
    return torch.tensor([row_full, row_short])


@pytest.mark.parametrize("parameter_name", ["token_dropout", "token_dropout_row_fraction"])
@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_rejects_invalid_token_dropout(decoder_factory, parameter_name, value):
    with pytest.raises(AssertionError, match=rf"{parameter_name} must be in \[0, 1\]"):
        decoder_factory(**{parameter_name: value})


class TestApplyTokenDropout:
    def test_full_dropout_masks_only_amino_acids(self, decoder_factory, sample_tokens_padded, alphabet):
        decoder = decoder_factory(token_dropout=1.0)
        decoder.train()
        result = decoder._apply_token_dropout(sample_tokens_padded)

        for i in range(sample_tokens_padded.shape[0]):
            for j in range(sample_tokens_padded.shape[1]):
                original = sample_tokens_padded[i, j].item()
                if original in alphabet.special_indices:
                    assert result[i, j].item() == original
                else:
                    assert result[i, j].item() == alphabet.mask_idx

    def test_zero_dropout_is_identity(self, decoder_factory, sample_tokens):
        decoder = decoder_factory(token_dropout=0.0)
        decoder.train()
        result = decoder._apply_token_dropout(sample_tokens)
        assert torch.equal(result, sample_tokens)

    def test_dropout_rate_statistical(self, decoder_factory, alphabet):
        decoder = decoder_factory(token_dropout=0.5)
        decoder.train()

        n_trials = 200
        batch_size = 32
        aa_indices = [alphabet.tok_to_idx[aa] for aa in "ACDEFGHIKLMNPQRSTVWY"]
        row = [alphabet.cls_idx, *aa_indices, alphabet.eos_idx]
        tokens = torch.tensor([row] * batch_size)
        n_eligible = len(aa_indices) * batch_size

        total_masked = 0
        for _ in range(n_trials):
            result = decoder._apply_token_dropout(tokens)
            total_masked += (result == alphabet.mask_idx).sum().item()

        observed_rate = total_masked / (n_eligible * n_trials)
        assert 0.45 < observed_rate < 0.55, f"Expected ~0.5, got {observed_rate:.3f}"

    def test_row_fraction_leaves_whole_rows_unmasked(self, decoder_factory, sample_tokens, alphabet):
        decoder = decoder_factory(token_dropout=1.0, token_dropout_row_fraction=0.5)
        decoder.train()
        tokens = sample_tokens[:1].expand(2000, -1)

        masked = decoder._apply_token_dropout(tokens) == alphabet.mask_idx
        eligible = ~torch.isin(tokens, decoder._special_token_ids)
        rows_masked = masked.any(dim=1)

        assert torch.equal(masked[rows_masked], eligible[rows_masked])
        assert 0.45 < rows_masked.float().mean().item() < 0.55

    def test_does_not_mutate_input(self, decoder_factory, sample_tokens):
        decoder = decoder_factory(token_dropout=1.0)
        decoder.train()
        original = sample_tokens.clone()
        decoder._apply_token_dropout(sample_tokens)
        assert torch.equal(sample_tokens, original)


class TestTokenDropoutForward:
    @pytest.fixture
    def forward_inputs(self, sample_tokens, alphabet):
        batch_size = sample_tokens.shape[0]
        n_peaks = 10
        dim_model = 16
        precursors = torch.tensor([[1000.0, 2.0, 500.5]] * batch_size)
        memory = torch.randn(batch_size, n_peaks + 1, dim_model)
        memory_mask = torch.zeros(batch_size, n_peaks + 1, dtype=torch.bool)
        encoder_mz = torch.linspace(100, 1000, n_peaks + 1).unsqueeze(0).expand(batch_size, -1)
        return precursors, memory, memory_mask, encoder_mz

    def test_output_shape_unchanged(self, decoder_factory, sample_tokens, forward_inputs):
        decoder = decoder_factory(token_dropout=0.5)
        decoder.train()
        precursors, memory, memory_mask, encoder_mz = forward_inputs
        decoder_output = decoder(sample_tokens, precursors, memory, memory_mask, encoder_mz, mass_basis=MassBasis(4))
        logits, tokens_out = decoder_output.logits, decoder_output.tokens
        b, seq_len = sample_tokens.shape
        v = decoder.alphabet.vocab_size
        assert logits.shape == (b, seq_len + 1, v)
        assert tokens_out.shape == (b, seq_len)

    def test_disabled_during_eval(self, decoder_factory, sample_tokens, forward_inputs):
        decoder = decoder_factory(token_dropout=1.0)
        decoder.eval()
        precursors, memory, memory_mask, encoder_mz = forward_inputs
        mass_basis = MassBasis(4)

        logits_list = []
        for _ in range(3):
            logits = decoder(sample_tokens, precursors, memory, memory_mask, encoder_mz, mass_basis=mass_basis).logits
            logits_list.append(logits)

        assert torch.equal(logits_list[0], logits_list[1])
        assert torch.equal(logits_list[1], logits_list[2])

    def test_skips_dropout_with_zero_row_fraction(self, decoder_factory, sample_tokens, forward_inputs):
        decoder = decoder_factory(token_dropout=1.0, token_dropout_row_fraction=0.0).train()

        with patch.object(decoder, "_apply_token_dropout", wraps=decoder._apply_token_dropout) as apply_token_dropout:
            decoder(sample_tokens, *forward_inputs, mass_basis=MassBasis(4))

        apply_token_dropout.assert_not_called()

    def test_returned_tokens_are_unmasked(self, decoder_factory, sample_tokens, forward_inputs):
        decoder = decoder_factory(token_dropout=1.0)
        decoder.train()
        precursors, memory, memory_mask, encoder_mz = forward_inputs
        tokens_out = decoder(sample_tokens, precursors, memory, memory_mask, encoder_mz, mass_basis=MassBasis(4)).tokens
        assert torch.equal(tokens_out, sample_tokens)

    def test_step_mass_and_cross_query_coordinates_unaffected_by_token_dropout(
        self, decoder_factory, sample_tokens, forward_inputs
    ):
        precursors, memory, memory_mask, encoder_mz = forward_inputs
        mass_basis = MassBasis(4)
        unmasked_decoder = decoder_factory(token_dropout=0.0).train()
        masked_decoder = decoder_factory(token_dropout=1.0).train()

        masked_tokens = masked_decoder._apply_token_dropout(sample_tokens)
        assert (masked_tokens == masked_decoder.alphabet.mask_idx).any()

        tgt_unmasked, step_mass_unmasked = unmasked_decoder._embed_inputs(
            sample_tokens, precursors, None, mass_tokens=sample_tokens
        )
        tgt_masked, step_mass_masked = masked_decoder._embed_inputs(
            masked_tokens, precursors, None, mass_tokens=sample_tokens
        )
        assert torch.equal(step_mass_masked, step_mass_unmasked)
        assert not torch.equal(tgt_masked, tgt_unmasked)

        out_unmasked = unmasked_decoder(
            sample_tokens, precursors, memory, memory_mask, encoder_mz, mass_basis=mass_basis, return_aux_cache=True
        )
        out_masked = masked_decoder(
            sample_tokens, precursors, memory, memory_mask, encoder_mz, mass_basis=mass_basis, return_aux_cache=True
        )
        assert out_unmasked.aux is not None
        assert out_masked.aux is not None
        assert torch.equal(out_masked.aux.cross_query_coordinates, out_unmasked.aux.cross_query_coordinates)
        assert not torch.equal(out_masked.logits, out_unmasked.logits)


class TestTokenDropoutDefault:
    def test_default_is_zero(self, alphabet):
        decoder = PeptideDecoder(
            dim_model=16,
            n_head=4,
            dim_feedforward=32,
            n_layers=1,
            alphabet=alphabet,
        )
        assert decoder.token_dropout == 0.0

    def test_alphanovo_default_is_zero(self, alphabet):
        model = AlphaNovo(
            dim_model=16,
            n_head=4,
            dim_feedforward=32,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=False),
        )
        assert model.token_dropout == 0.0
        assert model.decoder.token_dropout == 0.0

    def test_alphanovo_passes_row_fraction_to_both_decoders(self, alphabet):
        model = AlphaNovo(
            dim_model=16,
            n_head=4,
            dim_feedforward=32,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=False),
            token_dropout_row_fraction=0.25,
        )
        assert [decoder.token_dropout_row_fraction for decoder in model.decoders.values()] == [0.25, 0.25]
