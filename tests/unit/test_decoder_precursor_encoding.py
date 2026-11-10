"""Unit tests for configurable precursor encoding in PeptideDecoder."""

import pytest
import torch

from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.rope import MassBasis


class TestPrecursorEncodingInit:
    """Tests for PeptideDecoder initialization with precursor encoding options."""

    def test_sum_mass_charge_only_default(self, alphabet):
        """Test default sum mode with mass+charge (original behavior)."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            max_length=100,
            mass_basis=MassBasis(16),
        )
        # Default should be sum without RT
        assert decoder.precursor_encoding_mode == "sum"
        assert decoder.include_rt is False
        assert decoder.rt_encoder is None
        # In sum mode, encoders use full dim_model
        assert decoder._feature_dim == 64

    def test_sum_mass_charge_explicit(self, alphabet):
        """Test explicit sum mode with mass+charge."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="sum",
            include_rt=False,
            max_length=100,
            mass_basis=MassBasis(16),
        )
        assert decoder.precursor_encoding_mode == "sum"
        assert decoder.include_rt is False
        assert decoder.rt_encoder is None
        assert decoder._feature_dim == 64

    def test_sum_with_rt(self, alphabet):
        """Test sum mode with RT feature enabled."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="sum",
            include_rt=True,
            max_length=100,
            mass_basis=MassBasis(16),
        )
        assert decoder.precursor_encoding_mode == "sum"
        assert decoder.include_rt is True
        assert decoder.rt_encoder is not None
        # In sum mode, all encoders still use full dim_model
        assert decoder._feature_dim == 64

    def test_concat_mass_charge_only(self, alphabet):
        """Test concat mode with mass+charge (no RT)."""
        decoder = PeptideDecoder(
            dim_model=64,  # Will be split: 32 each for mass and charge
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concat",
            include_rt=False,
            max_length=100,
            mass_basis=MassBasis(16),
        )
        assert decoder.precursor_encoding_mode == "concat"
        assert decoder.include_rt is False
        assert decoder.rt_encoder is None
        # 2 features (mass + charge), so 64/2 = 32 each
        assert decoder._feature_dim == 32
        assert decoder._n_precursor_features == 2

    def test_concat_with_rt(self, alphabet):
        """Test concat mode with all 3 features."""
        decoder = PeptideDecoder(
            dim_model=72,  # 72 / 3 = 24 each; head_dim = 72/4 = 18 (even)
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concat",
            include_rt=True,
            max_length=100,
            mass_basis=MassBasis(18),
        )
        assert decoder.precursor_encoding_mode == "concat"
        assert decoder.include_rt is True
        assert decoder.rt_encoder is not None
        # 3 features, so 72/3 = 24 each
        assert decoder._feature_dim == 24
        assert decoder._n_precursor_features == 3

    def test_concat_indivisible_dim_raises(self, alphabet):
        """Test that concat mode raises error for indivisible dim_model."""
        with pytest.raises(ValueError, match="must be divisible"):
            PeptideDecoder(
                dim_model=65,  # Not divisible by 2
                n_head=4,
                n_layers=1,
                alphabet=alphabet,
                precursor_encoding_mode="concat",
                include_rt=False,
                max_length=100,
                mass_basis=MassBasis(16),
            )

    def test_concat_with_rt_indivisible_raises(self, alphabet):
        """Test concat mode with RT raises for dim_model not divisible by 3."""
        with pytest.raises(ValueError, match="must be divisible"):
            PeptideDecoder(
                dim_model=64,  # Not divisible by 3
                n_head=4,
                n_layers=1,
                alphabet=alphabet,
                precursor_encoding_mode="concat",
                include_rt=True,
                max_length=100,
                # Note: even though 64/4=16 is valid for RoPE, the concat
                # divisibility check fires first
                mass_basis=MassBasis(16),
            )

    def test_invalid_mode_raises(self, alphabet):
        """Test invalid precursor encoding mode raises an error."""
        with pytest.raises(ValueError, match="precursor_encoding_mode"):
            PeptideDecoder(
                dim_model=64,
                n_head=4,
                n_layers=1,
                alphabet=alphabet,
                precursor_encoding_mode="invalid",
                max_length=100,
                mass_basis=MassBasis(16),
            )


class TestPrecursorEncodingForward:
    """Tests for forward pass with different precursor encoding configurations."""

    def test_forward_sum_output_shape(self, alphabet):
        """Test forward pass output shape in sum mode."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="sum",
            include_rt=False,
            max_length=100,
            mass_basis=MassBasis(16),
        )

        batch_size = 2
        # precursors: [neutral_mass, charge, precursor_mz]
        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        memory = torch.randn(batch_size, 10, 64)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)
        encoder_mz = torch.randn(batch_size, 10)

        logits = decoder(None, precursors, memory, memory_mask, encoder_mz).logits
        assert logits.shape == (batch_size, 1, alphabet.vocab_size)

    def test_forward_concat_output_shape(self, alphabet):
        """Test forward pass output shape in concat mode."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concat",
            include_rt=False,
            max_length=100,
            mass_basis=MassBasis(16),
        )

        batch_size = 2
        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        memory = torch.randn(batch_size, 10, 64)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)
        encoder_mz = torch.randn(batch_size, 10)

        logits = decoder(None, precursors, memory, memory_mask, encoder_mz).logits
        assert logits.shape == (batch_size, 1, alphabet.vocab_size)

    def test_forward_sum_with_rt(self, alphabet):
        """Test forward pass with RT feature in sum mode."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="sum",
            include_rt=True,
            max_length=100,
            mass_basis=MassBasis(16),
        )

        batch_size = 2
        # precursors: [neutral_mass, charge, precursor_mz, rt_norm]
        precursors = torch.tensor(
            [
                [500.0, 2.0, 250.0, 0.5],
                [600.0, 3.0, 200.0, 0.7],
            ]
        )
        memory = torch.randn(batch_size, 10, 64)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)
        encoder_mz = torch.randn(batch_size, 10)

        logits = decoder(None, precursors, memory, memory_mask, encoder_mz).logits
        assert logits.shape == (batch_size, 1, alphabet.vocab_size)

    def test_forward_concat_with_rt(self, alphabet):
        """Test forward pass with RT feature in concat mode."""
        decoder = PeptideDecoder(
            dim_model=72,  # Divisible by 3; head_dim = 72/4 = 18 (even)
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concat",
            include_rt=True,
            max_length=100,
            mass_basis=MassBasis(18),
        )

        batch_size = 2
        precursors = torch.tensor(
            [
                [500.0, 2.0, 250.0, 0.5],
                [600.0, 3.0, 200.0, 0.7],
            ]
        )
        memory = torch.randn(batch_size, 10, 72)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)
        encoder_mz = torch.randn(batch_size, 10)

        logits = decoder(None, precursors, memory, memory_mask, encoder_mz).logits
        assert logits.shape == (batch_size, 1, alphabet.vocab_size)

    def test_forward_with_sequences(self, alphabet):
        """Test forward pass with sequence tokens provided."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="sum",
            include_rt=False,
            max_length=100,
            mass_basis=MassBasis(16),
        )

        batch_size = 2
        seq_len = 5
        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        memory = torch.randn(batch_size, 10, 64)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)
        encoder_mz = torch.randn(batch_size, 10)

        # Create some random token sequences
        sequences = torch.randint(0, alphabet.vocab_size, (batch_size, seq_len))

        logits = decoder(sequences, precursors, memory, memory_mask, encoder_mz).logits
        # Output should be (batch, seq_len + 1, vocab_size) - +1 for precursor position
        assert logits.shape == (batch_size, seq_len + 1, alphabet.vocab_size)


class TestBackwardCompatibility:
    """Tests ensuring backward compatibility with existing checkpoints."""

    def test_default_config_matches_original_param_count(self, alphabet):
        """Verify default config produces same number of parameters as original."""
        # Original behavior equivalent
        original_decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            max_length=100,
            mass_basis=MassBasis(16),
        )

        # New decoder with explicit defaults
        new_decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="sum",
            include_rt=False,
            max_length=100,
            mass_basis=MassBasis(16),
        )

        # Count parameters
        original_params = sum(p.numel() for p in original_decoder.parameters())
        new_params = sum(p.numel() for p in new_decoder.parameters())
        assert original_params == new_params

    def test_default_forward_produces_same_shape(self, alphabet):
        """Verify default config produces same output shape as original."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            max_length=100,
            mass_basis=MassBasis(16),
        )

        batch_size = 2
        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        memory = torch.randn(batch_size, 10, 64)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)
        encoder_mz = torch.randn(batch_size, 10)

        logits = decoder(None, precursors, memory, memory_mask, encoder_mz).logits
        assert logits.shape == (batch_size, 1, alphabet.vocab_size)


class TestEncodePrecursorsMethod:
    """Tests for the _encode_precursors method."""

    def test_encode_precursors_sum_shape(self, alphabet):
        """Test _encode_precursors output shape in sum mode."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="sum",
            include_rt=False,
            max_length=100,
            mass_basis=MassBasis(16),
        )

        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        encoded = decoder._encode_precursors(precursors)
        assert encoded.shape == (2, 1, 64)

    def test_encode_precursors_concat_shape(self, alphabet):
        """Test _encode_precursors output shape in concat mode."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concat",
            include_rt=False,
            max_length=100,
            mass_basis=MassBasis(16),
        )

        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        encoded = decoder._encode_precursors(precursors)
        # Should still output (batch, 1, dim_model) after concatenation
        assert encoded.shape == (2, 1, 64)

    def test_encode_precursors_with_rt_shape(self, alphabet):
        """Test _encode_precursors with RT included."""
        decoder = PeptideDecoder(
            dim_model=72,  # head_dim = 72/4 = 18 (even for RoPE)
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concat",
            include_rt=True,
            max_length=100,
            mass_basis=MassBasis(18),
        )

        precursors = torch.tensor(
            [
                [500.0, 2.0, 250.0, 0.5],
                [600.0, 3.0, 200.0, 0.7],
            ]
        )
        encoded = decoder._encode_precursors(precursors)
        assert encoded.shape == (2, 1, 72)
