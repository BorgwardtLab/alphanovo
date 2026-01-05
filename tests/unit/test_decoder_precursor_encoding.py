"""Unit tests for configurable precursor encoding in PeptideDecoder."""

import pytest
import torch

from alphanovo.model.decoder import PeptideDecoder
from alphanovo.tokenizers import Alphabet


@pytest.fixture
def alphabet():
    """Create alphabet for testing."""
    return Alphabet()


class TestPrecursorEncodingInit:
    """Tests for PeptideDecoder initialization with precursor encoding options."""

    def test_additive_mass_charge_only_default(self, alphabet):
        """Test default additive mode with mass+charge (original behavior)."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
        )
        # Default should be additive without RT
        assert decoder.precursor_encoding_mode == "additive"
        assert decoder.include_rt is False
        assert decoder.rt_encoder is None
        # In additive mode, encoders use full dim_model
        assert decoder._feature_dim == 64

    def test_additive_mass_charge_explicit(self, alphabet):
        """Test explicit additive mode with mass+charge."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="additive",
            include_rt=False,
        )
        assert decoder.precursor_encoding_mode == "additive"
        assert decoder.include_rt is False
        assert decoder.rt_encoder is None
        assert decoder._feature_dim == 64

    def test_additive_with_rt(self, alphabet):
        """Test additive mode with RT feature enabled."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="additive",
            include_rt=True,
        )
        assert decoder.precursor_encoding_mode == "additive"
        assert decoder.include_rt is True
        assert decoder.rt_encoder is not None
        # In additive mode, all encoders still use full dim_model
        assert decoder._feature_dim == 64

    def test_concatenative_mass_charge_only(self, alphabet):
        """Test concatenative mode with mass+charge (no RT)."""
        decoder = PeptideDecoder(
            dim_model=64,  # Will be split: 32 each for mass and charge
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concatenative",
            include_rt=False,
        )
        assert decoder.precursor_encoding_mode == "concatenative"
        assert decoder.include_rt is False
        assert decoder.rt_encoder is None
        # 2 features (mass + charge), so 64/2 = 32 each
        assert decoder._feature_dim == 32
        assert decoder._n_precursor_features == 2

    def test_concatenative_with_rt(self, alphabet):
        """Test concatenative mode with all 3 features."""
        decoder = PeptideDecoder(
            dim_model=66,  # 66 / 3 = 22 each
            n_head=6,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concatenative",
            include_rt=True,
        )
        assert decoder.precursor_encoding_mode == "concatenative"
        assert decoder.include_rt is True
        assert decoder.rt_encoder is not None
        # 3 features, so 66/3 = 22 each
        assert decoder._feature_dim == 22
        assert decoder._n_precursor_features == 3

    def test_concatenative_indivisible_dim_raises(self, alphabet):
        """Test that concatenative mode raises error for indivisible dim_model."""
        with pytest.raises(ValueError, match="must be divisible"):
            PeptideDecoder(
                dim_model=65,  # Not divisible by 2
                n_head=5,
                n_layers=1,
                alphabet=alphabet,
                precursor_encoding_mode="concatenative",
                include_rt=False,
            )

    def test_concatenative_with_rt_indivisible_raises(self, alphabet):
        """Test concatenative mode with RT raises for dim_model not divisible by 3."""
        with pytest.raises(ValueError, match="must be divisible"):
            PeptideDecoder(
                dim_model=64,  # Not divisible by 3
                n_head=4,
                n_layers=1,
                alphabet=alphabet,
                precursor_encoding_mode="concatenative",
                include_rt=True,
            )


class TestPrecursorEncodingForward:
    """Tests for forward pass with different precursor encoding configurations."""

    def test_forward_additive_output_shape(self, alphabet):
        """Test forward pass output shape in additive mode."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="additive",
            include_rt=False,
        )

        batch_size = 2
        # precursors: [neutral_mass, charge, precursor_mz]
        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        memory = torch.randn(batch_size, 10, 64)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)

        logits, tokens = decoder(None, precursors, memory, memory_mask)
        assert logits.shape == (batch_size, 1, alphabet.vocab_size)

    def test_forward_concatenative_output_shape(self, alphabet):
        """Test forward pass output shape in concatenative mode."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concatenative",
            include_rt=False,
        )

        batch_size = 2
        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        memory = torch.randn(batch_size, 10, 64)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)

        logits, tokens = decoder(None, precursors, memory, memory_mask)
        assert logits.shape == (batch_size, 1, alphabet.vocab_size)

    def test_forward_additive_with_rt(self, alphabet):
        """Test forward pass with RT feature in additive mode."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="additive",
            include_rt=True,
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

        logits, tokens = decoder(None, precursors, memory, memory_mask)
        assert logits.shape == (batch_size, 1, alphabet.vocab_size)

    def test_forward_concatenative_with_rt(self, alphabet):
        """Test forward pass with RT feature in concatenative mode."""
        decoder = PeptideDecoder(
            dim_model=66,  # Divisible by 3
            n_head=6,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concatenative",
            include_rt=True,
        )

        batch_size = 2
        precursors = torch.tensor(
            [
                [500.0, 2.0, 250.0, 0.5],
                [600.0, 3.0, 200.0, 0.7],
            ]
        )
        memory = torch.randn(batch_size, 10, 66)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)

        logits, tokens = decoder(None, precursors, memory, memory_mask)
        assert logits.shape == (batch_size, 1, alphabet.vocab_size)

    def test_forward_with_sequences(self, alphabet):
        """Test forward pass with sequence tokens provided."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="additive",
            include_rt=False,
        )

        batch_size = 2
        seq_len = 5
        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        memory = torch.randn(batch_size, 10, 64)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)

        # Create some random token sequences
        sequences = torch.randint(0, alphabet.vocab_size, (batch_size, seq_len))

        logits, tokens = decoder(sequences, precursors, memory, memory_mask)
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
        )

        # New decoder with explicit defaults
        new_decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="additive",
            include_rt=False,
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
        )

        batch_size = 2
        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        memory = torch.randn(batch_size, 10, 64)
        memory_mask = torch.zeros(batch_size, 10, dtype=torch.bool)

        logits, tokens = decoder(None, precursors, memory, memory_mask)
        assert logits.shape == (batch_size, 1, alphabet.vocab_size)


class TestEncodePrecursorsMethod:
    """Tests for the _encode_precursors method."""

    def test_encode_precursors_additive_shape(self, alphabet):
        """Test _encode_precursors output shape in additive mode."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="additive",
            include_rt=False,
        )

        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        encoded = decoder._encode_precursors(precursors)
        assert encoded.shape == (2, 1, 64)

    def test_encode_precursors_concatenative_shape(self, alphabet):
        """Test _encode_precursors output shape in concatenative mode."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_head=4,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concatenative",
            include_rt=False,
        )

        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
        encoded = decoder._encode_precursors(precursors)
        # Should still output (batch, 1, dim_model) after concatenation
        assert encoded.shape == (2, 1, 64)

    def test_encode_precursors_with_rt_shape(self, alphabet):
        """Test _encode_precursors with RT included."""
        decoder = PeptideDecoder(
            dim_model=66,
            n_head=6,
            n_layers=1,
            alphabet=alphabet,
            precursor_encoding_mode="concatenative",
            include_rt=True,
        )

        precursors = torch.tensor(
            [
                [500.0, 2.0, 250.0, 0.5],
                [600.0, 3.0, 200.0, 0.7],
            ]
        )
        encoded = decoder._encode_precursors(precursors)
        assert encoded.shape == (2, 1, 66)
