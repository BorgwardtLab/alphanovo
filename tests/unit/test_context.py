"""Tests for instrument context conditioning functionality."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from alphanovo.dataset.context import ContextLookup
from alphanovo.dataset.dataset import BaseSpectraDataset


class TestContextLookup:
    """Tests for ContextLookup class."""

    def test_init_no_path(self):
        """ContextLookup should work without a path."""
        lookup = ContextLookup()
        assert len(lookup._contexts) == 0
        assert lookup.get_context("proj", "part", "raw") is None

    def test_load_valid_context_file(self, tmp_path: Path):
        """ContextLookup should load valid context files."""
        context_data = {
            "project1/partition1/run001": [0.1] * 16,
            "project1/partition1/run002": [0.2] * 16,
        }
        context_file = tmp_path / "contexts.json"
        with open(context_file, "w") as f:
            json.dump(context_data, f)

        lookup = ContextLookup(context_file)
        assert len(lookup._contexts) == 2
        assert "project1/partition1/run001" in lookup._contexts

    def test_get_context(self, tmp_path: Path):
        """ContextLookup should return correct context vectors."""
        expected = [0.1, 0.2, 0.3] + [0.0] * 13
        context_data = {"project1/partition1/run001": expected}
        context_file = tmp_path / "contexts.json"
        with open(context_file, "w") as f:
            json.dump(context_data, f)

        lookup = ContextLookup(context_file)
        context = lookup.get_context("project1", "partition1", "run001")

        assert context is not None
        assert context.shape == (16,)
        assert context.dtype == np.float32
        np.testing.assert_array_almost_equal(context, expected)

    def test_get_context_not_found(self, tmp_path: Path):
        """ContextLookup should return None for missing contexts."""
        context_data = {"project1/partition1/run001": [0.1] * 16}
        context_file = tmp_path / "contexts.json"
        with open(context_file, "w") as f:
            json.dump(context_data, f)

        lookup = ContextLookup(context_file)
        assert lookup.get_context("nonexistent", "partition", "run") is None

    def test_invalid_dimension(self, tmp_path: Path):
        """ContextLookup should raise error for wrong dimension."""
        context_data = {"project1/partition1/run001": [0.1] * 10}  # Wrong dimension
        context_file = tmp_path / "contexts.json"
        with open(context_file, "w") as f:
            json.dump(context_data, f)

        with pytest.raises(ValueError, match="expected \\(16,\\)"):
            ContextLookup(context_file)

    def test_custom_dimension(self, tmp_path: Path):
        """ContextLookup should support custom dimensions."""
        context_data = {"project1/partition1/run001": [0.1] * 32}
        context_file = tmp_path / "contexts.json"
        with open(context_file, "w") as f:
            json.dump(context_data, f)

        lookup = ContextLookup(context_file, context_dim=32)
        context = lookup.get_context("project1", "partition1", "run001")
        assert context is not None
        assert context.shape == (32,)

    def test_file_not_found(self, tmp_path: Path):
        """ContextLookup should raise FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError):
            ContextLookup(tmp_path / "nonexistent.json")

    def test_keys_access(self, tmp_path: Path):
        """ContextLookup._contexts should expose all keys."""
        context_data = {
            "project1/partition1/run001": [0.1] * 16,
            "project2/partition2/run002": [0.2] * 16,
        }
        context_file = tmp_path / "contexts.json"
        with open(context_file, "w") as f:
            json.dump(context_data, f)

        lookup = ContextLookup(context_file)
        keys = list(lookup._contexts.keys())
        assert len(keys) == 2
        assert "project1/partition1/run001" in keys
        assert "project2/partition2/run002" in keys


class TestCollatorWithContext:
    """Tests for Collator class with context support."""

    @pytest.fixture
    def alphabet(self):
        """Fixture for alphabet."""
        from alphanovo.tokenizers import Alphabet

        return Alphabet()

    def test_collator_without_context(self, alphabet):
        """Collator should work without context enabled."""
        from alphanovo.dataset.collate import Collator

        collator = Collator(alphabet, include_context=False)
        batch = [
            {
                "charge": 2,
                "precursor_mz": 500.0,
                "rt_norm": 0.5,
                "mods": "",
                "mod_sites": "",
                "sequence": "PEPTIDE",
                "nAA": 7,
                "spec_idx": 0,
                "mzs": np.array([100.0, 200.0, 300.0]),
                "intensities": np.array([1.0, 0.5, 0.2]),
            }
        ]

        result = collator(batch)
        assert "context" not in result

    def test_collator_with_context(self, alphabet):
        """Collator should include context when enabled."""
        from alphanovo.dataset.collate import Collator

        collator = Collator(alphabet, include_context=True)
        rng = np.random.default_rng(42)
        context_vec = rng.standard_normal(16).astype(np.float32)
        batch = [
            {
                "charge": 2,
                "precursor_mz": 500.0,
                "rt_norm": 0.5,
                "mods": "",
                "mod_sites": "",
                "sequence": "PEPTIDE",
                "nAA": 7,
                "spec_idx": 0,
                "mzs": np.array([100.0, 200.0, 300.0]),
                "intensities": np.array([1.0, 0.5, 0.2]),
                "context": context_vec,
            }
        ]

        result = collator(batch)
        assert "context" in result
        assert result["context"].shape == (1, 16)
        np.testing.assert_array_almost_equal(result["context"].numpy()[0], context_vec)


class TestEncoderWithContext:
    """Tests for SpectrumEncoder with context conditioning."""

    def test_encoder_without_context(self):
        """Encoder should work without context."""
        from alphanovo.model.encoder import SpectrumEncoder

        encoder = SpectrumEncoder(dim_model=64, n_layers=1, use_context=False)
        spectra = torch.randn(2, 10, 2)
        latent, mask = encoder(spectra)

        assert latent.shape == (2, 11, 64)  # 10 peaks + 1 spectrum token
        assert mask.shape == (2, 11)

    def test_encoder_with_context(self):
        """Encoder should incorporate context when provided."""
        from alphanovo.model.encoder import SpectrumEncoder

        encoder = SpectrumEncoder(dim_model=64, n_layers=1, use_context=True)
        spectra = torch.randn(2, 10, 2)
        context = torch.randn(2, 64)

        latent, mask = encoder(spectra, context=context)
        assert latent.shape == (2, 11, 64)

    def test_encoder_context_ignored_when_disabled(self):
        """Encoder should ignore context when use_context=False."""
        from alphanovo.model.encoder import SpectrumEncoder

        encoder = SpectrumEncoder(dim_model=64, n_layers=1, use_context=False)
        spectra = torch.randn(2, 10, 2)
        context = torch.randn(2, 64)

        # Should work without error, context is ignored
        latent1, _ = encoder(spectra)
        latent2, _ = encoder(spectra, context=context)

        # Results should be the same since context is ignored
        torch.testing.assert_close(latent1, latent2)


class TestDecoderWithContext:
    """Tests for PeptideDecoder with context conditioning."""

    @pytest.fixture
    def alphabet(self):
        """Fixture for alphabet."""
        from alphanovo.tokenizers import Alphabet

        return Alphabet()

    def test_decoder_without_context(self, alphabet):
        """Decoder should work without context."""
        from alphanovo.model.decoder import PeptideDecoder

        decoder = PeptideDecoder(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            use_context=False,
        )

        sequences = torch.randint(0, 20, (2, 5))
        precursors = torch.randn(2, 3)
        memory = torch.randn(2, 11, 64)
        memory_mask = torch.zeros(2, 11, dtype=torch.bool)

        logits, tokens = decoder(sequences, precursors, memory, memory_mask)
        assert logits.shape[0] == 2
        assert logits.shape[2] == alphabet.vocab_size

    def test_decoder_with_context(self, alphabet):
        """Decoder should incorporate context when provided."""
        from alphanovo.model.decoder import PeptideDecoder

        decoder = PeptideDecoder(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            use_context=True,
        )

        sequences = torch.randint(0, 20, (2, 5))
        precursors = torch.randn(2, 3)
        memory = torch.randn(2, 11, 64)
        memory_mask = torch.zeros(2, 11, dtype=torch.bool)
        context = torch.randn(2, 64)

        logits, tokens = decoder(sequences, precursors, memory, memory_mask, context=context)
        assert logits.shape[0] == 2


class TestAlphaNovoWithContext:
    """Tests for AlphaNovo model with context conditioning."""

    @pytest.fixture
    def alphabet(self):
        """Fixture for alphabet."""
        from alphanovo.tokenizers import Alphabet

        return Alphabet()

    def test_model_without_context(self, alphabet):
        """AlphaNovo should work without context."""
        from alphanovo.model.alphanovo import AlphaNovo

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_dim=0,  # Disabled
        )

        assert model.use_context is False
        assert model.context_projection is None

    def test_model_with_context(self, alphabet):
        """AlphaNovo should configure context components when enabled."""
        from alphanovo.model.alphanovo import AlphaNovo

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_dim=16,
            context_location="decoder",
        )

        assert model.use_context is True
        assert model.context_projection is not None
        assert model.default_context is not None
        assert model.default_context.shape == (64,)

    def test_prepare_context_disabled(self, alphabet):
        """_prepare_context should return None when context disabled."""
        from alphanovo.model.alphanovo import AlphaNovo

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_dim=0,
        )

        batch = {"spectra": torch.randn(2, 10, 2)}
        context = model._prepare_context(batch)
        assert context is None

    def test_prepare_context_with_batch_context(self, alphabet):
        """_prepare_context should project context from batch."""
        from alphanovo.model.alphanovo import AlphaNovo

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_dim=16,
        )

        batch = {
            "spectra": torch.randn(2, 10, 2),
            "context": torch.randn(2, 16),
        }
        context = model._prepare_context(batch)
        assert context is not None
        assert context.shape == (2, 64)

    def test_prepare_context_default_fallback(self, alphabet):
        """_prepare_context should use default when no context in batch."""
        from alphanovo.model.alphanovo import AlphaNovo

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_dim=16,
        )

        batch = {"spectra": torch.randn(2, 10, 2)}
        context = model._prepare_context(batch)
        assert context is not None
        assert context.shape == (2, 64)
        # Should be the default context broadcasted
        torch.testing.assert_close(context[0], context[1])

    def test_context_location_decoder_only(self, alphabet):
        """Context should only be used in decoder when location='decoder'."""
        from alphanovo.model.alphanovo import AlphaNovo

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_dim=16,
            context_location="decoder",
        )

        assert model.encoder.use_context is False
        assert model.decoder.use_context is True

    def test_context_location_encoder_only(self, alphabet):
        """Context should only be used in encoder when location='encoder'."""
        from alphanovo.model.alphanovo import AlphaNovo

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_dim=16,
            context_location="encoder",
        )

        assert model.encoder.use_context is True
        assert model.decoder.use_context is False

    def test_context_location_both(self, alphabet):
        """Context should be used in both when location='both'."""
        from alphanovo.model.alphanovo import AlphaNovo

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_dim=16,
            context_location="both",
        )

        assert model.encoder.use_context is True
        assert model.decoder.use_context is True

    def test_prepare_context_dropout(self, alphabet):
        """Context dropout should replace all contexts with default when dropout=1.0."""
        from alphanovo.model.alphanovo import AlphaNovo

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_dim=16,
            context_dropout=1.0,  # 100% dropout for deterministic test
        )
        model.train()  # Enable training mode

        batch = {
            "spectra": torch.randn(4, 10, 2),
            "context": torch.ones(4, 16),  # All ones, distinct from default
        }

        context = model._prepare_context(batch, training=True)

        # With 100% dropout, all contexts should be replaced with default_context
        # default_context is initialized to zeros, so projected default should be predictable
        assert context is not None
        assert context.shape == (4, 64)
        # All samples should have the same context (the default)
        torch.testing.assert_close(context[0], context[1])
        torch.testing.assert_close(context[0], context[2])
        torch.testing.assert_close(context[0], context[3])

    def test_prepare_context_no_dropout_when_zero(self, alphabet):
        """Context dropout should not apply when dropout=0.0."""
        from alphanovo.model.alphanovo import AlphaNovo

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_dim=16,
            context_dropout=0.0,  # No dropout
        )
        model.train()

        # Use distinct context vectors for each sample
        context_input = torch.zeros(4, 16)
        context_input[0, 0] = 1.0
        context_input[1, 1] = 1.0
        context_input[2, 2] = 1.0
        context_input[3, 3] = 1.0

        batch = {
            "spectra": torch.randn(4, 10, 2),
            "context": context_input,
        }

        context = model._prepare_context(batch, training=True)

        # With 0% dropout, contexts should remain distinct after projection
        assert context is not None
        assert context.shape == (4, 64)
        # Samples should have different contexts (not all replaced with default)
        assert not torch.allclose(context[0], context[1])


class TestBaseSpectraDatasetLookupContext:
    """Tests for BaseSpectraDataset._lookup_context method."""

    def test_lookup_context_returns_none_when_no_lookup_configured(self):
        """_lookup_context should return None when no ContextLookup is configured."""

        class MockDataset(BaseSpectraDataset):
            pass

        dataset = MockDataset()
        item = {
            "metadata_project_name": "project",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "run",
        }
        result = dataset._lookup_context(item)
        assert result is None

    def test_lookup_context_returns_context_when_found(self, tmp_path: Path):
        """_lookup_context should return context vector when found."""
        context_data = {"project1/partition1/run001": [0.1] * 16}
        context_file = tmp_path / "contexts.json"
        with open(context_file, "w") as f:
            json.dump(context_data, f)

        class MockDataset(BaseSpectraDataset):
            pass

        dataset = MockDataset()
        dataset._context_lookup = ContextLookup(context_file)

        item = {
            "metadata_project_name": "project1",
            "metadata_partition_name": "partition1",
            "metadata_raw_name": "run001",
        }
        result = dataset._lookup_context(item)
        assert result is not None
        assert result.shape == (16,)
        np.testing.assert_array_almost_equal(result, [0.1] * 16)

    def test_lookup_context_raises_keyerror_when_not_found(self, tmp_path: Path):
        """_lookup_context should raise KeyError for missing context."""
        context_data = {"project1/partition1/run001": [0.1] * 16}
        context_file = tmp_path / "contexts.json"
        with open(context_file, "w") as f:
            json.dump(context_data, f)

        class MockDataset(BaseSpectraDataset):
            pass

        dataset = MockDataset()
        dataset._context_lookup = ContextLookup(context_file)

        item = {
            "metadata_project_name": "nonexistent",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "run",
        }
        with pytest.raises(KeyError, match="Context not found for: nonexistent/partition/run"):
            dataset._lookup_context(item)
