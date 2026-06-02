"""Tests for instrument context conditioning functionality."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from alphabase.constants.atom import MASS_PROTON

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.context_lookup import ContextLookup
from alphanovo.dataset.dataset import BaseSpectraDataset
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig, project_context
from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.encoder import SpectrumEncoder


class TestContextLookup:
    """Tests for ContextLookup class."""

    def test_get_context(self, tmp_path: Path):
        """Test key format construction and dtype conversion."""
        raw_values = [0.1, 0.2, 0.3] + [0.0] * 13
        context_file = tmp_path / "contexts.json"
        context_file.write_text(json.dumps({"project1/partition1/run001": raw_values}))

        lookup = ContextLookup(context_file)
        context = lookup.get_context("project1", "partition1", "run001")

        assert context is not None
        assert context.shape == (16,)
        assert context.dtype == np.float32
        # ContextLookup applies * 6 scaling
        np.testing.assert_array_almost_equal(context, [v * 6 for v in raw_values])

    def test_invalid_dimension(self, tmp_path: Path):
        """Test shape validation rejects wrong dimensions."""
        context_file = tmp_path / "contexts.json"
        context_file.write_text(json.dumps({"key": [0.1] * 10}))

        with pytest.raises(ValueError, match="expected \\(16,\\)"):
            ContextLookup(context_file)

    def test_custom_dimension(self, tmp_path: Path):
        """Test context_dim parameter works."""
        context_file = tmp_path / "contexts.json"
        context_file.write_text(json.dumps({"project1/partition1/run001": [0.1] * 32}))

        lookup = ContextLookup(context_file, context_dim=32)
        context = lookup.get_context("project1", "partition1", "run001")
        assert context is not None
        assert context.shape == (32,)


class TestCollatorWithContext:
    """Tests for Collator class with context support."""

    @staticmethod
    def _build_item(**overrides) -> dict:
        ds = BaseSpectraDataset()
        ds._columns = ["charge", "precursor_mz", "rt_norm", "mods", "mod_sites", "sequence", "nAA", "spec_idx"]
        row = {
            "charge": 2,
            "precursor_mz": 500.0,
            "rt_norm": 0.5,
            "mods": "",
            "mod_sites": "",
            "sequence": "PEPTIDE",
            "nAA": 7,
            "spec_idx": 0,
        }
        item = ds._build_item(row, np.array([100.0, 200.0, 300.0]), np.array([1.0, 0.5, 0.2]))
        item.update(overrides)
        return item

    def test_collator_without_context(self, alphabet):
        """Collator should work without context enabled."""
        result = Collator(alphabet, include_context=False)([self._build_item()])
        assert "context" not in result

    def test_collator_with_context(self, alphabet):
        """Collator should include context when enabled."""
        rng = np.random.default_rng(42)
        context_vec = rng.standard_normal(16).astype(np.float32)
        result = Collator(alphabet, include_context=True)([self._build_item(context=context_vec)])
        assert "context" in result
        assert result["context"].shape == (1, 16)
        np.testing.assert_array_almost_equal(result["context"].numpy()[0], context_vec)

    def test_collator_includes_isolation_windows_when_columns_are_present(self, alphabet):
        """Collator should expose per-spectrum isolation windows as a separate tensor."""
        collator = Collator(alphabet)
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
                "isolation_window_target_mz": 500.1,
                "isolation_window_lower_offset": 0.4,
                "isolation_window_upper_offset": 0.6,
                "mzs": np.array([100.0, 200.0, 300.0]),
                "intensities": np.array([1.0, 0.5, 0.2]),
            }
        ]

        result = collator(batch)

        assert "isolation_windows" in result
        assert torch.allclose(result["isolation_windows"], torch.tensor([[500.1, 0.4, 0.6]]))

    def test_collator_converts_none_isolation_window_values_to_nan(self, alphabet):
        """Collator should normalize missing isolation values before tensor construction."""
        collator = Collator(alphabet)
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
                "isolation_window_target_mz": None,
                "isolation_window_lower_offset": None,
                "isolation_window_upper_offset": None,
                "mzs": np.array([100.0, 200.0, 300.0]),
                "intensities": np.array([1.0, 0.5, 0.2]),
            }
        ]

        result = collator(batch)

        assert torch.isnan(result["isolation_windows"]).all()

    def test_collator_rejects_partial_isolation_window_columns(self, alphabet):
        """Isolation-window metadata must be complete when provided."""
        collator = Collator(alphabet)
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
                "isolation_window_target_mz": 500.1,
                "mzs": np.array([100.0, 200.0, 300.0]),
                "intensities": np.array([1.0, 0.5, 0.2]),
            }
        ]

        with pytest.raises(ValueError, match="Missing isolation window columns"):
            collator(batch)


class TestEncoderWithContext:
    """Tests for SpectrumEncoder with context conditioning."""

    def test_encoder_without_context(self):
        """Encoder should work without context."""
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, use_context=False)
        spectra = torch.randn(2, 10, 2)
        latent, mask, encoder_mz, _ = encoder(spectra)

        assert latent.shape == (2, 11, 64)  # 10 peaks + 1 spectrum token
        assert mask.shape == (2, 11)
        assert encoder_mz.shape == (2, 11)

    def test_encoder_with_context(self):
        """Encoder should incorporate context when provided."""
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, use_context=True)
        spectra = torch.randn(2, 10, 2)
        context = torch.randn(2, 64)

        latent, _mask, encoder_mz, _ = encoder(spectra, context=context)
        assert latent.shape == (2, 11, 64)
        assert encoder_mz.shape == (2, 11)

    def test_encoder_context_ignored_when_disabled(self):
        """Encoder should ignore context when use_context=False."""
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, use_context=False)
        spectra = torch.randn(2, 10, 2)
        context = torch.randn(2, 64)

        # Should work without error, context is ignored
        latent1, _, _, _ = encoder(spectra)
        latent2, _, _, _ = encoder(spectra, context=context)

        # Results should be the same since context is ignored
        torch.testing.assert_close(latent1, latent2)


class TestEncoderWithPrecursorPseudoPeak:
    """Tests for encoder precursor pseudo-peaks."""

    def test_encoder_with_precursor_pseudo_peak(self):
        """Encoder should prepend a precursor pseudo-peak after CLS."""
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, use_precursor_pseudo_peak=True)
        spectra = torch.randn(2, 10, 2)
        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])

        latent, mask, encoder_mz, _ = encoder(spectra, precursors=precursors)

        assert latent.shape == (2, 12, 64)
        assert mask.shape == (2, 12)
        assert encoder_mz.shape == (2, 12)
        torch.testing.assert_close(encoder_mz[:, 0], torch.zeros(2))
        torch.testing.assert_close(encoder_mz[:, 1], precursors[:, 0] + MASS_PROTON)

    def test_encoder_precursor_pseudo_peak_requires_precursors(self):
        """Encoder should require precursor features when pseudo-peaks are enabled."""
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, use_precursor_pseudo_peak=True)
        spectra = torch.randn(2, 10, 2)

        with pytest.raises(ValueError, match="precursors must be provided"):
            encoder(spectra)

    def test_encoder_with_neutral_and_charge2_precursor_pseudo_peaks(self):
        """Encoder should prepend z=1 and synthetic z=2 precursor anchors after CLS."""
        encoder = SpectrumEncoder(
            dim_model=64,
            n_layers=1,
            use_precursor_pseudo_peak=True,
            use_precursor_pseudo_peak_charge2=True,
        )
        spectra = torch.randn(2, 10, 2)
        precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])

        latent, mask, encoder_mz, _ = encoder(spectra, precursors=precursors)

        expected_charge2_anchor = (precursors[:, 0] + (2.0 * MASS_PROTON)) / 2.0
        assert latent.shape == (2, 13, 64)
        assert mask.shape == (2, 13)
        assert encoder_mz.shape == (2, 13)
        assert encoder.peak_token_start_idx == 3
        torch.testing.assert_close(encoder_mz[:, 0], torch.zeros(2))
        torch.testing.assert_close(encoder_mz[:, 1], precursors[:, 0] + MASS_PROTON)
        torch.testing.assert_close(encoder_mz[:, 2], expected_charge2_anchor)
        torch.testing.assert_close(2.0 * encoder_mz[:, 2], precursors[:, 0] + (2.0 * MASS_PROTON))


class TestDecoderWithContext:
    """Tests for PeptideDecoder with context conditioning."""

    def test_decoder_without_context(self, alphabet):
        """Decoder should work without context."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            use_context=False,
            max_length=100,
        )

        sequences = torch.randint(0, 20, (2, 5))
        precursors = torch.randn(2, 3)
        memory = torch.randn(2, 11, 64)
        memory_mask = torch.zeros(2, 11, dtype=torch.bool)
        encoder_mz = torch.randn(2, 11)

        logits = decoder(sequences, precursors, memory, memory_mask, encoder_mz).logits
        assert logits.shape[0] == 2
        assert logits.shape[2] == alphabet.vocab_size

    def test_decoder_with_context(self, alphabet):
        """Decoder should incorporate context when provided."""
        decoder = PeptideDecoder(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            use_context=True,
            max_length=100,
        )

        sequences = torch.randint(0, 20, (2, 5))
        precursors = torch.randn(2, 3)
        memory = torch.randn(2, 11, 64)
        memory_mask = torch.zeros(2, 11, dtype=torch.bool)
        encoder_mz = torch.randn(2, 11)
        context = torch.randn(2, 64)

        logits = decoder(sequences, precursors, memory, memory_mask, encoder_mz, context=context).logits
        assert logits.shape[0] == 2


class TestAlphaNovoWithContext:
    """Tests for AlphaNovo model with context conditioning."""

    def test_model_without_context(self, alphabet):
        """AlphaNovo should work without context."""
        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=False),
        )

        assert model.use_context is False
        assert model.context_projection is None

    def test_model_with_context(self, alphabet):
        """AlphaNovo should configure context components when enabled."""
        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=True, location="decoder"),
        )

        assert model.use_context is True
        assert model.context_projection is not None
        assert model.default_context is not None
        assert model.default_context.shape == (64,)

    def test_project_context_with_batch_context(self, alphabet):
        """project_context should project context from batch."""
        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=True),
        )

        batch = {
            "spectra": torch.randn(2, 10, 2),
            "context": torch.randn(2, 16),
        }
        context = project_context(
            batch,
            config=model.context_config,
            projection=model.context_projection,
            default_context=model.default_context,
        )
        assert context is not None
        assert context.shape == (2, 64)

    def test_context_location_decoder_only(self, alphabet):
        """Context should only be used in decoder when location='decoder'."""
        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=True, location="decoder"),
        )

        assert model.encoder.use_context is False
        assert model.decoder.use_context is True

    def test_context_location_encoder_only(self, alphabet):
        """Context should only be used in encoder when location='encoder'."""
        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=True, location="encoder"),
        )

        assert model.encoder.use_context is True
        assert model.decoder.use_context is False

    def test_context_location_both(self, alphabet):
        """Context should be used in both when location='both'."""
        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=True, location="encoder_decoder"),
        )

        assert model.encoder.use_context is True
        assert model.decoder.use_context is True

    def test_project_context_dropout(self, alphabet):
        """Context dropout should replace all contexts with default when dropout=1.0."""
        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=True, dropout=1.0),
        )
        model.train()  # Enable training mode - dropout only applies in train mode

        batch = {
            "spectra": torch.randn(4, 10, 2),
            "context": torch.ones(4, 16),  # All ones, distinct from default
        }

        context = project_context(
            batch,
            config=model.context_config,
            projection=model.context_projection,
            default_context=model.default_context,
        )

        # With 100% dropout, all contexts should be replaced with default_context
        # default_context is initialized to zeros, so projected default should be predictable
        assert context is not None
        assert context.shape == (4, 64)
        # All samples should have the same context (the default)
        torch.testing.assert_close(context[0], context[1])
        torch.testing.assert_close(context[0], context[2])
        torch.testing.assert_close(context[0], context[3])

    def test_project_context_no_dropout_when_zero(self, alphabet):
        """Context dropout should not apply when dropout=0.0."""
        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=True, dropout=0.0),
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

        context = project_context(
            batch,
            config=model.context_config,
            projection=model.context_projection,
            default_context=model.default_context,
        )

        # With 0% dropout, contexts should remain distinct after projection
        assert context is not None
        assert context.shape == (4, 64)
        # Samples should have different contexts (not all replaced with default)
        assert not torch.allclose(context[0], context[1])

    def test_project_context_no_dropout_in_eval_mode(self, alphabet):
        """Context dropout should not apply in eval mode, even with dropout > 0."""

        model = AlphaNovo(
            dim_model=64,
            n_layers=1,
            alphabet=alphabet,
            context_config=ContextConfig(enabled=True, dropout=1.0),
        )
        model.eval()  # Eval mode - no dropout should occur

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

        context = project_context(
            batch,
            config=model.context_config,
            projection=model.context_projection,
            default_context=model.default_context,
        )

        # In eval mode, dropout should NOT apply - contexts should remain distinct
        assert context is not None
        assert context.shape == (4, 64)
        # Samples should have different contexts (dropout disabled in eval)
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
        # ContextLookup applies * 6 scaling
        np.testing.assert_array_almost_equal(result, [0.6] * 16)

    def test_lookup_context_returns_zeros_when_not_found(self, tmp_path: Path):
        """_lookup_context should return zeros for missing context."""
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
        result = dataset._lookup_context(item)
        assert result is not None
        assert result.shape == (16,)
        np.testing.assert_array_equal(result, np.zeros(16, dtype=np.float32))
