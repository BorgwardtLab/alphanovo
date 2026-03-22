"""Tests for precursor detection head."""

import torch

from alphanovo.model.precursor_head import PrecursorDecoderLayer, PrecursorDetectionHead


class TestPrecursorDecoderLayer:
    def test_output_shape(self):
        layer = PrecursorDecoderLayer(dim_model=16, n_head=2, dim_feedforward=32)
        queries = torch.randn(2, 5, 16)
        memory = torch.randn(2, 20, 16)
        rope_k = torch.randn(2, 20, 8)
        out = layer(queries, memory, rope_k)
        assert out.shape == (2, 5, 16)

    def test_gradients_flow(self):
        layer = PrecursorDecoderLayer(dim_model=16, n_head=2, dim_feedforward=32)
        queries = torch.randn(2, 5, 16, requires_grad=True)
        memory = torch.randn(2, 20, 16)
        rope_k = torch.randn(2, 20, 8)
        out = layer(queries, memory, rope_k)
        out.sum().backward()
        assert queries.grad is not None

    def test_padding_respected(self):
        layer = PrecursorDecoderLayer(dim_model=16, n_head=2, dim_feedforward=32)
        layer.eval()
        queries = torch.randn(1, 3, 16)
        memory = torch.randn(1, 10, 16)
        rope_k = torch.randn(1, 10, 8)

        mask = torch.zeros(1, 10, dtype=torch.bool)
        out_no_mask = layer(queries, memory, rope_k)

        mask[:, 5:] = True
        out_mask = layer(queries, memory, rope_k, memory_padding_mask=mask)
        assert not torch.allclose(out_no_mask, out_mask, atol=1e-5)


class TestPrecursorDetectionHead:
    def test_output_keys_and_shapes(self):
        head = PrecursorDetectionHead(
            dim_model=16,
            n_head=2,
            dim_feedforward=32,
            n_queries=5,
            n_layers=1,
            n_bins=32,
            max_charge=6,
        )
        memory = torch.randn(2, 20, 16)
        mask = torch.zeros(2, 20, dtype=torch.bool)
        mz = torch.rand(2, 20) * 2000

        out = head(memory, mask, mz)
        assert out["mz_logits"].shape == (2, 5, 32)
        assert out["charge_logits"].shape == (2, 5, 6)
        assert out["confidence"].shape == (2, 5)
        assert out["sigma"].shape == (2, 5)

    def test_confidence_range(self):
        head = PrecursorDetectionHead(
            dim_model=16,
            n_head=2,
            dim_feedforward=32,
            n_queries=3,
            n_layers=1,
            n_bins=16,
        )
        out = head(
            torch.randn(4, 10, 16),
            torch.zeros(4, 10, dtype=torch.bool),
            torch.rand(4, 10) * 2000,
        )
        assert (out["confidence"] >= 0).all()
        assert (out["confidence"] <= 1).all()

    def test_sigma_positive(self):
        head = PrecursorDetectionHead(
            dim_model=16,
            n_head=2,
            dim_feedforward=32,
            n_queries=3,
            n_layers=1,
            n_bins=16,
        )
        out = head(
            torch.randn(4, 10, 16),
            torch.zeros(4, 10, dtype=torch.bool),
            torch.rand(4, 10) * 2000,
        )
        assert (out["sigma"] > 0).all()

    def test_different_inputs_different_predictions(self):
        head = PrecursorDetectionHead(
            dim_model=16,
            n_head=2,
            dim_feedforward=32,
            n_queries=3,
            n_layers=1,
            n_bins=16,
        )
        head.eval()
        mask = torch.zeros(1, 10, dtype=torch.bool)
        mz = torch.rand(1, 10) * 2000

        out_a = head(torch.randn(1, 10, 16), mask, mz)
        out_b = head(torch.randn(1, 10, 16), mask, mz)
        assert not torch.allclose(out_a["mz_logits"], out_b["mz_logits"], atol=1e-5)

    def test_buffers_registered(self):
        head = PrecursorDetectionHead(
            dim_model=16,
            n_head=2,
            dim_feedforward=32,
            n_queries=3,
            n_layers=1,
            n_bins=16,
        )
        buffer_names = [name for name, _ in head.named_buffers()]
        assert any("bin_edges" in n for n in buffer_names)
        assert any("bin_centers" in n for n in buffer_names)
