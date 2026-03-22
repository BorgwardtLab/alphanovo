"""Tests for precursor mass head."""

import torch

from alphanovo.model.losses.precursor_mass import PrecursorMassHead


class TestPrecursorMassHead:
    def test_output_shapes(self):
        head = PrecursorMassHead(dim_model=16, n_bins=32)
        embed = torch.randn(4, 16)
        gt_mass = torch.rand(4) * 4700 + 300
        loss, logits = head(embed, gt_mass)
        assert loss.dim() == 0
        assert logits.shape == (4, 32)

    def test_loss_positive(self):
        head = PrecursorMassHead(dim_model=16, n_bins=32)
        loss, _ = head(torch.randn(4, 16), torch.rand(4) * 4700 + 300)
        assert loss.item() > 0

    def test_gradients_flow(self):
        head = PrecursorMassHead(dim_model=16, n_bins=32)
        embed = torch.randn(4, 16, requires_grad=True)
        loss, _ = head(embed, torch.rand(4) * 4700 + 300)
        loss.backward()
        assert embed.grad is not None
        assert embed.grad.abs().sum() > 0

    def test_trimming(self):
        head_full = PrecursorMassHead(dim_model=16, n_bins=32, trim_fraction=1.0)
        head_half = PrecursorMassHead(dim_model=16, n_bins=32, trim_fraction=0.5)
        head_half.load_state_dict(head_full.state_dict())

        embed = torch.randn(10, 16)
        gt_mass = torch.rand(10) * 4700 + 300

        loss_full, _ = head_full(embed, gt_mass)
        loss_half, _ = head_half(embed, gt_mass)

        assert loss_full.item() != loss_half.item()

    def test_buffers_registered(self):
        head = PrecursorMassHead(dim_model=16, n_bins=32)
        buffer_names = [name for name, _ in head.named_buffers()]
        assert "bin_edges" in buffer_names
        assert "bin_centers" in buffer_names
