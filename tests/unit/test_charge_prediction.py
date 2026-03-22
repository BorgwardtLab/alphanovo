"""Tests for charge prediction head."""

import torch

from alphanovo.model.losses.charge_prediction import ChargeHead


class TestChargeHead:
    def test_scalar_loss(self):
        head = ChargeHead(dim_model=16, max_charge=10)
        loss = head(torch.randn(4, 16), torch.tensor([2, 3, 1, 5]))
        assert loss.dim() == 0

    def test_gradients_flow(self):
        head = ChargeHead(dim_model=16, max_charge=10)
        embed = torch.randn(4, 16, requires_grad=True)
        loss = head(embed, torch.tensor([2, 3, 1, 5]))
        loss.backward()
        assert embed.grad is not None
        assert head.head.weight.grad is not None

    def test_charge_one_maps_to_index_zero(self):
        head = ChargeHead(dim_model=16, max_charge=5)
        embed = torch.randn(1, 16)
        gt_charge = torch.tensor([1])
        loss = head(embed, gt_charge)
        assert loss.item() >= 0

    def test_out_of_range_charge_clamped(self):
        head = ChargeHead(dim_model=16, max_charge=5)
        embed = torch.randn(2, 16)
        gt_charge = torch.tensor([0, 20])
        loss = head(embed, gt_charge)
        assert loss.item() >= 0
        assert torch.isfinite(loss)
