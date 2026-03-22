"""Tests for Hungarian matching and detection loss."""

import torch

from alphanovo.model.hl_gauss import make_bin_edges
from alphanovo.model.hungarian import (
    build_cost_matrix,
    compute_detection_loss,
    hungarian_match,
)


class TestBuildCostMatrix:
    def test_shape(self):
        pred_mz_logits = torch.randn(2, 5, 32)
        pred_charge_logits = torch.randn(2, 5, 10)
        pred_conf = torch.sigmoid(torch.randn(2, 5))
        gt_mz = torch.rand(2, 3) * 2000
        gt_charge = torch.randint(1, 6, (2, 3)).float()
        bin_centers = (make_bin_edges(300.0, 2000.0, 32)[:-1] + make_bin_edges(300.0, 2000.0, 32)[1:]) / 2

        cost = build_cost_matrix(
            pred_mz_logits,
            pred_charge_logits,
            pred_conf,
            gt_mz,
            gt_charge,
            bin_centers,
        )
        assert cost.shape == (2, 5, 3)

    def test_perfect_match_lowest_diagonal(self):
        bin_edges = make_bin_edges(300.0, 2000.0, 32)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        gt_mz = bin_centers[:3].unsqueeze(0)
        pred_mz_logits = torch.zeros(1, 3, 32)
        for i in range(3):
            pred_mz_logits[0, i, i] = 100.0

        pred_charge_logits = torch.zeros(1, 3, 10)
        gt_charge = torch.tensor([[1.0, 2.0, 3.0]])
        for i in range(3):
            pred_charge_logits[0, i, int(gt_charge[0, i].item()) - 1] = 100.0

        pred_conf = torch.ones(1, 3) * 0.99

        cost = build_cost_matrix(
            pred_mz_logits,
            pred_charge_logits,
            pred_conf,
            gt_mz,
            gt_charge,
            bin_centers,
        )

        for i in range(3):
            assert cost[0, i, i] <= cost[0, i].min() + 0.01


class TestHungarianMatch:
    def test_returns_correct_count(self):
        cost = torch.randn(2, 5, 3)
        matches = hungarian_match(cost)
        assert len(matches) == 2
        for pred_idx, gt_idx in matches:
            assert pred_idx.shape == gt_idx.shape
            assert pred_idx.shape[0] == 3

    def test_k_greater_than_n_gt(self):
        cost = torch.randn(1, 10, 2)
        matches = hungarian_match(cost)
        pred_idx, gt_idx = matches[0]
        assert pred_idx.shape[0] == 2

    def test_device_preserved(self):
        cost = torch.randn(1, 3, 2)
        matches = hungarian_match(cost)
        pred_idx, gt_idx = matches[0]
        assert pred_idx.device == cost.device


class TestComputeDetectionLoss:
    def _make_predictions(self, b=2, k=5, n_bins=32, max_charge=10):
        return {
            "mz_logits": torch.randn(b, k, n_bins),
            "charge_logits": torch.randn(b, k, max_charge),
            "confidence": torch.sigmoid(torch.randn(b, k)),
        }

    def test_all_losses_scalar(self):
        preds = self._make_predictions()
        gt_mz = torch.rand(2, 3) * 2000
        gt_charge = torch.randint(1, 6, (2, 3)).float()
        bin_edges = make_bin_edges(300.0, 2000.0, 32)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        cost = build_cost_matrix(
            preds["mz_logits"],
            preds["charge_logits"],
            preds["confidence"],
            gt_mz,
            gt_charge,
            bin_centers,
        )
        matches = hungarian_match(cost)
        losses = compute_detection_loss(preds, gt_mz, gt_charge, matches, bin_edges)

        for name, loss in losses.items():
            assert loss.dim() == 0, f"{name} is not scalar"

    def test_gradients_flow(self):
        preds = self._make_predictions()
        preds["mz_logits"].requires_grad_(requires_grad=True)
        gt_mz = torch.rand(2, 3) * 2000
        gt_charge = torch.randint(1, 6, (2, 3)).float()
        bin_edges = make_bin_edges(300.0, 2000.0, 32)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        cost = build_cost_matrix(
            preds["mz_logits"],
            preds["charge_logits"],
            preds["confidence"].detach(),
            gt_mz,
            gt_charge,
            bin_centers,
        )
        matches = hungarian_match(cost)
        losses = compute_detection_loss(preds, gt_mz, gt_charge, matches, bin_edges)
        losses["mz_loss"].backward()
        assert preds["mz_logits"].grad is not None

    def test_no_object_weight_scales_unmatched(self):
        preds = self._make_predictions(b=1, k=5)
        gt_mz = torch.rand(1, 1) * 2000
        gt_charge = torch.tensor([[2.0]])
        bin_edges = make_bin_edges(300.0, 2000.0, 32)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        cost = build_cost_matrix(
            preds["mz_logits"],
            preds["charge_logits"],
            preds["confidence"],
            gt_mz,
            gt_charge,
            bin_centers,
        )
        matches = hungarian_match(cost)

        losses_low = compute_detection_loss(
            preds,
            gt_mz,
            gt_charge,
            matches,
            bin_edges,
            no_object_weight=0.01,
        )
        losses_high = compute_detection_loss(
            preds,
            gt_mz,
            gt_charge,
            matches,
            bin_edges,
            no_object_weight=10.0,
        )
        assert losses_low["confidence_loss"] < losses_high["confidence_loss"]
