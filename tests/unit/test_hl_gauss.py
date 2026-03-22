"""Tests for HL-Gauss histogram loss utilities."""

import pytest
import torch

from alphanovo.model.hl_gauss import (
    hl_gauss_expectation,
    hl_gauss_loss,
    hl_gauss_target,
    make_bin_edges,
)


@pytest.fixture
def bin_edges():
    return make_bin_edges(0.0, 100.0, 50)


@pytest.fixture
def bin_centers(bin_edges):
    return (bin_edges[:-1] + bin_edges[1:]) / 2


class TestMakeBinEdges:
    def test_shape(self):
        edges = make_bin_edges(0.0, 10.0, 5)
        assert edges.shape == (6,)

    def test_endpoints(self):
        edges = make_bin_edges(300.0, 5000.0, 256)
        assert edges[0].item() == pytest.approx(300.0)
        assert edges[-1].item() == pytest.approx(5000.0)

    def test_monotonic(self):
        edges = make_bin_edges(0.0, 100.0, 50)
        assert (edges[1:] > edges[:-1]).all()


class TestHlGaussTarget:
    def test_sums_to_one(self, bin_edges):
        values = torch.tensor([25.0, 50.0, 75.0])
        targets = hl_gauss_target(values, bin_edges, sigma=5.0)
        sums = targets.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_peak_at_correct_bin(self, bin_edges, bin_centers):
        value = torch.tensor([50.0])
        targets = hl_gauss_target(value, bin_edges, sigma=5.0)
        peak_bin = targets[0].argmax()
        assert abs(bin_centers[peak_bin].item() - 50.0) < 4.0

    def test_small_sigma_near_one_hot(self, bin_edges, bin_centers):
        value = torch.tensor([51.0])
        targets = hl_gauss_target(value, bin_edges, sigma=0.01)
        assert targets.max().item() > 0.9

    def test_batch_shape(self, bin_edges):
        values = torch.tensor([10.0, 20.0, 30.0])
        targets = hl_gauss_target(values, bin_edges, sigma=5.0)
        assert targets.shape == (3, 50)


class TestHlGaussLoss:
    def test_non_negative(self, bin_edges):
        logits = torch.randn(4, 50)
        targets = hl_gauss_target(torch.rand(4) * 100, bin_edges, sigma=5.0)
        loss = hl_gauss_loss(logits, targets)
        assert loss.item() >= 0

    def test_gradients_flow(self, bin_edges):
        logits = torch.randn(4, 50, requires_grad=True)
        targets = hl_gauss_target(torch.rand(4) * 100, bin_edges, sigma=5.0)
        loss = hl_gauss_loss(logits, targets)
        loss.backward()
        assert logits.grad is not None
        assert logits.grad.abs().sum() > 0


class TestHlGaussExpectation:
    def test_uniform_logits_give_mean(self, bin_centers):
        logits = torch.zeros(1, len(bin_centers))
        expected = hl_gauss_expectation(logits, bin_centers)
        assert expected.item() == pytest.approx(bin_centers.mean().item(), abs=0.1)

    def test_shape(self, bin_centers):
        logits = torch.randn(3, len(bin_centers))
        result = hl_gauss_expectation(logits, bin_centers)
        assert result.shape == (3,)
