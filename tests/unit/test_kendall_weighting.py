"""Tests for Kendall uncertainty weighting."""

import pytest
import torch

from alphanovo.model.losses.kendall_weighting import KendallUncertaintyWeighting


class TestKendallUncertaintyWeighting:
    def test_output_scalar(self):
        w = KendallUncertaintyWeighting(n_tasks=3)
        losses = [torch.tensor(1.0), torch.tensor(2.0), torch.tensor(0.5)]
        total = w(losses)
        assert total.dim() == 0

    def test_log_vars_learnable(self):
        w = KendallUncertaintyWeighting(n_tasks=3)
        assert w.log_vars.requires_grad

    def test_wrong_number_raises(self):
        w = KendallUncertaintyWeighting(n_tasks=3)
        with pytest.raises(ValueError, match="Expected 3"):
            w([torch.tensor(1.0), torch.tensor(2.0)])

    def test_high_log_var_downweights(self):
        w = KendallUncertaintyWeighting(n_tasks=2)
        with torch.no_grad():
            w.log_vars[0] = 0.0
            w.log_vars[1] = 10.0

        loss_a = torch.tensor(5.0, requires_grad=True)
        loss_b = torch.tensor(5.0, requires_grad=True)
        total = w([loss_a, loss_b])
        total.backward()

        assert loss_a.grad.abs() > loss_b.grad.abs()

    def test_gradients_flow_to_log_vars(self):
        w = KendallUncertaintyWeighting(n_tasks=2)
        losses = [torch.tensor(1.0), torch.tensor(2.0)]
        total = w(losses)
        total.backward()
        assert w.log_vars.grad is not None
