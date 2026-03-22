"""Tests for masked peak prediction."""

import torch

from alphanovo.model.losses.masked_peak import MaskedPeakPrediction


class TestMaskedPeakPrediction:
    def test_scalar_loss(self):
        head = MaskedPeakPrediction(dim_model=16)
        student = torch.randn(2, 10, 16)
        teacher = torch.randn(2, 10, 16)
        mask = torch.rand(2, 10) > 0.5
        loss = head(student, teacher, mask)
        assert loss.dim() == 0

    def test_gradients_to_predictor(self):
        head = MaskedPeakPrediction(dim_model=16)
        student = torch.randn(2, 10, 16, requires_grad=True)
        teacher = torch.randn(2, 10, 16)
        mask = torch.ones(2, 10, dtype=torch.bool)
        loss = head(student, teacher, mask)
        loss.backward()
        assert student.grad is not None
        assert head.predictor[0].weight.grad is not None

    def test_empty_mask_zero_loss(self):
        head = MaskedPeakPrediction(dim_model=16)
        student = torch.randn(2, 10, 16)
        teacher = torch.randn(2, 10, 16)
        mask = torch.zeros(2, 10, dtype=torch.bool)
        loss = head(student, teacher, mask)
        assert loss.item() == 0.0

    def test_teacher_no_gradients(self):
        head = MaskedPeakPrediction(dim_model=16)
        student = torch.randn(2, 10, 16)
        teacher = torch.randn(2, 10, 16, requires_grad=True)
        mask = torch.ones(2, 10, dtype=torch.bool)
        loss = head(student, teacher, mask)
        loss.backward()
        assert teacher.grad is None

    def test_padding_excluded(self):
        head = MaskedPeakPrediction(dim_model=16)
        student = torch.randn(1, 5, 16)
        teacher = torch.randn(1, 5, 16)
        mask = torch.ones(1, 5, dtype=torch.bool)
        padding = torch.tensor([[False, False, True, True, True]])
        loss = head(student, teacher, mask, padding_mask=padding)

        loss_direct = head(student[:, :2], teacher[:, :2], mask[:, :2])
        assert torch.allclose(loss, loss_direct, atol=1e-5)
