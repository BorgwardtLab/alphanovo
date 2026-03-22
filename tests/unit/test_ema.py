"""Tests for EMA model wrapper."""

import torch
from torch import nn

from alphanovo.model.ema import EMAModel


class TestEMAModel:
    def test_initial_copy_matches_source(self):
        model = nn.Linear(4, 4)
        ema = EMAModel(model, decay=0.999)
        for ema_p, src_p in zip(ema.ema_model.parameters(), model.parameters(), strict=False):
            assert torch.equal(ema_p, src_p)

    def test_ema_params_no_grad(self):
        model = nn.Linear(4, 4)
        ema = EMAModel(model, decay=0.999)
        for p in ema.ema_model.parameters():
            assert not p.requires_grad

    def test_decay_one_no_change(self):
        model = nn.Linear(4, 4)
        ema = EMAModel(model, decay=1.0)
        old_params = [p.clone() for p in ema.ema_model.parameters()]

        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p))

        ema.update(model)
        for old_p, new_p in zip(old_params, ema.ema_model.parameters(), strict=False):
            assert torch.allclose(old_p, new_p, atol=1e-7)

    def test_decay_zero_instant_copy(self):
        model = nn.Linear(4, 4)
        ema = EMAModel(model, decay=0.0)

        with torch.no_grad():
            for p in model.parameters():
                p.fill_(42.0)

        ema.update(model)
        for p in ema.ema_model.parameters():
            assert torch.allclose(p, torch.full_like(p, 42.0))

    def test_ema_between_old_and_new(self):
        model = nn.Linear(4, 4, bias=False)
        ema = EMAModel(model, decay=0.9)
        old_val = model.weight.data.clone()

        with torch.no_grad():
            model.weight.fill_(100.0)

        ema.update(model)
        ema_val = ema.ema_model.weight.data.clone()

        assert (ema_val >= old_val.min()).all() or (ema_val <= 100.0).all()
        assert not torch.equal(ema_val, old_val)
        assert not torch.allclose(ema_val, torch.full_like(ema_val, 100.0))

    def test_forward_delegates(self):
        model = nn.Linear(4, 2)
        ema = EMAModel(model, decay=0.999)
        x = torch.randn(3, 4)
        out = ema(x)
        assert out.shape == (3, 2)

    def test_buffers_copied(self):
        model = nn.BatchNorm1d(4)
        ema = EMAModel(model, decay=0.999)

        x = torch.randn(8, 4)
        model(x)
        ema.update(model)

        for ema_b, src_b in zip(ema.ema_model.buffers(), model.buffers(), strict=False):
            assert torch.equal(ema_b, src_b)
