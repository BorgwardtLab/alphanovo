"""Tests for fragment annotation head and label mapping."""

import pytest
import torch

from alphanovo.model.losses.fragment_annotation import (
    FragmentAnnotationHead,
    map_fragment_types,
)


@pytest.fixture
def head():
    return FragmentAnnotationHead(dim_model=16, noise_weight=0.1)


class TestMapFragmentTypes:
    def test_label_mapping(self):
        raw = torch.tensor([98, 121, 97, 99, 120, 122, 255])
        mapped = map_fragment_types(raw)
        expected = torch.tensor([0, 1, 2, 2, 2, 2, 3])
        assert torch.equal(mapped, expected)

    def test_ignore_index_passthrough(self):
        raw = torch.tensor([-100, 98, -100, 121])
        mapped = map_fragment_types(raw)
        assert mapped[0].item() == -100
        assert mapped[2].item() == -100
        assert mapped[1].item() == 0
        assert mapped[3].item() == 1

    def test_unknown_type_raises(self):
        raw = torch.tensor([98, 42, 121])
        with pytest.raises(ValueError, match="Unknown fragment type values"):
            map_fragment_types(raw)

    def test_batch_mapping(self):
        raw = torch.tensor([[98, 121, 255], [-100, 97, 122]])
        mapped = map_fragment_types(raw)
        expected = torch.tensor([[0, 1, 3], [-100, 2, 2]])
        assert torch.equal(mapped, expected)


class TestFragmentAnnotationHead:
    def test_output_scalar_with_grad(self, head):
        embeds = torch.randn(2, 10, 16, requires_grad=True)
        labels = torch.full((2, 10), 255, dtype=torch.long)
        labels[:, :3] = 98
        labels[:, 3:6] = 121
        loss = head(embeds, labels)
        assert loss.dim() == 0
        assert loss.requires_grad
        loss.backward()
        assert embeds.grad is not None

    def test_ignore_index(self, head):
        embeds = torch.randn(1, 5, 16)
        labels = torch.tensor([[98, 121, -100, -100, -100]])
        loss_with_padding = head(embeds, labels)
        loss_no_padding = head(embeds[:, :2], labels[:, :2])
        assert torch.allclose(loss_with_padding, loss_no_padding, atol=1e-5)

    def test_noise_weight_affects_loss(self):
        embeds = torch.randn(2, 10, 16)
        labels = torch.tensor([[98, 121, 255, 98, 121, 255, 98, 121, 255, 98]] * 2)

        head_low = FragmentAnnotationHead(dim_model=16, noise_weight=0.01)
        head_high = FragmentAnnotationHead(dim_model=16, noise_weight=1.0)
        head_low.head.weight = head_high.head.weight
        head_low.head.bias = head_high.head.bias

        loss_low = head_low(embeds, labels)
        loss_high = head_high(embeds, labels)
        assert not torch.isclose(loss_low, loss_high)

    def test_gradients_flow_to_head_weights(self, head):
        embeds = torch.randn(2, 10, 16, requires_grad=True)
        labels = torch.tensor([[98, 121, 255, 98, 121, 255, 98, 121, 255, 98]] * 2)
        loss = head(embeds, labels)
        loss.backward()
        assert head.head.weight.grad is not None
        assert head.head.bias.grad is not None
