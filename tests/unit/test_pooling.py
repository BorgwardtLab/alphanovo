"""Tests for contrastive pooling modules."""

import pytest
import torch

from alphanovo.model.pooling import MaskedMeanPooler, QueryPooler


@pytest.fixture
def sequence_embeddings() -> torch.Tensor:
    """Create deterministic sequence embeddings for pooling tests."""
    return torch.tensor(
        [
            [[1.0, 0.0], [3.0, 0.0], [100.0, 0.0]],
            [[2.0, 2.0], [4.0, 4.0], [6.0, 6.0]],
        ]
    )


@pytest.fixture
def sequence_mask() -> torch.Tensor:
    """Create a padding mask aligned with the pooling fixture."""
    return torch.tensor(
        [
            [False, False, True],
            [False, True, False],
        ]
    )


class TestMaskedMeanPooler:
    def test_ignores_masked_positions(self, sequence_embeddings: torch.Tensor, sequence_mask: torch.Tensor) -> None:
        pooler = MaskedMeanPooler()

        pooled, _ = pooler(sequence_embeddings, sequence_mask)

        expected = torch.tensor(
            [
                [2.0, 0.0],
                [4.0, 4.0],
            ]
        )
        assert torch.allclose(pooled, expected)


class TestQueryPooler:
    def test_respects_mask(self) -> None:
        pooler = QueryPooler(dim_model=2)
        with torch.no_grad():
            pooler.query.copy_(torch.tensor([1.0, 0.0]))

        embeddings = torch.tensor([[[10.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
        mask = torch.tensor([[True, False, False]])

        pooled, _ = pooler(embeddings, mask)

        weights = torch.softmax(torch.tensor([1.0, 0.0]), dim=0)
        expected = weights[0] * embeddings[0, 1] + weights[1] * embeddings[0, 2]
        assert torch.allclose(pooled[0], expected)

    def test_reports_attention_diagnostics(
        self, sequence_embeddings: torch.Tensor, sequence_mask: torch.Tensor
    ) -> None:
        pooler = QueryPooler(dim_model=2)
        with torch.no_grad():
            pooler.query.copy_(torch.tensor([1.0, 0.0]))

        _, metrics = pooler(sequence_embeddings, sequence_mask)

        row0_weights = torch.softmax(torch.tensor([1.0, 3.0]), dim=0)
        row1_weights = torch.softmax(torch.tensor([2.0, 6.0]), dim=0)
        expected_entropy = torch.stack(
            [
                -(row0_weights * row0_weights.log()).sum(),
                -(row1_weights * row1_weights.log()).sum(),
            ]
        ).mean()
        expected_max_weight = torch.stack([row0_weights.max(), row1_weights.max()]).mean()

        assert torch.allclose(metrics["entropy"], expected_entropy)
        assert torch.allclose(metrics["max_weight"], expected_max_weight)

    def test_raises_on_all_masked_row(self) -> None:
        pooler = QueryPooler(dim_model=2)
        embeddings = torch.randn(1, 2, 2)
        mask = torch.tensor([[True, True]])

        with pytest.raises(ValueError, match="fully masked"):
            pooler(embeddings, mask)
