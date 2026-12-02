"""Tests for the native distributed sampling contract.

The project now relies on Lightning's distributed sampler injection for map-style
datasets instead of a custom sampler. These tests lock down the expected behavior
for training and evaluation.
"""

import pytest
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset
from torch.utils.data.distributed import DistributedSampler

from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.model.mixins.evaluation import DistributedEvalMixin
from alphanovo.tokenizers import Alphabet


class _DummyIterableDataset(torch.utils.data.IterableDataset):
    """Minimal iterable dataset used to test DataLoader policy."""

    def __iter__(self):
        yield from range(8)


def _count_native_train_samples(n_samples: int, world_size: int, batch_size: int) -> int:
    """Count total training samples consumed across ranks.

    Parameters
    ----------
    n_samples : int
        Dataset size.
    world_size : int
        Number of DDP ranks.
    batch_size : int
        Per-rank batch size.

    Returns
    -------
    int
        Total number of samples processed across all ranks.
    """
    dataset = TensorDataset(torch.arange(n_samples))
    total_processed = 0

    for rank in range(world_size):
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=True,
        )
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=True,
        )
        total_processed += sum(batch[0].numel() for batch in dataloader)

    return total_processed


def _native_eval_indices(n_samples: int, world_size: int) -> list[torch.Tensor]:
    """Return per-rank evaluation indices from DistributedSampler."""
    dataset = TensorDataset(torch.arange(n_samples))
    per_rank_indices: list[torch.Tensor] = []
    for rank in range(world_size):
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
        per_rank_indices.append(torch.tensor(list(iter(sampler)), dtype=torch.long))
    return per_rank_indices


@pytest.mark.parametrize(
    ("n_samples", "world_size", "batch_size"),
    [
        (17, 2, 4),
        (23, 3, 3),
        (31, 4, 2),
        (100, 4, 8),
        (101, 8, 4),
    ],
)
def test_native_training_matches_global_drop_last_math(n_samples: int, world_size: int, batch_size: int) -> None:
    """Native sampling matches the previous global train-sample count."""
    processed = _count_native_train_samples(
        n_samples=n_samples,
        world_size=world_size,
        batch_size=batch_size,
    )
    expected = (n_samples // (batch_size * world_size)) * (batch_size * world_size)
    assert processed == expected


@pytest.mark.parametrize(
    ("n_samples", "world_size"),
    [
        (1, 2),
        (7, 2),
        (10, 3),
        (17, 4),
        (103, 8),
    ],
)
def test_eval_ownership_dedup_recovers_exact_dataset(n_samples: int, world_size: int) -> None:
    """Ownership masking deduplicates padded eval samples back to exactly N."""
    per_rank_indices = _native_eval_indices(n_samples=n_samples, world_size=world_size)
    sizes = [len(indices) for indices in per_rank_indices]
    all_indices = torch.cat(per_rank_indices) if per_rank_indices else torch.empty(0, dtype=torch.long)

    if n_samples % world_size != 0:
        assert all_indices.numel() > n_samples

    owned_indices: list[int] = []
    for rank, local_indices in enumerate(per_rank_indices):
        mask = DistributedEvalMixin._build_ownership_mask(
            all_spec_idx=all_indices,
            sizes=sizes,
            world_size=world_size,
            rank=rank,
        )
        owned_indices.extend(local_indices[mask].tolist())

    assert len(owned_indices) == n_samples
    assert set(owned_indices) == set(range(n_samples))


def test_datamodule_exposes_native_sampler_contract() -> None:
    """DataModule dataloaders should use native DataLoader sampler defaults."""
    datamodule = DeNovoDataModule(
        alphabet=Alphabet(),
        train_batch_size=4,
        eval_batch_size=4,
        n_workers=0,
        hf_shuffle_buffer_size=100_000,
        precursor_match_mode="window",
        sort_by_precursor_mass=False,
    )
    dataset = TensorDataset(torch.arange(16))

    datamodule.train_dataset = dataset
    datamodule.valid_dataset = dataset
    datamodule.test_dataset = dataset
    datamodule._test_include_labels = True

    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()
    test_loader = datamodule.test_dataloader()
    predict_loader = datamodule.predict_dataloader(include_labels=True)

    assert isinstance(train_loader.sampler, RandomSampler)
    assert train_loader.drop_last is True

    assert isinstance(val_loader.sampler, SequentialSampler)
    assert val_loader.drop_last is False

    assert isinstance(test_loader.sampler, SequentialSampler)
    assert test_loader.drop_last is False

    assert isinstance(predict_loader.sampler, SequentialSampler)
    assert predict_loader.drop_last is False


def test_datamodule_distributed_sampler_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Distributed sampler policy should be phase-specific and explicit."""
    monkeypatch.setattr("alphanovo.model.datamodule.dist.is_initialized", lambda: True)
    monkeypatch.setattr("alphanovo.model.datamodule.dist.get_world_size", lambda: 4)
    monkeypatch.setattr("alphanovo.model.datamodule.dist.get_rank", lambda: 1)

    datamodule = DeNovoDataModule(
        alphabet=Alphabet(),
        train_batch_size=4,
        eval_batch_size=4,
        n_workers=0,
        hf_shuffle_buffer_size=100_000,
        precursor_match_mode="window",
        sort_by_precursor_mass=False,
    )
    dataset = TensorDataset(torch.arange(32))

    datamodule.train_dataset = dataset
    datamodule.valid_dataset = dataset
    datamodule.test_dataset = dataset
    datamodule._test_include_labels = True

    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()
    test_loader = datamodule.test_dataloader()
    predict_loader = datamodule.predict_dataloader(include_labels=True)

    assert isinstance(train_loader.sampler, DistributedSampler)
    assert train_loader.sampler.drop_last is True

    assert isinstance(val_loader.sampler, DistributedSampler)
    assert val_loader.sampler.drop_last is False

    assert isinstance(test_loader.sampler, DistributedSampler)
    assert test_loader.sampler.drop_last is False

    assert isinstance(predict_loader.sampler, SequentialSampler)


def test_datamodule_iterable_eval_loaders_use_configured_workers() -> None:
    """Iterable eval loaders should keep the configured worker count."""
    datamodule = DeNovoDataModule(
        alphabet=Alphabet(),
        train_batch_size=4,
        eval_batch_size=4,
        n_workers=2,
        hf_shuffle_buffer_size=100_000,
        precursor_match_mode="window",
        sort_by_precursor_mass=False,
    )

    datamodule.valid_dataset = _DummyIterableDataset()
    datamodule.test_dataset = _DummyIterableDataset()
    datamodule._test_include_labels = True

    val_loader = datamodule.val_dataloader()
    test_loader = datamodule.test_dataloader()
    predict_loader = datamodule.predict_dataloader(include_labels=True)

    assert val_loader.num_workers == 2
    assert test_loader.num_workers == 2
    assert predict_loader.num_workers == 2
