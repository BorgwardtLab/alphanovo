"""Resume streaming input and stochastic augmentation through the training loader."""

import copy
import itertools
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from alphanovo.dataset.arrow_dataset import StreamingDataset
from alphanovo.dataset.augmentation import AugmentationConfig
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.io import get_worker_rng
from tests.test_hf_streaming_dataset import _make_hf_split, _sample_shard_data_many
from tests.unit.distributed_utils import run_spawn_workers


@pytest.fixture
def resumable_split(tmp_path: Path) -> Path:
    data = _sample_shard_data_many(40)
    data["sequence"] = ["PEPTIDE"] * 40
    data["nAA"] = [7] * 40
    data["mzs"] = [[100.0 + index, 200.0 + index, 300.0 + index, 400.0 + index] for index in range(40)]
    data["intensities"] = [[0.1, 0.2, 0.4, 0.8]] * 40
    shards = [{key: values[:20] for key, values in data.items()}, {key: values[20:] for key, values in data.items()}]
    return _make_hf_split(tmp_path, "resumable", shards)


@pytest.fixture
def dataset_factory(resumable_split: Path):
    def make_dataset(*, shuffle: bool = False, seed: int = 42, buffer_size: int = 3) -> StreamingDataset:
        return StreamingDataset(
            resumable_split,
            is_preprocessed=True,
            shuffle_buffer_size=buffer_size,
            seed=seed,
            shuffle=shuffle,
        )

    return make_dataset


@pytest.fixture
def datamodule_factory(resumable_split: Path):
    def make_datamodule(*, workers: int, augmentation: bool = False, initialize: bool = True) -> DeNovoDataModule:
        cfg = AugmentationConfig(
            enabled=augmentation,
            peak_mask_prob=0.3,
            peak_mask_min_peaks=2,
            intensity_noise_sigma=0.1,
            mz_jitter_sigma_ppm=5.0,
            precursor_mz_noise_sigma_ppm=2.5,
        )
        datamodule = DeNovoDataModule(
            train_paths=str(resumable_split),
            valid_paths=str(resumable_split),
            dataset_type="streaming",
            alphabet=Alphabet(),
            precursor_match_mode="ppm",
            train_batch_size=2,
            eval_batch_size=2,
            is_preprocessed=True,
            shuffle_train=False,
            hf_shuffle_buffer_size=3,
            n_workers=workers,
            augmentation_config=cfg,
        )
        if initialize:
            datamodule.setup("fit")
        return datamodule

    return make_datamodule


def test_dataset_resume_continues_after_last_consumed_row(dataset_factory) -> None:
    dataset = dataset_factory()
    iterator = iter(dataset)
    assert [item["spec_idx"] for item in itertools.islice(iterator, 7)] == list(range(7))
    state = dataset.state_dict()
    expected = [item["spec_idx"] for item in iterator]
    resumed = dataset_factory()
    resumed.load_state_dict(state)
    resumed.set_epoch(0)

    assert [item["spec_idx"] for item in resumed] == expected == list(range(7, 40))


def test_dataset_new_epoch_discards_restored_cursor(dataset_factory) -> None:
    dataset = dataset_factory()
    list(itertools.islice(iter(dataset), 7))
    resumed = dataset_factory()
    resumed.load_state_dict(dataset.state_dict())
    resumed.set_epoch(1)

    assert sorted(item["spec_idx"] for item in resumed) == list(range(40))


@pytest.mark.parametrize("settings", [{"seed": 123}, {"shuffle": True}, {"buffer_size": 5}])
def test_dataset_rejects_resume_with_changed_stream_settings(dataset_factory, settings) -> None:
    dataset = dataset_factory()
    next(iter(dataset))
    resumed = dataset_factory(**settings)

    with pytest.raises(ValueError, match="identity"):
        resumed.load_state_dict(dataset.state_dict())


def test_dataset_rejects_resume_from_different_split(dataset_factory, tmp_path: Path) -> None:
    source = dataset_factory()
    other_split = _make_hf_split(tmp_path, "other", [_sample_shard_data_many(4)])
    resumed = StreamingDataset(other_split, is_preprocessed=True, shuffle_buffer_size=3, seed=42)

    with pytest.raises(ValueError, match="identity"):
        resumed.load_state_dict(source.state_dict())


def test_dataset_rejects_resume_with_changed_worker_assignment(dataset_factory, monkeypatch) -> None:
    source = dataset_factory()
    state = source.state_dict()
    resumed = dataset_factory()
    monkeypatch.setattr(
        "alphanovo.dataset.arrow_dataset.torch.utils.data.get_worker_info", lambda: SimpleNamespace(id=0, num_workers=2)
    )

    with pytest.raises(ValueError, match="identity"):
        resumed.load_state_dict(state)


def test_dataset_resume_restores_augmentation_rngs(dataset_factory) -> None:
    dataset = dataset_factory()
    iterator = iter(dataset)
    next(iterator)
    state = dataset.state_dict()
    expected_numpy = get_worker_rng().random(3)
    expected_python = random.getstate()
    random.seed(123)
    expected_torch = torch.rand(3)
    resumed = dataset_factory()
    resumed.load_state_dict(state)
    next(iter(resumed))

    np.testing.assert_array_equal(get_worker_rng().random(3), expected_numpy)
    assert random.getstate() == expected_python
    torch.testing.assert_close(torch.rand(3), expected_torch, rtol=0, atol=0)


def test_shuffled_dataset_resume_preserves_buffered_rows_exactly(dataset_factory) -> None:
    dataset = dataset_factory(shuffle=True)
    iterator = iter(dataset)
    consumed = [item["spec_idx"] for item in itertools.islice(iterator, 7)]
    state = dataset.state_dict()
    uninterrupted = [item["spec_idx"] for item in iterator]
    resumed = dataset_factory(shuffle=True)
    resumed.load_state_dict(state)
    resumed.set_epoch(0)
    resumed_indices = [item["spec_idx"] for item in resumed]

    assert resumed_indices == uninterrupted
    assert set(resumed_indices).isdisjoint(consumed)
    assert sorted(consumed + resumed_indices) == list(range(40))


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("augmentation", [False, True])
def test_training_loader_resumes_batches_with_worker_state(datamodule_factory, workers, augmentation, tmp_path) -> None:
    datamodule = datamodule_factory(workers=workers, augmentation=augmentation)
    loader = datamodule.train_dataloader()
    iterator = iter(loader)
    list(itertools.islice(iterator, 3))
    state = copy.deepcopy(loader.state_dict())
    checkpoint_path = tmp_path / "loader.pt"
    torch.save(state, checkpoint_path)
    expected_batches = list(iterator)
    resumed_module = datamodule_factory(workers=workers, augmentation=augmentation)
    resumed_loader = resumed_module.train_dataloader()
    resumed_loader.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=False))
    resumed_module.train_dataset.set_epoch(0)
    resumed_batches = list(resumed_loader)

    assert len(resumed_batches) == len(expected_batches) == 17
    for actual, expected in zip(resumed_batches, expected_batches, strict=True):
        torch.testing.assert_close(actual["spec_idx"], expected["spec_idx"], rtol=0, atol=0)
        torch.testing.assert_close(actual["spectra"], expected["spectra"], rtol=0, atol=0)
        torch.testing.assert_close(actual["precursors"], expected["precursors"], rtol=0, atol=0)


def test_evaluation_restarts_after_training_loader_resume(datamodule_factory) -> None:
    datamodule = datamodule_factory(workers=0)
    train_loader = datamodule.train_dataloader()
    next(iter(train_loader))
    train_loader.load_state_dict(train_loader.state_dict())

    assert next(iter(datamodule.val_dataloader()))["spec_idx"].tolist() == [0, 1]
    assert next(iter(datamodule.val_dataloader()))["spec_idx"].tolist() == [0, 1]


def _datamodule_spawn_worker(rank, _world_size, _init_method, datamodule, queue) -> None:
    training_state = datamodule._generator.get_state()
    evaluation_values = torch.rand(7, generator=datamodule._eval_generator).tolist()
    assert torch.equal(datamodule._generator.get_state(), training_state)
    queue.put((rank, torch.rand(5, generator=datamodule._generator).tolist(), evaluation_values))


@pytest.mark.parametrize("initialize", [False, True])
def test_spawn_preserves_independent_training_and_evaluation_generators(datamodule_factory, initialize) -> None:
    datamodule = datamodule_factory(workers=0, initialize=initialize)
    torch.rand(3, generator=datamodule._generator)
    torch.rand(11, generator=datamodule._eval_generator)
    training_state = datamodule._generator.get_state()
    evaluation_state = datamodule._eval_generator.get_state()
    expected_training = torch.rand(5, generator=torch.Generator().set_state(training_state)).tolist()
    expected_evaluation = torch.rand(7, generator=torch.Generator().set_state(evaluation_state)).tolist()

    results = run_spawn_workers(_datamodule_spawn_worker, extra_args=(datamodule,), timeout=60)

    assert sorted(results) == [(rank, expected_training, expected_evaluation) for rank in range(2)]
    assert torch.equal(datamodule._generator.get_state(), training_state)
    assert torch.equal(datamodule._eval_generator.get_state(), evaluation_state)
