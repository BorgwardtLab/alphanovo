"""Exact bounded shuffling across Arrow cursors, workers, and restarts."""

import copy
import itertools
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from alphabase.peptide.fragment import UNANNOTATED_TYPE
from datasets import load_dataset
from datasets.distributed import split_dataset_by_node
from torch.utils.data import DataLoader
from torchdata.stateful_dataloader import StatefulDataLoader

from alphanovo.dataset.arrow_dataset import StreamingDataset
from alphanovo.dataset.augmentation import AugmentationConfig, build_augmentation
from alphanovo.utils.io import seed_worker
from tests.test_hf_streaming_dataset import _make_hf_split, _sample_shard_data_many


def _identity_collate(items):
    return items


@pytest.fixture
def shuffled_split(tmp_path: Path) -> Path:
    data = _sample_shard_data_many(1232)
    data["sequence"] = ["PEPTIDE"] * 1232
    data["mzs"] = [[100.0 * peak + i for peak in range(1, 9)] for i in range(1232)]
    data["intensities"] = [[0.01, 0.02, 0.04, 0.08, 0.1, 0.2, 0.4, 0.8]] * 1232
    data["fragment_types"] = [[UNANNOTATED_TYPE, 0, UNANNOTATED_TYPE, 0, UNANNOTATED_TYPE, 0, 0, 0]] * 1232
    data["fragment_charges"] = [[0, 1, 0, 1, 0, 1, 1, 1]] * 1232
    data["fragment_numbers"] = [[0, 1, 0, 2, 0, 3, 4, 5]] * 1232
    return _make_hf_split(
        tmp_path,
        "exact_shuffle",
        [{key: values[start : start + 308] for key, values in data.items()} for start in range(0, 1232, 308)],
    )


@pytest.fixture
def multi_batch_split(tmp_path: Path) -> Path:
    data = _sample_shard_data_many(51)
    split = _make_hf_split(tmp_path, "record_batches", [data])
    shard = next(split.glob("*.arrow"))
    table = pa.Table.from_pydict(data)
    with pa.OSFile(str(shard), "wb") as target, pa.ipc.new_stream(target, table.schema) as writer:
        for batch in table.to_batches(max_chunksize=4):
            writer.write_batch(batch)
    return split


def _dataset(split, *, buffer=7, seed=3407, augmentation=False):
    cfg = AugmentationConfig(
        enabled=augmentation,
        peak_mask_prob=0.1,
        peak_mask_min_peaks=5,
        intensity_noise_sigma=0.1,
        mz_jitter_sigma_ppm=5.0,
    )
    return StreamingDataset(
        split,
        is_preprocessed=True,
        shuffle=True,
        shuffle_buffer_size=buffer,
        seed=seed,
        augmentation=build_augmentation(cfg),
        precursor_mz_noise_ppm=2.5 if augmentation else 0.0,
        peak_field_columns=("fragment_types", "fragment_charges", "fragment_numbers") if augmentation else (),
    )


def _loader(dataset, workers):
    return StatefulDataLoader(
        dataset,
        batch_size=4,
        num_workers=workers,
        collate_fn=_identity_collate,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(19),
    )


def _assert_items_equal(actual, expected):
    assert [item["spec_idx"] for item in actual] == [item["spec_idx"] for item in expected]
    for actual_item, expected_item in zip(actual, expected, strict=True):
        for key in ("mzs", "intensities"):
            np.testing.assert_array_equal(actual_item[key], expected_item[key])
        for key in ("fragment_types", "fragment_charges", "fragment_numbers"):
            if key in expected_item:
                np.testing.assert_array_equal(actual_item[key], expected_item[key])
        assert actual_item["model_precursor_mz"] == expected_item["model_precursor_mz"]


@pytest.mark.parametrize("consumed", [1, 1001, 1227, 1232])
def test_shuffled_dataset_exact_resume_in_refill_index_chunk_and_drain(shuffled_split, consumed):
    source = _dataset(shuffled_split)
    iterator = iter(source)
    consumed_items = list(itertools.islice(iterator, consumed))
    state = copy.deepcopy(source.state_dict())
    expected = list(iterator)
    restored = _dataset(shuffled_split)
    restored.load_state_dict(state)
    actual = list(restored)

    _assert_items_equal(actual, expected)
    assert sorted(item["spec_idx"] for item in consumed_items + actual) == list(range(1232))


@pytest.mark.parametrize("buffer", [1, 7, 2000])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("epoch", [0, 1, 3])
def test_uninterrupted_shuffle_matches_hf_shard_worker_and_epoch_order(shuffled_split, workers, epoch, buffer):
    source = _dataset(shuffled_split, buffer=buffer)
    source.set_epoch(epoch)
    actual = [item["spec_idx"] for batch in _loader(source, workers) for item in batch]
    reference = load_dataset(
        "arrow", data_files={"train": sorted(map(str, shuffled_split.glob("*.arrow")))}, split="train", streaming=True
    ).shuffle(seed=3407, buffer_size=buffer)
    reference.set_epoch(epoch)
    expected = [
        item["spec_idx"]
        for batch in DataLoader(reference, batch_size=4, num_workers=workers, collate_fn=_identity_collate)
        for item in batch
    ]

    assert actual == expected
    assert sorted(actual) == list(range(1232))


@pytest.mark.parametrize("workers", [0, 2])
def test_shuffled_loader_exact_augmented_batches_after_multiple_disk_restarts(shuffled_split, workers, tmp_path):
    source = _dataset(shuffled_split, augmentation=True)
    source.set_epoch(2)
    loader = _loader(source, workers)
    iterator = iter(loader)
    list(itertools.islice(iterator, 3))
    initial = copy.deepcopy(loader.state_dict())
    expected = list(iterator)
    checkpoint = tmp_path / "loader.pt"
    state = initial
    actual = []
    for take in (5, 295, None):
        torch.save(state, checkpoint)
        resumed_dataset = _dataset(shuffled_split, augmentation=True)
        resumed_loader = _loader(resumed_dataset, workers)
        resumed_loader.load_state_dict(torch.load(checkpoint, weights_only=False))
        resumed_dataset.set_epoch(2)
        resumed_iterator = iter(resumed_loader)
        actual.extend(list(resumed_iterator) if take is None else itertools.islice(resumed_iterator, take))
        state = copy.deepcopy(resumed_loader.state_dict())

    _assert_items_equal([item for batch in actual for item in batch], [item for batch in expected for item in batch])


def test_shuffled_resume_rejects_changed_arrow_file(shuffled_split):
    source = _dataset(shuffled_split)
    next(iter(source))
    state = source.state_dict()
    first_shard = sorted(shuffled_split.glob("*.arrow"))[0]
    with first_shard.open("ab") as handle:
        handle.write(b"changed")
    restored = _dataset(shuffled_split)

    with pytest.raises(ValueError, match="identity"):
        restored.load_state_dict(state)


@pytest.mark.parametrize("world_size", [2, 3])
def test_shuffled_rank_partition_matches_hf_and_exact_resume(shuffled_split, world_size, monkeypatch):
    all_ids = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    for rank in range(world_size):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=rank: rank)
        source = _dataset(shuffled_split)
        source.set_epoch(1)
        reference = load_dataset(
            "arrow",
            data_files={"train": sorted(map(str, shuffled_split.glob("*.arrow")))},
            split="train",
            streaming=True,
        ).shuffle(seed=3407, buffer_size=7)
        reference = split_dataset_by_node(reference, rank=rank, world_size=world_size)
        reference.set_epoch(1)
        expected = [item["spec_idx"] for item in reference]
        iterator = iter(source)
        head = list(itertools.islice(iterator, 17))
        restored = _dataset(shuffled_split)
        restored.load_state_dict(source.state_dict())
        actual = [item["spec_idx"] for item in head + list(restored)]

        assert actual == expected
        all_ids.extend(actual)
    assert sorted(all_ids) == list(range(1232))
    assert len(set(all_ids)) == len(all_ids)


def test_shuffle_checkpoint_contains_only_compact_ordered_row_references(shuffled_split):
    source = _dataset(shuffled_split, buffer=100)
    next(iter(source))
    state = source.state_dict()["iterable"]

    assert state["buffer"].nbytes == 100 * 8
    assert state["buffer"].dtype == np.uint64


@pytest.mark.parametrize("workers", [0, 2])
def test_dataset_resume_then_new_epoch_preserves_shuffle_and_augmentation(shuffled_split, workers):
    source = _dataset(shuffled_split, augmentation=True)
    loader = _loader(source, workers)
    iterator = iter(loader)
    list(itertools.islice(iterator, 3))
    state = copy.deepcopy(loader.state_dict())
    saved_generator = loader.generator.get_state()
    list(iterator)
    source.set_epoch(1)
    next_epoch_reference = _loader(source, workers)
    next_epoch_reference.generator.set_state(saved_generator)
    next_epoch_expected = list(next_epoch_reference)

    restored = _dataset(shuffled_split, augmentation=True)
    restored_loader = _loader(restored, workers)
    restored_loader.load_state_dict(state)
    list(restored_loader)
    restored.set_epoch(1)
    next_epoch_loader = _loader(restored, workers)
    next_epoch_loader.generator.set_state(saved_generator)
    actual = list(next_epoch_loader)

    _assert_items_equal(
        [item for batch in actual for item in batch], [item for batch in next_epoch_expected for item in batch]
    )


@pytest.mark.parametrize("consumed", [3, 26, 48])
def test_row_references_seek_exactly_across_arrow_record_batches(multi_batch_split, consumed):
    source = _dataset(multi_batch_split)
    iterator = iter(source)
    list(itertools.islice(iterator, consumed))
    state = source.state_dict()
    expected = list(iterator)
    restored = _dataset(multi_batch_split)
    restored.load_state_dict(state)

    _assert_items_equal(list(restored), expected)
