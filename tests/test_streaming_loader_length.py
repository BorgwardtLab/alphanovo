"""Natural worker-batch counts used by native Lightning restoration."""

from pathlib import Path

import pytest
import torch

from alphanovo.dataset.arrow_dataset import StreamingDataset
from alphanovo.model.datamodule import StreamingDataLoader
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.io import seed_worker
from tests.test_hf_streaming_dataset import _make_hf_split, _sample_shard_data_many


@pytest.fixture
def unequal_split(tmp_path: Path) -> Path:
    data = _sample_shard_data_many(66)
    data["sequence"] = ["PEPTIDEPEPTIDE" if index % 5 == 0 else "PEPTIDE" for index in range(66)]
    data["sequence_coverage"] = [0.1 if index % 3 == 0 else 0.9 for index in range(66)]
    boundaries = ((0, 5), (5, 26), (26, 36), (36, 66))
    shards = [{name: values[start:stop] for name, values in data.items()} for start, stop in boundaries]
    return _make_hf_split(tmp_path, "natural_lengths", shards)


def identity_collate(rows):
    return rows


def set_rank(monkeypatch, rank, world_size):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)


def make_loader(split, workers, *, shuffle=True, filtered=False):
    dataset = StreamingDataset(
        split,
        is_preprocessed=True,
        shuffle=shuffle,
        shuffle_buffer_size=7,
        seed=3407,
        min_sequence_coverage=0.5 if filtered else 0.0,
        alphabet=Alphabet() if filtered else None,
        max_length=8 if filtered else None,
    )
    return StreamingDataLoader(
        dataset,
        batch_size=4,
        num_workers=workers,
        drop_last=True,
        collate_fn=identity_collate,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(19),
    )


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("shuffle", [False, True])
def test_length_matches_natural_worker_exhaustion(unequal_split, monkeypatch, workers, filtered, shuffle):
    for epoch in (0, 3):
        for rank in range(2):
            set_rank(monkeypatch, rank, 2)
            loader = make_loader(unequal_split, workers, shuffle=shuffle, filtered=filtered)
            loader.dataset.set_epoch(epoch)
            expected = len(loader)
            batches = list(loader)
            assert len(batches) == expected
            assert all(len(batch) == 4 for batch in batches)
            ids = [row["spec_idx"] for batch in batches for row in batch]
            assert len(ids) == len(set(ids))
            if filtered:
                assert all(index % 3 and index % 5 for index in ids)


@pytest.mark.parametrize("workers", [0, 2])
def test_unfiltered_rank_stepping_length_matches_exhaustion(unequal_split, monkeypatch, workers):
    for rank in range(3):
        set_rank(monkeypatch, rank, 3)
        loader = make_loader(unequal_split, workers)
        expected = len(loader)
        assert len(list(loader)) == expected


def test_filtered_rank_stepping_does_not_invent_a_length(unequal_split, monkeypatch):
    set_rank(monkeypatch, 0, 3)
    loader = make_loader(unequal_split, 2, filtered=True)
    with pytest.raises(ValueError, match="divisible by world size"):
        len(loader)


@pytest.mark.parametrize("workers", [0, 2])
def test_nan_coverage_length_matches_existing_stream_predicate(tmp_path, workers):
    data = _sample_shard_data_many(9)
    data["sequence"] = ["PEPTIDE"] * 9
    data["sequence_coverage"] = [float("nan"), float("nan"), *([0.9] * 6), 0.1]
    split = _make_hf_split(tmp_path, "nan_coverage", [data])
    loader = make_loader(split, workers, shuffle=False, filtered=True)
    assert len(loader) == 2
    batches = list(loader)
    assert len(batches) == 2
    assert [row["spec_idx"] for batch in batches for row in batch] == list(range(8))
