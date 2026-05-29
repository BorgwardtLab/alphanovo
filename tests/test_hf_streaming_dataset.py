import itertools
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from datasets import DatasetInfo
from pyarrow import ipc

from alphanovo.dataset.arrow_dataset import StreamingDataset, read_hf_split_num_examples


def _write_stream(path: Path, data: dict[str, list]) -> None:
    table = pa.Table.from_pydict(data)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


@pytest.fixture
def hf_split_with_metadata(tmp_path: Path) -> Path:
    root = tmp_path / "hf_dataset"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    _write_stream(split_dir / "data-00000-of-00001.arrow", _sample_shard_data())
    dataset_info = DatasetInfo(splits={"train": {"name": "train", "num_examples": 2, "num_bytes": 0}})
    dataset_info.write_to_directory(str(root))
    return split_dir


def _sample_shard_data() -> dict[str, list]:
    return {
        "charge": [2, 3],
        "precursor_mz": [500.0, 600.0],
        "precursor_mz_observed": [500.2, 599.8],
        "rt": [10.0, 20.0],
        "rt_norm": [0.1, 0.2],
        "mods": ["", "Oxidation"],
        "mod_sites": ["", "3"],
        "sequence": ["PEPTIDE", "MPEPTIDE"],
        "nAA": [7, 8],
        "spec_idx": [0, 1],
        "mzs": [[100.0, 200.0], [300.0, 400.0, 500.0]],
        "intensities": [[10.0, 20.0], [30.0, 40.0, 50.0]],
        "sequence_coverage": [0.5, 0.9],
    }


def _sample_shard_data_many(n_rows: int = 10) -> dict[str, list]:
    return {
        "charge": [2 for _ in range(n_rows)],
        "precursor_mz": [500.0 + i for i in range(n_rows)],
        "precursor_mz_observed": [500.25 + i for i in range(n_rows)],
        "rt": [10.0 + i for i in range(n_rows)],
        "rt_norm": [0.1 + i * 0.01 for i in range(n_rows)],
        "mods": ["" for _ in range(n_rows)],
        "mod_sites": ["" for _ in range(n_rows)],
        "sequence": [f"PEPTIDE_{i}" for i in range(n_rows)],
        "nAA": [8 for _ in range(n_rows)],
        "spec_idx": list(range(n_rows)),
        "mzs": [[100.0 + i, 200.0 + i] for i in range(n_rows)],
        "intensities": [[10.0 + i, 20.0 + i] for i in range(n_rows)],
        "sequence_coverage": [0.8 for _ in range(n_rows)],
    }


def _sample_shard_data_precursor_precision() -> dict[str, list]:
    return {
        "charge": [3],
        "precursor_mz": [363.6666],
        "rt": [10.0],
        "rt_norm": [0.1],
        "mods": [""],
        "mod_sites": [""],
        "sequence": [""],
        "nAA": [0],
        "spec_idx": [1560],
        "mzs": [[100.0, 200.0]],
        "intensities": [[10.0, 20.0]],
        "sequence_coverage": [0.5],
    }


@pytest.fixture
def hf_split_with_metadata_many(tmp_path: Path) -> Path:
    root = tmp_path / "hf_dataset_many"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)

    data = _sample_shard_data_many(10)
    first_shard = {key: values[:5] for key, values in data.items()}
    second_shard = {key: values[5:] for key, values in data.items()}
    _write_stream(split_dir / "data-00000-of-00002.arrow", first_shard)
    _write_stream(split_dir / "data-00001-of-00002.arrow", second_shard)

    dataset_info = DatasetInfo(splits={"train": {"name": "train", "num_examples": 10, "num_bytes": 0}})
    dataset_info.write_to_directory(str(root))
    return split_dir


def test_hf_streaming_dataset_yields_expected(hf_split_with_metadata: Path) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
    )

    assert dataset.global_num_examples == 2
    items = list(itertools.islice(dataset, 2))
    assert len(items) == 2

    first = items[0]
    assert first["sequence"] == "PEPTIDE"
    assert np.allclose(first["mzs"], np.array([100.0, 200.0], dtype=np.float32))
    assert np.allclose(first["intensities"], np.array([10.0, 20.0], dtype=np.float32))

    second = items[1]
    assert second["sequence"] == "MPEPTIDE"
    assert np.allclose(second["mzs"], np.array([300.0, 400.0, 500.0], dtype=np.float32))
    assert np.allclose(second["intensities"], np.array([30.0, 40.0, 50.0], dtype=np.float32))


def test_hf_streaming_dataset_sequence_coverage_filter(hf_split_with_metadata: Path) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata,
        is_preprocessed=True,
        min_sequence_coverage=0.7,
        shuffle_buffer_size=100,
        seed=42,
    )

    items = list(dataset)
    assert len(items) == 1
    assert items[0]["sequence"] == "MPEPTIDE"


def test_hf_streaming_dataset_casts_precursor_mz_to_float32(tmp_path: Path) -> None:
    root = tmp_path / "hf_precursor_precision"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    _write_stream(split_dir / "data-00000-of-00001.arrow", _sample_shard_data_precursor_precision())
    dataset_info = DatasetInfo(splits={"train": {"name": "train", "num_examples": 1, "num_bytes": 0}})
    dataset_info.write_to_directory(str(root))

    dataset = StreamingDataset(
        root_dir=split_dir,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
    )

    item = next(iter(dataset))
    assert float(item["precursor_mz"]) == float(np.float32(363.6666))
    assert float(item["model_precursor_mz"]) == float(np.float32(363.6666))


def test_hf_streaming_dataset_uses_observed_precursor_mz_when_present(hf_split_with_metadata: Path) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
    )

    item = next(iter(dataset))
    assert float(item["precursor_mz"]) == float(np.float32(500.0))
    assert float(item["precursor_mz_observed"]) == float(np.float32(500.2))
    assert float(item["model_precursor_mz"]) == float(np.float32(500.2))


def test_read_hf_split_num_examples_reads_dataset_metadata(hf_split_with_metadata: Path) -> None:
    assert read_hf_split_num_examples(hf_split_with_metadata) == 2


def test_read_hf_split_num_examples_requires_dataset_info(tmp_path: Path) -> None:
    split_dir = tmp_path / "train"
    split_dir.mkdir(parents=True)
    _write_stream(split_dir / "data-00000-of-00001.arrow", _sample_shard_data())

    with pytest.raises(FileNotFoundError):
        read_hf_split_num_examples(split_dir)


def test_read_hf_split_num_examples_requires_split_entry(tmp_path: Path) -> None:
    root = tmp_path / "hf_dataset"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    _write_stream(split_dir / "data-00000-of-00001.arrow", _sample_shard_data())

    dataset_info = DatasetInfo(splits={"validation": {"name": "validation", "num_examples": 1, "num_bytes": 0}})
    dataset_info.write_to_directory(str(root))

    with pytest.raises(KeyError):
        read_hf_split_num_examples(split_dir)


def test_hf_streaming_dataset_set_epoch_changes_shuffle_order(hf_split_with_metadata_many: Path) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata_many,
        is_preprocessed=True,
        shuffle=True,
        shuffle_buffer_size=100,
        seed=123,
    )

    dataset.set_epoch(0)
    epoch0 = [int(item["spec_idx"]) for item in dataset]
    dataset.set_epoch(1)
    epoch1 = [int(item["spec_idx"]) for item in dataset]

    assert sorted(epoch0) == list(range(10))
    assert sorted(epoch1) == list(range(10))
    assert epoch0 != epoch1


def test_hf_streaming_dataset_uses_split_dataset_by_node(
    monkeypatch: pytest.MonkeyPatch, hf_split_with_metadata_many: Path
) -> None:
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.is_available", lambda: True)
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.get_world_size", lambda: 2)

    per_rank_indices: dict[int, list[int]] = {}
    for rank in (0, 1):
        monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.get_rank", lambda rank=rank: rank)
        dataset = StreamingDataset(
            root_dir=hf_split_with_metadata_many,
            is_preprocessed=True,
            shuffle=False,
            shuffle_buffer_size=100,
            seed=42,
        )
        per_rank_indices[rank] = [int(item["spec_idx"]) for item in dataset]

    rank0 = set(per_rank_indices[0])
    rank1 = set(per_rank_indices[1])
    assert rank0
    assert rank1
    assert rank0.isdisjoint(rank1)
    assert rank0 | rank1 == set(range(10))


def test_hf_streaming_dataset_set_epoch_changes_shuffle_order_after_split_by_node(
    monkeypatch: pytest.MonkeyPatch, hf_split_with_metadata_many: Path
) -> None:
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.is_available", lambda: True)
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.get_world_size", lambda: 2)
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.get_rank", lambda: 0)

    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata_many,
        is_preprocessed=True,
        shuffle=True,
        shuffle_buffer_size=100,
        seed=123,
    )

    dataset.set_epoch(0)
    epoch0 = [int(item["spec_idx"]) for item in dataset]
    dataset.set_epoch(1)
    epoch1 = [int(item["spec_idx"]) for item in dataset]

    assert epoch0
    assert epoch1
    assert epoch0 != epoch1
