import itertools
from pathlib import Path

import datasets as hf_datasets
import numpy as np
import pyarrow as pa
import pytest
from pyarrow import ipc

from alphanovo.dataset.arrow_dataset import HFSpectraStreamingDataset, read_hf_split_num_examples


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
    dataset_info = hf_datasets.DatasetInfo(splits={"train": {"name": "train", "num_examples": 2, "num_bytes": 0}})
    dataset_info.write_to_directory(str(root))
    return split_dir


def _sample_shard_data() -> dict[str, list]:
    return {
        "charge": [2, 3],
        "precursor_mz": [500.0, 600.0],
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


def test_hf_streaming_dataset_yields_expected(hf_split_with_metadata: Path) -> None:
    dataset = HFSpectraStreamingDataset(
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
    dataset = HFSpectraStreamingDataset(
        root_dir=hf_split_with_metadata,
        is_preprocessed=True,
        min_sequence_coverage=0.7,
        shuffle_buffer_size=100,
        seed=42,
    )

    items = list(dataset)
    assert len(items) == 1
    assert items[0]["sequence"] == "MPEPTIDE"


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

    dataset_info = hf_datasets.DatasetInfo(
        splits={"validation": {"name": "validation", "num_examples": 1, "num_bytes": 0}}
    )
    dataset_info.write_to_directory(str(root))

    with pytest.raises(KeyError):
        read_hf_split_num_examples(split_dir)
