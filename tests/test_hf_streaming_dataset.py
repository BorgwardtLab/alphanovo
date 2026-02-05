import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from pyarrow import ipc

from alphanovo.dataset.arrow_dataset import HFSpectraStreamingDataset


def _write_stream(path: Path, data: dict[str, list]) -> None:
    table = pa.Table.from_pydict(data)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


@pytest.fixture
def hf_dataset_root(tmp_path: Path) -> Path:
    root = tmp_path / "hf_dataset"
    precursor_dir = root / "precursor"
    fragment_dir = root / "fragment"
    precursor_dir.mkdir(parents=True)
    fragment_dir.mkdir()

    precursor_data = {
        "charge": [2, 3],
        "precursor_mz": [500.0, 600.0],
        "rt": [10.0, 20.0],
        "rt_norm": [0.1, 0.2],
        "mods": ["", "Oxidation"],
        "mod_sites": ["", "3"],
        "sequence": ["PEPTIDE", "MPEPTIDE"],
        "nAA": [7, 8],
        "spec_idx": [0, 1],
        "flat_frag_start_idx": [0, 2],
        "flat_frag_stop_idx": [2, 5],
        "sequence_coverage": [0.5, 0.9],
    }
    fragment_data = {
        "mz": np.array([100.0, 200.0, 300.0, 400.0, 500.0], dtype=np.float32),
        "intensity": np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32),
    }

    _write_stream(precursor_dir / "data-00000-of-00001.arrow", precursor_data)
    _write_stream(fragment_dir / "data-00000-of-00001.arrow", fragment_data)

    (root / "dataset_dict.json").write_text(json.dumps({"splits": {"precursor": {"num_examples": 2}}}))

    return root


def test_hf_streaming_dataset_yields_expected(hf_dataset_root: Path) -> None:
    dataset = HFSpectraStreamingDataset(
        root_dir=hf_dataset_root,
        is_preprocessed=True,
    )

    assert len(dataset) == 2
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


def test_hf_streaming_dataset_sequence_coverage_filter(hf_dataset_root: Path) -> None:
    dataset = HFSpectraStreamingDataset(
        root_dir=hf_dataset_root,
        is_preprocessed=True,
        min_sequence_coverage=0.7,
    )

    items = list(dataset)
    assert len(items) == 1
    assert items[0]["sequence"] == "MPEPTIDE"
