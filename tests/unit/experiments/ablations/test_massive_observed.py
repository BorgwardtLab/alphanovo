"""MassIVE preparation exposes the acquisition precursor m/z to the observed input."""

import pyarrow as pa
import pytest
from pyarrow import ipc

from alphanovo.dataset.arrow_dataset import read_hf_split_num_examples
from alphanovo.utils.arrow_splits import write_arrow_stream
from experiments.ablations.training.massive_observed import prepare_massive_observed, with_observed_precursor


def test_shards_gain_observed_precursor_and_keep_rows(tmp_path):
    source = tmp_path / "massive" / "train"
    source.mkdir(parents=True)
    write_arrow_stream(source / "data-00000-of-00001.arrow", pa.table({"precursor_mz": [500.25, 612.5]}))

    manifest = prepare_massive_observed(source, tmp_path / "observed")

    with pa.memory_map(str(tmp_path / "observed" / "train" / "data-00000-of-00001.arrow")) as written:
        table = ipc.open_stream(written).read_all()
    assert table["precursor_mz_observed"].to_pylist() == [500.25, 612.5]
    assert read_hf_split_num_examples(tmp_path / "observed" / "train") == manifest["rows"] == 2


def test_existing_observed_precursor_is_not_overwritten():
    with pytest.raises(ValueError, match="already holds"):
        with_observed_precursor(pa.table({"precursor_mz": [1.0], "precursor_mz_observed": [2.0]}))
