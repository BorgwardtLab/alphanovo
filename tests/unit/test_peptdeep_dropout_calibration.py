from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from pyarrow import ipc
from typer.testing import CliRunner

pytest.importorskip("peptdeep_kontext")

from alphanovo.dataset.peptdeep_backbone import PEPTDEEP_FRAGMENT_TYPES
from scripts.peptdeepptcm_loss_aware_dropout_calibration import app as calibration_app
from scripts.peptdeepptcm_loss_aware_dropout_calibration import load_original_rows, observed_presence_matrix
from scripts.preprocessing.run_tto import _flatten_context
from scripts.preprocessing.run_tto import app as tto_app


@pytest.fixture
def train_dir(tmp_path: Path) -> Path:
    split_dir = tmp_path / "train"
    split_dir.mkdir()
    table = pa.Table.from_pylist(
        [
            {
                "sequence": "PEP",
                "nAA": 3,
                "mzs": [83.0],
                "intensities": [1.0],
                "fragment_types": [98],
                "fragment_charges": [1],
                "fragment_numbers": [1],
            }
        ]
    )
    with (split_dir / "data-00000-of-00001.arrow").open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)
    return split_dir


def test_load_original_rows_raises_for_missing_shard(train_dir: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_original_rows(train_dir, ["data-99999-of-00001.arrow:0"])


def test_load_original_rows_raises_for_out_of_range_index(train_dir: Path) -> None:
    with pytest.raises(IndexError):
        load_original_rows(train_dir, ["data-00000-of-00001.arrow:3"])


def test_observed_presence_matrix_maps_raw_b_label_to_loss_channel() -> None:
    row = {
        "sequence": "PEP",
        "nAA": 3,
        "mzs": [83.0],
        "fragment_types": [98],
        "fragment_charges": [1],
        "fragment_numbers": [1],
    }
    mz_matrix = np.full((2, len(PEPTDEEP_FRAGMENT_TYPES)), np.nan, dtype=np.float32)
    mz_matrix[0, PEPTDEEP_FRAGMENT_TYPES.index("b_z1")] = 101.0
    mz_matrix[0, PEPTDEEP_FRAGMENT_TYPES.index("b_H2O_z1")] = 83.0
    mz_matrix[0, PEPTDEEP_FRAGMENT_TYPES.index("b_NH3_z1")] = 84.0

    observed = observed_presence_matrix(row, mz_matrix, tolerance_da=0.05)

    assert observed[0, PEPTDEEP_FRAGMENT_TYPES.index("b_H2O_z1")]
    assert not observed[0, PEPTDEEP_FRAGMENT_TYPES.index("b_z1")]


@pytest.mark.parametrize("app", [calibration_app, tto_app])
def test_prerequisite_cli_help(app) -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0


def test_flatten_context_uses_model_dimension(tmp_path: Path) -> None:
    path = tmp_path / "context.json"
    path.write_text('{"run": [[1.0, 2.0, 3.0]]}')

    _flatten_context(path, 3)

    assert path.read_text() == '{"run": [1.0, 2.0, 3.0]}'
