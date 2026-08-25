import importlib
import json
import multiprocessing
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from pyarrow import ipc

from alphanovo.dataset.peptdeep_backbone import (
    INTENSITY_BIN_LABELS,
    PEPTDEEP_FRAGMENT_TYPES,
)

common = types.ModuleType("scripts.preprocessing.peptdeep.common")
common.build_fragment_mz_matrices = lambda frame: {}
common.make_peptdeep_prediction_fn = lambda *args, **kwargs: None
common.peptide_support_mask = lambda frame: np.ones(len(frame), dtype=bool)
sys.modules.setdefault("scripts.preprocessing.peptdeep.common", common)

calibration_module = importlib.import_module("scripts.preprocessing.peptdeep.calibrate_dropout")
calibrate_dropout = calibration_module.calibrate_dropout
load_original_rows = calibration_module.load_original_rows
observed_presence_matrix = calibration_module.observed_presence_matrix
sample_nontryptic_precursors = calibration_module.sample_nontryptic_precursors


@pytest.fixture
def train_dir(tmp_path: Path) -> Path:
    split_dir = tmp_path / "train"
    split_dir.mkdir()
    rows = []
    for index, sequence in enumerate(("PEP", "PEQ", "PEA", "PEK", "PER")):
        rows.append(
            {
                "sequence": sequence,
                "mods": "",
                "mod_sites": "",
                "charge": 2,
                "nAA": 3,
                "metadata_project_name": "project",
                "metadata_partition_name": "partition",
                "metadata_raw_name": f"raw-{index % 2}",
                "mzs": [83.0],
                "intensities": [1.0],
                "fragment_types": [98],
                "fragment_charges": [1],
                "fragment_numbers": [1],
            }
        )
    for shard_index, shard_rows in enumerate((rows[:3], rows[3:])):
        table = pa.Table.from_pylist(shard_rows)
        path = split_dir / f"data-{shard_index:05d}-of-00002.arrow"
        with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
            writer.write_table(table)
    return split_dir


def test_sampling_is_deterministic_and_excludes_kr(train_dir: Path) -> None:
    first = sample_nontryptic_precursors(train_dir, samples=2, seed=17, workers=1)
    second = sample_nontryptic_precursors(train_dir, samples=2, seed=17, workers=1)

    assert first["row_id"].tolist() == second["row_id"].tolist()
    assert all(not sequence.endswith(("K", "R")) for sequence in first["sequence"])


@pytest.mark.skipif(
    multiprocessing.get_start_method() != "fork",
    reason=(
        "The pool path re-imports calibrate_dropout in each worker, and only fork inherits "
        "this module's stub of scripts.preprocessing.peptdeep.common; under spawn the real "
        "module needs peptdeep_kontext, the workers die on import, and Pool.map hangs."
    ),
)
def test_sampling_matches_across_worker_counts(train_dir: Path) -> None:
    serial = sample_nontryptic_precursors(train_dir, samples=2, seed=17, workers=1)
    pooled = sample_nontryptic_precursors(train_dir, samples=2, seed=17, workers=2)

    assert serial["row_id"].tolist() == pooled["row_id"].tolist()


def test_calibration_emits_complete_table_without_sample_manifests(
    train_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "peptdeep" / "dropout_table.csv"
    context_path = tmp_path / "peptdeep" / "context.json"
    received_contexts = []

    monkeypatch.setattr(
        calibration_module,
        "peptide_support_mask",
        lambda frame: frame["sequence"].to_numpy() != "PEQ",
    )

    def prediction_factory(model_root: Path, context: Path):
        del model_root
        received_contexts.append(context)

        def predict(frame: pd.DataFrame) -> dict[str, np.ndarray]:
            values = np.linspace(0.0, 1.0, len(PEPTDEEP_FRAGMENT_TYPES), dtype=np.float32)
            matrix = np.tile(values, (2, 1))
            return {str(row_id): matrix.copy() for row_id in frame["row_id"]}

        return predict

    def fragment_mz_fn(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        matrices = {}
        for row_id in frame["row_id"]:
            matrix = np.full((2, len(PEPTDEEP_FRAGMENT_TYPES)), 1_000.0, dtype=np.float32)
            matrix[0, PEPTDEEP_FRAGMENT_TYPES.index("b_H2O_z1")] = 83.0
            matrices[str(row_id)] = matrix
        return matrices

    summary = calibrate_dropout(
        train_dir,
        tmp_path / "model",
        context_path,
        output,
        samples=3,
        seed=42,
        workers=1,
        prediction_factory=prediction_factory,
        fragment_mz_fn=fragment_mz_fn,
    )

    table = pd.read_csv(output)
    assert received_contexts == [context_path]
    assert len(table) == len(PEPTDEEP_FRAGMENT_TYPES) * len(INTENSITY_BIN_LABELS)
    assert set(map(tuple, table[["frag_type", "predicted_bin"]].to_numpy())) == {
        (fragment_type, intensity_bin)
        for fragment_type in PEPTDEEP_FRAGMENT_TYPES
        for intensity_bin in INTENSITY_BIN_LABELS
    }
    assert np.isfinite(table["recommended_keep_prob"]).all()
    assert table["recommended_keep_prob"].between(0.05, 0.98).all()
    assert summary["supported_rows"] == 2
    assert summary["dropout_table_rows"] == len(table)
    assert json.loads((output.parent / "dropout_table_summary.json").read_text()) == summary
    assert not list(tmp_path.rglob("sampled_rows.json"))
    assert not list(tmp_path.rglob("sampled_precursors.parquet"))


def test_load_original_rows_raises_for_missing_shard(train_dir: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_original_rows(train_dir, ["data-99999-of-00001.arrow:0"])


def test_load_original_rows_raises_for_out_of_range_index(train_dir: Path) -> None:
    with pytest.raises(IndexError):
        load_original_rows(train_dir, ["data-00000-of-00002.arrow:3"])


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
