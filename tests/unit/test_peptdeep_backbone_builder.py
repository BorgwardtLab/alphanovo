import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from alphabase.peptide.fragment import UNANNOTATED_TYPE
from datasets import DatasetInfo
from pyarrow import ipc

from alphanovo.dataset.peptdeep_backbone import INTENSITY_BIN_LABELS, PEPTDEEP_FRAGMENT_TYPES

common = types.ModuleType("scripts.preprocessing.peptdeep.common")
common.build_fragment_mz_matrices = lambda frame: {}
common.make_peptdeep_prediction_fn = lambda *args, **kwargs: None
common.peptide_support_mask = lambda frame: np.ones(len(frame), dtype=bool)
sys.modules.setdefault("scripts.preprocessing.peptdeep.common", common)

builder = importlib.import_module("scripts.preprocessing.peptdeep.build_backbone_dataset")


@pytest.fixture
def dropout_table_path(tmp_path: Path) -> Path:
    path = tmp_path / "dropout.csv"
    pd.DataFrame(
        [
            {
                "frag_type": fragment_type,
                "predicted_bin": intensity_bin,
                "recommended_keep_prob": 1.0,
            }
            for fragment_type in PEPTDEEP_FRAGMENT_TYPES
            for intensity_bin in INTENSITY_BIN_LABELS
        ]
    ).to_csv(path, index=False)
    return path


@pytest.fixture
def peptdeep_input_root(tmp_path: Path) -> Path:
    root = tmp_path / "corpus" / "_build" / "observed_noise"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    shards = [
        [
            _row("original", "PEP", 1, [100.0, 200.0], [40.0, 60.0], [98, 121]),
            _row("same_peptide", "PEP", 2, [100.0, 150.0, 200.0], [40.0, 5.0, 60.0], [98, 255, 121]),
        ],
        [
            _row("same_peptide", "PEQ", 3, [100.0, 150.0, 200.0], [40.0, 5.0, 60.0], [98, 255, 121]),
            _row("same_peptide", "PEPK", 4, [100.0, 200.0], [40.0, 60.0], [98, 121]),
        ],
    ]
    for shard_index, rows in enumerate(shards):
        table = pa.Table.from_pylist(rows)
        path = split_dir / f"data-{shard_index:05d}-of-{len(shards):05d}.arrow"
        with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
            writer.write_table(table)

    DatasetInfo(splits={"train": {"name": "train", "num_examples": 4}}).write_to_directory(str(root))
    return root


def test_parallel_builder_replaces_only_synthetic_nontryptic_rows(
    peptdeep_input_root: Path,
    dropout_table_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context_paths = []

    def make_prediction_fn(model_root: Path, context_path: Path, *, batch_size: int):
        del model_root, batch_size
        context_paths.append(context_path)
        return _prediction_fn

    class SerialPool:
        def __init__(self, workers: int):
            del workers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def map(self, function, tasks):
            return [function(task) for task in tasks]

    monkeypatch.setattr(builder, "make_peptdeep_prediction_fn", make_prediction_fn)
    monkeypatch.setattr(builder, "build_fragment_mz_matrices", _fragment_mz_fn)
    monkeypatch.setattr(builder, "Pool", SerialPool)
    output_root = tmp_path / "corpus"
    context_path = output_root / "_build" / "peptdeep" / "context.json"

    summary = builder.build_backbone_dataset(
        input_root=peptdeep_input_root,
        model_root=tmp_path / "models",
        context_path=context_path,
        dropout_table=dropout_table_path,
        output_root=output_root,
        workers=2,
        batch_size=2,
    )

    assert summary["total_rows"] == 4
    assert summary["eligible_rows"] == 2
    assert summary["output_shards"] == 2
    assert summary["workers"] == 2
    assert summary["status_counts"] == {
        "unchanged_original": 1,
        "replaced": 2,
        "unchanged_tryptic": 1,
    }
    assert context_paths == [context_path, context_path]
    assert (context_path.parent / "build_backbone_summary.json").is_file()

    output_paths = sorted((output_root / "train").glob("*.arrow"))
    assert len(output_paths) == 2
    split_metadata = json.loads((output_root / "dataset_info.json").read_text())["splits"]["train"]
    assert split_metadata == {
        "name": "train",
        "num_bytes": sum(path.stat().st_size for path in output_paths),
        "num_examples": 4,
        "dataset_name": None,
    }
    rows = []
    for output_path in output_paths:
        with output_path.open("rb") as handle:
            rows.extend(ipc.open_stream(handle).read_all().to_pylist())

    assert [row["peptdeep_backbone_status"] for row in rows] == [
        "unchanged_original",
        "replaced",
        "replaced",
        "unchanged_tryptic",
    ]
    assert rows[1]["fragment_types"].count(UNANNOTATED_TYPE) == 1
    assert rows[1]["mzs"] == sorted(rows[1]["mzs"])


def _prediction_fn(prediction_df):
    predictions = {}
    for row_id in prediction_df["row_id"]:
        matrix = np.zeros((2, len(PEPTDEEP_FRAGMENT_TYPES)), dtype=np.float32)
        matrix[0, PEPTDEEP_FRAGMENT_TYPES.index("b_z1")] = 1.0
        matrix[0, PEPTDEEP_FRAGMENT_TYPES.index("y_z1")] = 0.9
        predictions[str(row_id)] = matrix
    return predictions


def _fragment_mz_fn(prediction_df):
    matrices = {}
    for row_id in prediction_df["row_id"]:
        matrix = np.full((2, len(PEPTDEEP_FRAGMENT_TYPES)), np.nan, dtype=np.float32)
        matrix[0, PEPTDEEP_FRAGMENT_TYPES.index("b_z1")] = 120.0
        matrix[0, PEPTDEEP_FRAGMENT_TYPES.index("y_z1")] = 220.0
        matrices[str(row_id)] = matrix
    return matrices


def _row(
    match_level: str,
    sequence: str,
    spec_idx: int,
    mzs: list[float],
    intensities: list[float],
    fragment_types: list[int],
) -> dict:
    return {
        "mod_seq_hash": spec_idx,
        "mod_seq_charge_hash": spec_idx,
        "charge": 2,
        "nce": 25.0,
        "activation": "HCD",
        "metadata_project_name": "project",
        "metadata_partition_name": "partition",
        "metadata_raw_name": "raw",
        "raw_name": "raw",
        "rt_norm": 0.5,
        "precursor_mz": 500.0,
        "precursor_mz_observed": 500.0,
        "rt": 50.0,
        "mods": "",
        "mod_sites": "",
        "sequence": sequence,
        "nAA": len(sequence),
        "spec_idx": spec_idx,
        "score": 100.0,
        "mzs": mzs,
        "intensities": intensities,
        "fragment_types": fragment_types,
        "fragment_charges": [
            1 if fragment_type != UNANNOTATED_TYPE else UNANNOTATED_TYPE for fragment_type in fragment_types
        ],
        "fragment_numbers": [
            1 if fragment_type != UNANNOTATED_TYPE else UNANNOTATED_TYPE for fragment_type in fragment_types
        ],
        "observed_noise_match_level": match_level,
        "observed_noise_copy": 0 if match_level != "original" else -1,
    }
