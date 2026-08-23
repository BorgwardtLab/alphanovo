import importlib
import json
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import ipc

from alphanovo.dataset.observed_noise import ObservedNoiseMatchConfig
from alphanovo.dataset.peptdeep_backbone import PEPTDEEP_FRAGMENT_TYPES
from alphanovo.utils.peptides import normalize_peptide_sequence
from scripts.preprocessing import reshard
from scripts.preprocessing.build_observed_noise_dataset import build_observed_noise_dataset
from scripts.preprocessing.cap_psm_per_group import cap_psm_per_group
from scripts.preprocessing.filter_annotate_split import main as gather
from scripts.preprocessing.filter_validation_arrow import filter_validation_arrow

common = types.ModuleType("scripts.preprocessing.peptdeep.common")
common.build_fragment_mz_matrices = lambda frame: {}
common.make_peptdeep_prediction_fn = lambda *args, **kwargs: None
common.peptide_support_mask = lambda frame: np.ones(len(frame), dtype=bool)
sys.modules.setdefault("scripts.preprocessing.peptdeep.common", common)

backbone_builder = importlib.import_module("scripts.preprocessing.peptdeep.build_backbone_dataset")
calibration_module = importlib.import_module("scripts.preprocessing.peptdeep.calibrate_dropout")
calibrate_dropout = calibration_module.calibrate_dropout


def _write_arrow(path: Path, table: pa.Table) -> None:
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _precursor_row(
    sequence: str,
    group_hash: int,
    spec_idx: int,
    fragment_start: int,
    *,
    raw_name: str = "train",
    partition: str = "train_partition",
) -> dict:
    return {
        "flat_frag_start_idx": fragment_start,
        "flat_frag_stop_idx": fragment_start + 2,
        "mod_seq_hash": group_hash,
        "mod_seq_charge_hash": group_hash,
        "charge": 2,
        "nce": 25.0,
        "activation": "HCD",
        "metadata_project_name": "project",
        "metadata_partition_name": partition,
        "metadata_raw_name": raw_name,
        "raw_name": raw_name,
        "rt_norm": 0.5,
        "precursor_mz": 500.0 + spec_idx,
        "precursor_mz_observed": 500.0 + spec_idx,
        "rt": 50.0,
        "mods": "",
        "mod_sites": "",
        "sequence": sequence,
        "nAA": len(sequence),
        "spec_idx": spec_idx,
        "score": 100.0 - spec_idx,
        "pif": 1.0,
        "sequence_coverage": 1.0,
    }


def _write_source(root: Path, validation_hdf: Path) -> None:
    precursor_dir = root / "precursor"
    fragment_dir = root / "fragment"
    precursor_dir.mkdir(parents=True)
    fragment_dir.mkdir()

    rows = [_precursor_row("PEPTIDE", 100, 1, 0)]
    rows.extend(_precursor_row("GG", 200, index, (index - 1) * 2) for index in range(2, 7))
    rows.append(_precursor_row("TRYPTIK", 300, 7, 12))
    rows.extend(
        [
            _precursor_row(
                "PEPTLDE",
                400,
                7,
                14,
                raw_name="validation",
                partition="study_Monodelphis_domestica_run",
            ),
            _precursor_row(
                "N",
                500,
                7,
                16,
                raw_name="validation",
                partition="study_Monodelphis_domestica_run",
            ),
        ]
    )
    _write_arrow(precursor_dir / "data-00000.arrow", pa.Table.from_pylist(rows))

    peak_count = len(rows) * 2
    indices = np.arange(peak_count, dtype=np.float32)
    fragment_table = pa.table(
        {
            "mz": indices + 100.0,
            "intensity": np.tile(np.array([10.0, 90.0], dtype=np.float32), len(rows)),
            "type": np.tile(np.array([98, 255], dtype=np.uint8), len(rows)),
            "charge": np.tile(np.array([1, 255], dtype=np.uint8), len(rows)),
            "number": np.tile(np.array([1, 255], dtype=np.uint8), len(rows)),
        }
    )
    _write_arrow(fragment_dir / "data-00000.arrow", fragment_table)

    validation_hdf.mkdir()
    with h5py.File(validation_hdf / "validation.hdf", "w") as handle:
        group = handle.create_group("library").create_group("precursor_df")
        group.create_dataset("metadata_raw_name", data=["validation"], dtype=h5py.string_dtype())


def _prediction(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    predictions = {}
    values = np.linspace(0.01, 1.0, len(PEPTDEEP_FRAGMENT_TYPES), dtype=np.float32)
    for row in frame.to_dict("records"):
        predictions[str(row["row_id"])] = np.tile(values, (int(row["nAA"]) - 1, 1))
    return predictions


def _fragment_mzs(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        str(row["row_id"]): np.tile(
            np.arange(len(PEPTDEEP_FRAGMENT_TYPES), dtype=np.float32) + 1_000.0,
            (int(row["nAA"]) - 1, 1),
        )
        for row in frame.to_dict("records")
    }


class _SerialPool:
    def __init__(self, workers: int):
        del workers

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def map(self, function, tasks):
        return [function(task) for task in tasks]


def test_tiny_canonical_pipeline(tmp_path: Path, monkeypatch) -> None:  # noqa: PLR0915
    source = tmp_path / "source"
    validation_hdf = tmp_path / "validation_hdf"
    version_root = tmp_path / "version"
    build_root = version_root / "_build"
    gathered = build_root / "gathered"
    capped = build_root / "capped"
    resharded = build_root / "resharded"
    observed_noise = build_root / "observed_noise"
    peptdeep = build_root / "peptdeep"
    _write_source(source, validation_hdf)

    gather(source, gathered, validation_hdf, workers=1, rows_per_shard=4)
    cap_psm_per_group(gathered, capped, workers=1)
    reshard.main(resharded.parent / "capped", resharded, num_shards=2, workers=1, buckets=2, seed=13)
    observed_summary = build_observed_noise_dataset(
        resharded,
        observed_noise,
        workers=1,
        match_config=ObservedNoiseMatchConfig(
            own_unlabeled_keep_prob=1.0,
            min_unlabeled_peaks=1,
            max_unlabeled_peaks=1,
            unlabeled_count_scale_sigma=0.0,
        ),
    )
    assert observed_summary["copies_augmented"] == 4
    assert observed_summary["output_rows"] == 11

    peptdeep.mkdir()
    context_path = peptdeep / "context.json"
    context_path.write_text(json.dumps({"project/train_partition/train": [0.0] * 16}))
    context_uses = []

    def calibration_factory(model_root: Path, context: Path):
        del model_root
        context_uses.append(context)
        return _prediction

    dropout_path = peptdeep / "dropout_table.csv"
    calibrate_dropout(
        observed_noise / "train",
        peptdeep / "model",
        context_path,
        dropout_path,
        samples=11,
        workers=1,
        prediction_factory=calibration_factory,
        fragment_mz_fn=_fragment_mzs,
    )

    def backbone_factory(model_root: Path, context: Path, *, batch_size: int):
        del model_root, batch_size
        context_uses.append(context)
        return _prediction

    monkeypatch.setattr(backbone_builder, "make_peptdeep_prediction_fn", backbone_factory)
    monkeypatch.setattr(backbone_builder, "build_fragment_mz_matrices", _fragment_mzs)
    monkeypatch.setattr(backbone_builder, "Pool", _SerialPool)
    backbone_builder.build_backbone_dataset(
        observed_noise,
        peptdeep / "model",
        context_path,
        dropout_path,
        version_root,
        workers=2,
    )

    validation_summary = filter_validation_arrow(
        [version_root / "train"],
        gathered / "validation",
        version_root / "validation",
        workers=1,
        by_species=True,
    )

    assert context_uses
    assert set(context_uses) == {context_path}
    assert {path.name for path in build_root.iterdir()} == {
        "gathered",
        "capped",
        "resharded",
        "observed_noise",
        "peptdeep",
    }
    assert (version_root / "train").is_dir()
    assert (observed_noise / "train").is_dir()
    assert json.loads((version_root / "dataset_dict.json").read_text())["splits"].keys() == {"train"}
    assert validation_summary["residual_overlap_unique_sequences"] == 0

    validation_path = next((version_root / "validation" / "Monodelphis_domestica").glob("*.arrow"))
    with validation_path.open("rb") as handle:
        validation = ipc.open_stream(handle).read_all()
    assert validation.column("sequence").to_pylist() == ["N"]

    train_sequences = set()
    for path in (version_root / "train").glob("*.arrow"):
        with path.open("rb") as handle:
            table = ipc.open_stream(handle).read_all()
        train_sequences.update(normalize_peptide_sequence(value) for value in table.column("sequence").to_pylist())
        for row in table.to_pylist():
            peak_count = len(row["mzs"])
            assert row["mzs"] == sorted(row["mzs"])
            assert peak_count == len(row["intensities"])
            assert peak_count == len(row["fragment_types"])
            assert peak_count == len(row["fragment_charges"])
            assert peak_count == len(row["fragment_numbers"])
    validation_sequences = {normalize_peptide_sequence(value) for value in validation.column("sequence").to_pylist()}
    assert train_sequences.isdisjoint(validation_sequences)
