"""Precursor exports preserve source metadata, repeated acquisitions and order."""

import csv
import json

import h5py
import pyarrow as pa
import pytest
from pyarrow import ipc

from experiments.ablations.isolation_window.precursor_inputs import OUTPUT_FIELDS, export_inputs


@pytest.fixture(params=["arrow", "hdf"])
def precursor_source(tmp_path, request):
    def write(values=None):
        columns = {
            "spec_idx": [9, 2, 12],
            "metadata_project_name": ["project", "project", "other"],
            "raw_name": ["acquisition+iRT", "acquisition+iRT", "second"],
            "source_spec_idx": [7, 7, 1],
            "charge": [2, 3, 2],
            "precursor_mz": [501.125, 401.25, 601.5],
            "precursor_mz_observed": [501.0625, 401.1875, 601.375],
            "isolation_window_target_mz": [501.0, 401.125, 601.25],
            "isolation_window_lower_offset": [0.25, 0.5, 0.75],
            "isolation_window_upper_offset": [0.75, 0.5, 0.25],
        }
        if values is not None:
            columns = values(columns)
        source = tmp_path / f"precursors.{request.param}"
        if request.param == "arrow":
            table = pa.table({name: columns[name] for name in sorted(columns)} | {"mzs": [[100.0], [200.0], [300.0]]})
            with pa.OSFile(str(source), "wb") as handle, ipc.new_stream(handle, table.schema) as writer:
                writer.write_table(table, max_chunksize=2)
        else:
            with h5py.File(source, "w") as handle:
                for name, data in columns.items():
                    handle.create_dataset(f"library/precursor_df/{name}", data=data)
                handle.create_dataset("library/fragment_df/mz", data=[100.0, 200.0, 300.0])
        sidecar = tmp_path / "dataset_info.json"
        sidecar.write_text("{}")
        manifest = tmp_path / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "datasets": [
                        {
                            "name": name,
                            "regime": regime,
                            "files": [str(source), str(sidecar)],
                        }
                        for name, regime in (("first", "phospho"), ("second", "tryptic"))
                    ]
                }
            )
        )
        return source, manifest, columns

    return write


def test_metadata_and_row_order_survive_export(tmp_path, precursor_source):
    _source, manifest, columns = precursor_source()
    output = tmp_path / "publication/precursors.csv"

    assert export_inputs(manifest, output) == 6

    with output.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == OUTPUT_FIELDS
        rows = list(reader)
    assert [row["dataset"] for row in rows] == ["first"] * 3 + ["second"] * 3
    assert [row["regime"] for row in rows] == ["phospho"] * 3 + ["tryptic"] * 3
    for dataset_rows in (rows[:3], rows[3:]):
        for index, row in enumerate(dataset_rows):
            assert {name: row[name] for name in columns} == {
                name: str(values[index]) for name, values in columns.items()
            }


def test_missing_windows_are_rejected_without_synthesizing_metadata(tmp_path, precursor_source):
    def omit_window(columns):
        del columns["isolation_window_target_mz"]
        return columns

    _source, manifest, _columns = precursor_source(omit_window)
    output = tmp_path / "precursors.csv"
    with pytest.raises((ValueError, KeyError), match="isolation_window_target_mz"):
        export_inputs(manifest, output)
