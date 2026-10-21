"""Precursor exports preserve source metadata, repeated acquisitions and order."""

import csv
import json
import shutil

import h5py
import pyarrow as pa
import pytest
from pyarrow import ipc
from typer.testing import CliRunner

from experiments.benchmark.isolation_window.precursor_inputs import OUTPUT_FIELDS, app, export_inputs, export_metadata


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
        directory = tmp_path / "source"
        directory.mkdir(exist_ok=True)
        source = directory / f"precursors.{request.param}"
        if request.param == "arrow":
            table = pa.table({name: columns[name] for name in sorted(columns)} | {"mzs": [[100.0], [200.0], [300.0]]})
            with pa.OSFile(str(source), "wb") as handle, ipc.new_stream(handle, table.schema) as writer:
                writer.write_table(table, max_chunksize=2)
        else:
            with h5py.File(source, "w") as handle:
                for name, data in columns.items():
                    handle.create_dataset(f"library/precursor_df/{name}", data=data)
                handle.create_dataset("library/fragment_df/mz", data=[100.0, 200.0, 300.0])
        sidecar = directory / "dataset_info.json"
        sidecar.write_text("{}")
        manifest = tmp_path / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "datasets": [
                        {
                            "name": name,
                            "regime": regime,
                            "path": str(directory.relative_to(tmp_path)),
                            "files": [str(source.relative_to(tmp_path)), str(sidecar.relative_to(tmp_path))],
                        }
                        for name, regime in (("first", "phospho"), ("second", "tryptic"))
                    ]
                }
            )
        )
        return source, manifest, columns

    return write


def test_metadata_and_row_order_survive_export_without_source_changes(tmp_path, precursor_source):
    source, manifest, columns = precursor_source()
    before = source.read_bytes()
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
    assert source.read_bytes() == before


def test_missing_windows_are_rejected_without_synthesizing_metadata(tmp_path, precursor_source):
    def omit_window(columns):
        del columns["isolation_window_target_mz"]
        return columns

    _source, manifest, _columns = precursor_source(omit_window)
    output = tmp_path / "precursors.csv"
    with pytest.raises((ValueError, KeyError), match="isolation_window_target_mz"):
        export_inputs(manifest, output)
    assert not output.exists()


def test_manifest_file_order_and_duplicate_acquisitions_remain_explicit(tmp_path, precursor_source):
    source, manifest, _columns = precursor_source()
    second_source = source.with_name(f"second{source.suffix}")
    shutil.copyfile(source, second_source)
    if source.suffix == ".hdf":
        with h5py.File(second_source, "r+") as handle:
            handle["library/precursor_df/spec_idx"][:] = [90, 20, 120]
    else:
        with pa.memory_map(str(second_source), "r") as handle:
            table = pa.Table.from_pylist(ipc.open_stream(handle).read_all().to_pylist())
        table = table.set_column(table.schema.get_field_index("spec_idx"), "spec_idx", pa.array([90, 20, 120]))
        with pa.OSFile(str(second_source), "wb") as handle, ipc.new_stream(handle, table.schema) as writer:
            writer.write_table(table)
    declaration = json.loads(manifest.read_text())
    declaration["datasets"] = declaration["datasets"][:1]
    declaration["datasets"][0]["files"] = [str(source), str(second_source)]
    manifest.write_text(json.dumps(declaration))
    output_root = tmp_path / "metadata"

    report = export_metadata(manifest, output_root)

    with (output_root / "precursors.csv").open(newline="") as handle:
        spectra = list(csv.DictReader(handle))
    assert [spectrum["spec_idx"] for spectrum in spectra] == ["9", "2", "12", "90", "20", "120"]
    assert [spectrum["source_spec_idx"] for spectrum in spectra] == ["7", "7", "1", "7", "7", "1"]
    assert report["spectrum_metadata_entries"] == 6
    assert [source["spectrum_metadata_entries"] for source in report["sources"]] == [3, 3]
    assert report["manifest"] == str(manifest.resolve())
    assert report["output"] == "precursors.csv"
    assert json.loads((output_root / "source.json").read_text()) == report


def test_duplicate_spectrum_identifiers_across_source_files_fail(tmp_path, precursor_source):
    source, manifest, _columns = precursor_source()
    declaration = json.loads(manifest.read_text())
    declaration["datasets"][0]["files"] = [str(source), str(source)]
    manifest.write_text(json.dumps(declaration))
    output = tmp_path / "precursors.csv"

    with pytest.raises(ValueError, match="Duplicate spec_idx 9"):
        export_inputs(manifest, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("field", "values", "error"),
    [
        ("charge", [0, 3, 2], "positive"),
        ("source_spec_idx", [7.5, 7, 1], "integer"),
        ("precursor_mz_observed", [float("nan"), 401.1875, 601.375], "finite"),
        ("isolation_window_lower_offset", [-0.25, 0.5, 0.75], "nonnegative"),
        ("isolation_window_lower_offset", [501, 0.5, 0.75], "lower edge"),
    ],
)
def test_invalid_source_metadata_is_rejected(tmp_path, precursor_source, field, values, error):
    _source, manifest, _columns = precursor_source(lambda columns: columns | {field: values})
    output = tmp_path / "precursors.csv"

    with pytest.raises((ValueError, TypeError), match=error):
        export_inputs(manifest, output)
    assert not output.exists()


def test_existing_metadata_is_never_overwritten(tmp_path, precursor_source):
    _source, manifest, _columns = precursor_source()
    output = tmp_path / "precursors.csv"
    output.write_text("existing metadata\n")
    with pytest.raises(FileExistsError):
        export_inputs(manifest, output)
    assert output.read_text() == "existing metadata\n"


def test_precursor_cli_writes_data_and_provenance(tmp_path, precursor_source):
    _source, manifest, _columns = precursor_source()
    output_root = tmp_path / "metadata"

    result = CliRunner().invoke(app, ["--config", str(manifest), "--output-root", str(output_root)])

    assert result.exit_code == 0, result.output
    assert "6 spectrum metadata entries" in result.output
    assert {path.name for path in output_root.iterdir()} == {"precursors.csv", "source.json", "precursor_inputs.log"}
