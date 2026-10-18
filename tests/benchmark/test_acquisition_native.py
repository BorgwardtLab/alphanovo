"""Shared acquisition extraction, selection, and output behavior."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner


@pytest.fixture
def acquisition_paths(tmp_path):
    source = tmp_path / "acquisition.raw"
    source.write_bytes(b"original acquisition")
    selection = tmp_path / "selected.parquet"
    pq.write_table(pa.table({"spec_idx": [20, 10], "search_sequence": ["PRIVATE", "PRIVATE"]}), selection)
    return SimpleNamespace(source=source, selection=selection, destination=tmp_path / "metadata.parquet")


@pytest.fixture
def central_reader(monkeypatch):
    state = SimpleNamespace(calls=[], table=None, before_return=None)

    def reader_for(format_name):
        def read_metadata(source, indices=None):
            state.calls.append((format_name, source, None if indices is None else indices.copy()))
            positions = [0, 1, 2] if indices is None else indices.tolist()
            state.table = pa.table(
                {
                    "spec_idx": pa.array(positions, type=pa.int64()),
                    "rt": [index / 10 for index in positions],
                    "precursor_mz_observed": [500.0 + index for index in positions],
                    "charge_observed": pa.array([0 if index == 0 else 3 for index in positions], type=pa.int64()),
                    "isolation_center": [500.25 + index for index in positions],
                    "isolation_window_target_mz": [500.25 + index for index in positions],
                    "isolation_window_lower_offset": [0.5] * len(positions),
                    "isolation_window_upper_offset": [0.5] * len(positions),
                }
            )
            if state.before_return is not None:
                state.before_return()
            return state.table

        return read_metadata

    for format_name in ("mzml", "thermo"):
        name = f"experiments.benchmark.acquisition_{format_name}_native"
        backend = ModuleType(name)
        backend.read_metadata = reader_for(format_name)
        monkeypatch.setitem(sys.modules, name, backend)
    name = "experiments.benchmark.acquisition_native"
    state.module = importlib.import_module(name)
    yield state
    sys.modules.pop(name, None)


@pytest.mark.parametrize(("suffix", "format_name"), [(".RaW", "thermo"), (".mzML", "mzml")])
@pytest.mark.parametrize("selected", [False, True])
def test_extract_dispatches_metadata_with_exact_selection_and_no_labels(
    central_reader, acquisition_paths, suffix, format_name, selected
):
    paths = acquisition_paths
    source = paths.source.rename(paths.source.with_suffix(suffix))
    original = {path: path.read_bytes() for path in (source, paths.selection)}

    central_reader.module.extract_metadata(source, paths.destination, selection=paths.selection if selected else None)

    assert len(central_reader.calls) == 1
    called_format, called_source, indices = central_reader.calls[0]
    assert (called_format, called_source) == (format_name, source.resolve())
    if selected:
        np.testing.assert_array_equal(indices, [10, 20])
    else:
        assert indices is None
    result = pq.read_table(paths.destination)
    assert result.equals(central_reader.table)
    assert result.column("spec_idx").to_pylist() == ([10, 20] if selected else [0, 1, 2])
    assert "search_sequence" not in result.column_names
    assert result.column("charge_observed").to_pylist() == ([3, 3] if selected else [0, 3, 3])
    assert {path: path.read_bytes() for path in original} == original
    assert set(source.parent.iterdir()) == {source, paths.selection, paths.destination}


@pytest.mark.parametrize("selected", [False, True])
def test_cli_accepts_documented_extract_command_with_optional_selection(
    central_reader, acquisition_paths, monkeypatch, selected
):
    paths = acquisition_paths
    calls = []
    monkeypatch.setattr(
        central_reader.module,
        "extract_metadata",
        lambda source, destination, *, selection=None: calls.append((source, destination, selection)),
    )
    argv = ["extract", str(paths.source), str(paths.destination)]
    if selected:
        argv.extend(["--selection", str(paths.selection)])

    result = CliRunner().invoke(central_reader.module.app, argv)

    assert result.exit_code == 0, result.output
    assert calls == [(paths.source, paths.destination, paths.selection if selected else None)]


@pytest.mark.parametrize(
    "columns",
    [
        {"spec_idx": []},
        {"spec_idx": [10, 10]},
        {"spec_idx": [-1]},
        {"spec_idx": [10.5]},
        {"spec_idx": [None]},
        {"spec_idx": [10, None]},
        {"spec_idx": [True]},
        {"scan": [10]},
    ],
)
def test_invalid_selection_fails_before_opening_acquisition(central_reader, acquisition_paths, columns):
    paths = acquisition_paths
    pq.write_table(pa.table(columns), paths.selection)

    with pytest.raises(ValueError):
        central_reader.module.extract_metadata(paths.source, paths.destination, selection=paths.selection)

    assert not central_reader.calls
    assert not paths.destination.exists()
    assert set(paths.source.parent.iterdir()) == {paths.source, paths.selection}


def test_selection_exceeding_supported_scan_count_fails_before_reader(central_reader, acquisition_paths, monkeypatch):
    paths = acquisition_paths
    monkeypatch.setattr(central_reader.module, "_MAX_SELECTED_SCANS", 1)

    with pytest.raises(ValueError, match="selected scan count"):
        central_reader.module.extract_metadata(paths.source, paths.destination, selection=paths.selection)

    assert not central_reader.calls
    assert not paths.destination.exists()


@pytest.mark.parametrize("which", ["source", "selection"])
def test_destination_must_be_distinct_from_inputs(central_reader, acquisition_paths, which):
    paths = acquisition_paths
    destination = getattr(paths, which)
    original = destination.read_bytes()

    with pytest.raises(ValueError, match="distinct from its inputs"):
        central_reader.module.extract_metadata(paths.source, destination, selection=paths.selection)

    assert destination.read_bytes() == original
    assert not central_reader.calls


@pytest.mark.parametrize("existing", ["file", "symlink", "broken-symlink"])
def test_existing_destination_is_preserved_before_reader(central_reader, acquisition_paths, existing):
    paths = acquisition_paths
    target = paths.destination.with_name("previous-metadata")
    if existing == "file":
        paths.destination.write_bytes(b"previous metadata")
    else:
        if existing == "symlink":
            target.write_bytes(b"previous metadata")
        paths.destination.symlink_to(target)

    with pytest.raises(FileExistsError, match="already exists"):
        central_reader.module.extract_metadata(paths.source, paths.destination)

    if existing == "file":
        assert paths.destination.read_bytes() == b"previous metadata"
    else:
        assert paths.destination.is_symlink()
        if existing == "symlink":
            assert target.read_bytes() == b"previous metadata"
    assert not central_reader.calls


@pytest.mark.parametrize("invalid", ["source-directory", "unsupported-format", "selection-directory"])
def test_invalid_input_paths_fail_before_reader(central_reader, acquisition_paths, invalid):
    paths = acquisition_paths
    selection = None
    if invalid == "source-directory":
        paths.source.unlink()
        paths.source.mkdir()
    elif invalid == "unsupported-format":
        paths.source = paths.source.rename(paths.source.with_suffix(".mgf"))
    else:
        paths.selection.unlink()
        paths.selection.mkdir()
        selection = paths.selection

    with pytest.raises(ValueError):
        central_reader.module.extract_metadata(paths.source, paths.destination, selection=selection)

    assert not central_reader.calls
    assert not paths.destination.exists()


@pytest.mark.parametrize("which", ["source", "selection"])
def test_changed_input_prevents_metadata_write(central_reader, acquisition_paths, which):
    paths = acquisition_paths
    changed_input = getattr(paths, which)
    original = changed_input.read_bytes()
    central_reader.before_return = lambda: changed_input.write_bytes(original + b"changed")

    with pytest.raises(RuntimeError, match="input changed while being read"):
        central_reader.module.extract_metadata(paths.source, paths.destination, selection=paths.selection)

    assert len(central_reader.calls) == 1
    assert not paths.destination.exists()


def test_competing_destination_is_preserved_without_temporary_files(central_reader, acquisition_paths):
    paths = acquisition_paths
    central_reader.before_return = lambda: paths.destination.write_bytes(b"other worker")

    with pytest.raises(FileExistsError):
        central_reader.module.extract_metadata(paths.source, paths.destination)

    assert paths.destination.read_bytes() == b"other worker"
    assert set(paths.source.parent.iterdir()) == {paths.source, paths.selection, paths.destination}


def test_backend_cannot_silently_reorder_requested_spectra(central_reader, acquisition_paths):
    paths = acquisition_paths

    def reordered_metadata():
        central_reader.table = central_reader.table.take(pa.array([1, 0]))

    central_reader.before_return = reordered_metadata
    with pytest.raises(AssertionError, match="preserve the requested acquisition indices"):
        central_reader.module.extract_metadata(paths.source, paths.destination, selection=paths.selection)

    assert not paths.destination.exists()
