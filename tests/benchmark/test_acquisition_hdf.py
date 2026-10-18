import stat

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from experiments.benchmark import acquisition_hdf
from experiments.benchmark.acquisition_backfill import SourceMzKind
from experiments.benchmark.acquisition_hdf import app, backfill_hdf
from experiments.benchmark.precursor_inputs import stage_hdf, validate_hdf


@pytest.fixture
def acquisition_pair(tmp_path):
    source = tmp_path / "source/run.hdf"
    source.parent.mkdir()
    with h5py.File(source, "w") as handle:
        handle.attrs["source"] = "original"
        precursor = handle.create_group("library/precursor_df")
        precursor.attrs["schema"] = "original"
        for name, values in {
            "spec_idx": [3, 8, 2],
            "scan_id": [3, 8, 2],
            "rt": [20.0, 30.0, 10.0],
            "rt_norm": [2 / 3, 1.0, 1 / 3],
            "precursor_mz": [601.0, 701.0, 501.0],
            "charge": [2, 2, 2],
            "nAA": [0, 0, 0],
            "flat_frag_start_idx": [0, 2, 3],
            "flat_frag_stop_idx": [2, 3, 5],
        }.items():
            precursor[name] = values
        precursor["charge"].attrs["field"] = "charge"
        for name in ("sequence", "mods", "mod_sites"):
            precursor.create_dataset(name, data=["", "", ""], dtype=h5py.string_dtype("utf-8"))
        precursor.create_dataset("source_file", data=["run.mzML"] * 3, dtype=h5py.string_dtype("utf-8"))
        fragments = handle.create_group("library/fragment_df")
        fragments.create_dataset("mz", data=[100.0, 200.0, 300.0, 400.0, 500.0], compression="gzip")
        fragments["intensity"] = [10.0, 20.0, 30.0, 40.0, 50.0]
        fragments["mz"].attrs["units"] = "mz"
        handle["library/protein_df/unchanged"] = [7, 8]
    metadata = tmp_path / "raw.parquet"
    pq.write_table(
        pa.table(
            {
                "spec_idx": [1, 2, 7],
                "rt": [10.0, 20.0, 30.0],
                "precursor_mz_observed": [500.125, 600.25, 700.5],
                "charge_observed": [3, 4, 5],
                "isolation_center": [501.0, 601.0, 701.0],
            }
        ),
        metadata,
    )
    return source, metadata


def _backfill(source, metadata, output, **kwargs):
    backfill_hdf(
        source,
        metadata,
        output,
        scan_offset=kwargs.pop("scan_offset", -1),
        source_mz_kind=kwargs.pop("source_mz_kind", SourceMzKind.ISOLATION_CENTER),
        **kwargs,
    )


def _replace_metadata(path, column, values):
    table = pq.read_table(path)
    table = table.set_column(table.column_names.index(column), column, pa.array(values))
    pq.write_table(table, path)


def test_backfill_preserves_readonly_source_rows_ids_columns_and_peak_arrays(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    source.chmod(0o444)
    original_bytes, metadata_bytes = source.read_bytes(), metadata.read_bytes()
    output = tmp_path / "observed/run.hdf"

    _backfill(source, metadata, output)

    assert source.read_bytes() == original_bytes
    assert metadata.read_bytes() == metadata_bytes
    assert not output.samefile(source)
    assert stat.S_IMODE(output.stat().st_mode) == 0o444
    with h5py.File(source, "r") as original, h5py.File(output, "r") as observed:
        assert dict(observed.attrs) == dict(original.attrs)
        precursor = observed["library/precursor_df"]
        assert dict(precursor.attrs) == dict(original["library/precursor_df"].attrs)
        assert set(precursor) == set(original["library/precursor_df"]) | {"charge_observed", "precursor_mz_observed"}

        def unchanged(name, value):
            if isinstance(value, h5py.Dataset) and name not in {
                "library/precursor_df/charge",
                "library/precursor_df/precursor_mz",
            }:
                np.testing.assert_array_equal(observed[name][:], value[:])
                assert dict(observed[name].attrs) == dict(value.attrs)
                assert observed[name].compression == value.compression

        original.visititems(unchanged)
        np.testing.assert_array_equal(precursor["charge"][:], [4, 5, 3])
        np.testing.assert_array_equal(precursor["charge_observed"][:], [4, 5, 3])
        np.testing.assert_array_equal(precursor["precursor_mz"][:], [600.25, 700.5, 500.125])
        np.testing.assert_array_equal(precursor["precursor_mz_observed"][:], [600.25, 700.5, 500.125])
        assert dict(precursor["charge"].attrs) == {"field": "charge"}
    validate_hdf(output)


def test_declared_mz_convention_is_verified_without_guessing(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    wrong = tmp_path / "wrong.hdf"
    with pytest.raises(ValueError, match="source precursor m/z differs"):
        _backfill(source, metadata, wrong, source_mz_kind=SourceMzKind.MONOISOTOPIC)
    assert not wrong.exists()
    _backfill(source, metadata, tmp_path / "explicit.hdf")


def test_missing_declared_isolation_center_refuses_output(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    table = pq.read_table(metadata).drop(["isolation_center"])
    pq.write_table(table, metadata)
    with pytest.raises(ValueError, match="lacks declared isolation-center"):
        _backfill(source, metadata, tmp_path / "missing.hdf")
    assert not (tmp_path / "missing.hdf").exists()


@pytest.fixture
def converter_pair(acquisition_pair):
    source, metadata = acquisition_pair
    with h5py.File(source, "r+") as handle:
        handle["library/precursor_df/precursor_mz"][:] = [600.25, 701.0, 501.0]
        handle["library/precursor_df/charge"][:] = [9, 8, 7]
    raw = pq.read_table(metadata)
    raw = raw.set_column(
        raw.column_names.index("precursor_mz_observed"), "precursor_mz_observed", pa.array([501.00005, 600.25, 697.9])
    )
    for name in ("isolation_window_lower_offset", "isolation_window_upper_offset"):
        raw = raw.append_column(name, pa.array([0.6, 0.6, 0.6]))
    pq.write_table(raw, metadata)
    return source, metadata


def test_converter_source_parity_keeps_full_cohort_and_independent_raw_inputs(converter_pair, tmp_path):
    source, metadata = converter_pair
    original = source.read_bytes()
    output = tmp_path / "converter.hdf"
    _backfill(source, metadata, output, source_mz_kind=SourceMzKind.THERMO_RAW_FILE_PARSER_2)
    assert source.read_bytes() == original
    validate_hdf(output)
    with h5py.File(output, "r") as handle:
        precursor = handle["library/precursor_df"]
        assert precursor["spec_idx"][:].tolist() == [3, 8, 2]
        assert precursor["scan_id"][:].tolist() == [3, 8, 2]
        assert precursor["precursor_mz_observed"][:].tolist() == [600.25, 697.9, 501.00005]
        assert precursor["charge_observed"][:].tolist() == [4, 5, 3]


@pytest.mark.parametrize("source_mzs", [[601.0, 701.0, 501.0], [600.25, 697.9, 501.0], [600.25, 701.0, 501.00005]])
def test_converter_convention_rejects_wrong_candidate_even_when_it_matches_raw_mono_or_center(
    converter_pair, tmp_path, source_mzs
):
    source, metadata = converter_pair
    with h5py.File(source, "r+") as handle:
        handle["library/precursor_df/precursor_mz"][:] = source_mzs
    output = tmp_path / "wrong-converter.hdf"
    with pytest.raises(ValueError, match="source precursor m/z differs"):
        _backfill(source, metadata, output, source_mz_kind=SourceMzKind.THERMO_RAW_FILE_PARSER_2)
    assert not output.exists()


@pytest.mark.parametrize(
    "missing", ["isolation_center", "isolation_window_lower_offset", "isolation_window_upper_offset"]
)
def test_converter_convention_requires_explicit_acquisition_window_metadata(converter_pair, tmp_path, missing):
    source, metadata = converter_pair
    pq.write_table(pq.read_table(metadata).drop([missing]), metadata)
    output = tmp_path / "missing-window.hdf"
    with pytest.raises(ValueError, match="lacks declared thermorawfileparser-2.0"):
        _backfill(source, metadata, output, source_mz_kind=SourceMzKind.THERMO_RAW_FILE_PARSER_2)
    assert not output.exists()


@pytest.mark.parametrize("width", [None, np.nan, np.inf, -1.0])
def test_converter_convention_refuses_invalid_acquisition_windows(converter_pair, tmp_path, width):
    source, metadata = converter_pair
    for name in ("isolation_window_lower_offset", "isolation_window_upper_offset"):
        _replace_metadata(metadata, name, [width, 0.6, 0.6])
    output = tmp_path / "invalid-window.hdf"
    with pytest.raises(ValueError, match="invalid acquisition metadata"):
        _backfill(source, metadata, output, source_mz_kind=SourceMzKind.THERMO_RAW_FILE_PARSER_2)
    assert not output.exists()


@pytest.mark.parametrize("field", ["rt", "isolation_center"])
def test_matched_scan_still_requires_time_and_mz_parity(acquisition_pair, tmp_path, field):
    source, metadata = acquisition_pair
    _replace_metadata(metadata, field, [11.0, 21.0, 31.0])
    output = tmp_path / "observed/run.hdf"
    with pytest.raises(ValueError, match="differs from the acquisition"):
        _backfill(source, metadata, output)
    assert not output.parent.exists()


def test_float32_source_roundoff_keeps_full_acquisition_precision(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    _replace_metadata(metadata, "rt", [10.000000001, 20.000000001, 30.000000001])
    _replace_metadata(metadata, "isolation_center", [501.000000001, 601.000000001, 701.000000001])
    _replace_metadata(metadata, "precursor_mz_observed", [500.125000001, 600.250000001, 700.500000001])
    output = tmp_path / "roundoff.hdf"
    _backfill(source, metadata, output)
    with h5py.File(output, "r") as handle:
        assert handle["library/precursor_df/precursor_mz_observed"][:].tolist() == [
            600.250000001,
            700.500000001,
            500.125000001,
        ]


def test_wrong_scan_offset_refuses_incomplete_input_opportunity(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    with pytest.raises(ValueError, match="does not cover every source spectrum"):
        _backfill(source, metadata, tmp_path / "wrong.hdf", scan_offset=0)
    assert not (tmp_path / "wrong.hdf").exists()


def test_wrong_offset_that_hits_real_scans_still_fails_time_identity(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    raw = pq.read_table(metadata)
    added = pa.table(
        {
            "spec_idx": [3, 8],
            "rt": [21.0, 31.0],
            "precursor_mz_observed": [600.25, 700.5],
            "charge_observed": [4, 5],
            "isolation_center": [601.0, 701.0],
        }
    )
    pq.write_table(pa.concat_tables([raw, added]), metadata)
    with pytest.raises(ValueError, match="rt differs from the acquisition"):
        _backfill(source, metadata, tmp_path / "wrong.hdf", scan_offset=0)
    assert not (tmp_path / "wrong.hdf").exists()


@pytest.mark.parametrize("indices", [[1, 2], [1, 2, 2]])
def test_incomplete_or_duplicate_raw_indices_fail_without_partial_artifacts(acquisition_pair, tmp_path, indices):
    source, metadata = acquisition_pair
    raw = pq.read_table(metadata).take(pa.array([0, 1] if len(indices) == 2 else [0, 1, 1]))
    pq.write_table(raw, metadata)
    output = tmp_path / "observed/run.hdf"
    with pytest.raises(ValueError, match="does not cover|duplicate acquisition"):
        _backfill(source, metadata, output)
    assert not output.parent.exists()


@pytest.mark.parametrize("charge", [None, -1.0, 2.5, np.nan, np.inf])
def test_invalid_raw_charge_blocks_whole_file_without_search_substitution(acquisition_pair, tmp_path, charge):
    source, metadata = acquisition_pair
    _replace_metadata(metadata, "charge_observed", [charge, 4.0, 5.0])
    output = tmp_path / "observed/run.hdf"
    with pytest.raises(ValueError, match="invalid acquisition precursor charge"):
        _backfill(source, metadata, output)
    assert not output.parent.exists()


def test_unknown_acquisition_charge_retains_full_reference_rows(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    _replace_metadata(metadata, "charge_observed", [0.0, 4.0, 5.0])
    output = tmp_path / "full-reference.hdf"
    _backfill(source, metadata, output)
    with h5py.File(output, "r") as handle:
        group = handle["library/precursor_df"]
        assert group["charge_observed"][:].tolist() == [4, 5, 0]
        assert group["charge"][:].tolist() == [4, 5, 0]
        assert len(group["spec_idx"]) == 3


def test_existing_observed_mz_separates_reference_labels_and_search_charge_from_inputs(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    with h5py.File(source, "r+") as handle:
        group = handle["library/precursor_df"]
        group["precursor_mz_observed"] = group["precursor_mz"][:]
        group["precursor_mz"][:] = [999.0, 888.0, 777.0]
        group["charge"][:] = [9, 8, 7]
        group["sequence"][:] = ["PEPTIDE", "A" * 200, "Q"]
        group["mods"][:] = ["Unknown@P", "", ""]
        group["mod_sites"][:] = ["1", "", ""]
        group["nAA"][:] = [7, 200, 1]
    output = tmp_path / "observed.hdf"
    _backfill(source, metadata, output)
    with h5py.File(output, "r") as observed, h5py.File(source, "r") as original:
        for name in ("sequence", "mods", "mod_sites", "nAA"):
            np.testing.assert_array_equal(
                observed[f"library/precursor_df/{name}"][:], original[f"library/precursor_df/{name}"][:]
            )
        np.testing.assert_array_equal(observed["library/precursor_df/charge"][:], [4, 5, 3])
        np.testing.assert_array_equal(observed["library/precursor_df/precursor_mz"][:], [600.25, 700.5, 500.125])
    staged = stage_hdf(output, tmp_path / "native.hdf")
    with h5py.File(staged, "r") as handle:
        assert handle["library/precursor_df/sequence"].asstr()[:].tolist() == ["", "", ""]
        np.testing.assert_array_equal(handle["library/precursor_df/nAA"][:], [0, 0, 0])
        np.testing.assert_array_equal(handle["library/precursor_df/spec_idx"][:], [3, 8, 2])


def test_labelled_hdf_without_observed_mz_cannot_claim_theoretical_mass_as_acquisition(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    with h5py.File(source, "r+") as handle:
        handle["library/precursor_df/sequence"][:] = ["P", "", ""]
    with pytest.raises(ValueError, match="acquisition-only reference fields"):
        _backfill(source, metadata, tmp_path / "labelled.hdf")
    assert not (tmp_path / "labelled.hdf").exists()


def test_explicit_scan_column_preserves_native_ids(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    with h5py.File(source, "r+") as handle:
        group = handle["library/precursor_df"]
        group["source_scan"] = group["spec_idx"][:]
        group["spec_idx"][:] = [101, 102, 103]
    output = tmp_path / "explicit.hdf"
    _backfill(source, metadata, output, scan_column="source_scan")
    with h5py.File(output, "r") as handle:
        np.testing.assert_array_equal(handle["library/precursor_df/spec_idx"][:], [101, 102, 103])
        np.testing.assert_array_equal(handle["library/precursor_df/source_scan"][:], [3, 8, 2])


@pytest.mark.parametrize("missing", ["spec_idx", "rt", "precursor_mz"])
def test_missing_source_join_columns_fail_before_creating_output(acquisition_pair, tmp_path, missing):
    source, metadata = acquisition_pair
    with h5py.File(source, "r+") as handle:
        del handle[f"library/precursor_df/{missing}"]
    output = tmp_path / "observed/run.hdf"
    with pytest.raises(ValueError, match="missing acquisition join columns"):
        _backfill(source, metadata, output)
    assert not output.parent.exists()


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("spec_idx", [3.0, 8.0, 2.0], "integer spectrum indices"),
        ("spec_idx", [3, 3, 2], "nonempty and unique"),
        ("spec_idx", np.array([], dtype=np.int64), "nonempty and unique"),
        ("rt", [20.0, 30.0], "inconsistent shapes"),
        ("precursor_mz", [[601.0], [701.0], [501.0]], "inconsistent shapes"),
    ],
)
def test_invalid_source_join_columns_fail_before_creating_output(acquisition_pair, tmp_path, column, values, message):
    source, metadata = acquisition_pair
    with h5py.File(source, "r+") as handle:
        group = handle["library/precursor_df"]
        del group[column]
        group[column] = values
    output = tmp_path / "observed/run.hdf"
    with pytest.raises(ValueError, match=message):
        _backfill(source, metadata, output)
    assert not output.parent.exists()


@pytest.mark.parametrize("existing", ["file", "symlink", "broken-symlink"])
def test_existing_outputs_are_never_replaced(acquisition_pair, tmp_path, existing):
    source, metadata = acquisition_pair
    output = tmp_path / "existing.hdf"
    if existing == "file":
        output.write_bytes(b"historical")
    else:
        output.symlink_to(source if existing == "symlink" else tmp_path / "absent.hdf")
    with pytest.raises(FileExistsError, match="already exists"):
        _backfill(source, metadata, output)
    if existing == "file":
        assert output.read_bytes() == b"historical"
    else:
        assert output.is_symlink()


@pytest.mark.parametrize("input_path", ["source", "metadata"])
def test_output_cannot_modify_either_immutable_input(acquisition_pair, input_path):
    source, metadata = acquisition_pair
    destination = source if input_path == "source" else metadata
    before = destination.read_bytes()
    with pytest.raises(ValueError, match="differ from both immutable inputs"):
        _backfill(source, metadata, destination)
    assert destination.read_bytes() == before


def test_destination_created_during_validation_is_not_overwritten(acquisition_pair, tmp_path, monkeypatch):
    source, metadata = acquisition_pair
    output = tmp_path / "observed/run.hdf"
    observed_columns = acquisition_hdf._observed_columns

    def competing_write(*args):
        columns = observed_columns(*args)
        output.parent.mkdir()
        output.write_bytes(b"other worker")
        return columns

    monkeypatch.setattr(acquisition_hdf, "_observed_columns", competing_write)
    with pytest.raises(FileExistsError):
        _backfill(source, metadata, output)
    assert output.read_bytes() == b"other worker"


@pytest.mark.parametrize("failure", ["copy", "dataset"])
def test_write_failure_reports_error_removes_own_output_and_allows_retry(
    acquisition_pair, tmp_path, monkeypatch, caplog, failure
):
    source, metadata = acquisition_pair
    original_source, original_metadata = source.read_bytes(), metadata.read_bytes()
    output = tmp_path / "observed/run.hdf"

    def failing_copy(input_handle, output_handle):
        output_handle.write(input_handle.read(32))
        raise OSError("injected HDF write failure")

    create_dataset = h5py.Group.create_dataset

    def failing_dataset(group, name, *args, **kwargs):
        if name == "charge_observed":
            raise OSError("injected HDF write failure")
        return create_dataset(group, name, *args, **kwargs)

    with monkeypatch.context() as patcher:
        if failure == "copy":
            patcher.setattr(acquisition_hdf.shutil, "copyfileobj", failing_copy)
        else:
            patcher.setattr(h5py.Group, "create_dataset", failing_dataset)
        with pytest.raises(OSError, match="injected HDF write failure"):
            _backfill(source, metadata, output)

    assert not output.exists()
    assert source.read_bytes() == original_source
    assert metadata.read_bytes() == original_metadata
    assert any(
        record.levelname == "ERROR"
        and str(output) in record.message
        and "removed incomplete output. Retry the same command." in record.message
        for record in caplog.records
    )
    _backfill(source, metadata, output)
    validate_hdf(output)
    with h5py.File(output, "r") as handle:
        assert handle["library/precursor_df/charge_observed"][:].tolist() == [4, 5, 3]


@pytest.mark.parametrize("option", ["--scan-offset", "--source-mz-kind"])
def test_cli_requires_explicit_scan_offset_and_source_mz_convention(acquisition_pair, tmp_path, option):
    source, metadata = acquisition_pair
    options = {"--scan-offset": "-1", "--source-mz-kind": "isolation-center"}
    del options[option]
    arguments = [str(source), str(metadata), str(tmp_path / "cli.hdf")]
    arguments.extend(value for pair in options.items() for value in pair)
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code != 0
    assert option in result.output
    assert not (tmp_path / "cli.hdf").exists()


def test_cli_preserves_complete_input_with_declared_indexing(acquisition_pair, tmp_path):
    source, metadata = acquisition_pair
    output = tmp_path / "cli.hdf"
    result = CliRunner().invoke(
        app,
        [str(source), str(metadata), str(output), "--scan-offset", "-1", "--source-mz-kind", "isolation-center"],
    )
    assert result.exit_code == 0, result.output
    validate_hdf(output)
    with h5py.File(output, "r") as handle:
        assert handle["library/precursor_df/spec_idx"][:].tolist() == [3, 8, 2]
