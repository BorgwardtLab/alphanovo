"""Read unchanged spectra and Boolean metadata through the native streaming API."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Value
from datasets.table import CastError
from experiments.instanovo_metaptcm.native_schema import native_boolean_schema
from instanovo.utils.data_handler import SpectrumDataFrame


@pytest.fixture
def spectrum_files(tmp_path):
    table = pa.table(
        {
            "mz_array": pa.array([[], [100.25, 200.5]], type=pa.list_(pa.float32())),
            "intensity_array": pa.array([[], [0.5, 1.0]], type=pa.list_(pa.float32())),
            "precursor_mz": pa.array([450.25, 551.5], type=pa.float64()),
            "precursor_charge": pa.array([2, 3], type=pa.int64()),
            "sequence": ["PEPTIDE", "PEPTIDER"],
            "spectrum_id": ["empty", "measured"],
            "source_empty_spectrum": [True, False],
            "source_intensity_max": pa.array([None, 50.0], type=pa.float64()),
        }
    )
    paths = []
    for index in range(table.num_rows):
        path = tmp_path / f"shard-{index}.parquet"
        pq.write_table(table.slice(index, 1), path)
        paths.append(str(path))
    return paths, table.to_pylist()


def test_native_streaming_preserves_spectra_and_boolean_metadata(spectrum_files):
    paths, expected = spectrum_files
    original = SpectrumDataFrame.__dict__["_get_unified_schema"]
    sdf = SpectrumDataFrame.load(paths, lazy=True, shuffle=False, is_annotated=True)

    with pytest.raises(CastError, match="column names don't match"):
        list(sdf.to_dataset(force_unified_schema=True))

    with native_boolean_schema():
        dataset = sdf.to_dataset(force_unified_schema=True)
        assert dataset.features["source_empty_spectrum"] == Value("bool")
        assert list(dataset) == expected

    assert SpectrumDataFrame.__dict__["_get_unified_schema"] is original
    assert list(dataset) == expected


def test_schema_scope_restores_native_method_after_exception():
    original = SpectrumDataFrame.__dict__["_get_unified_schema"]

    with pytest.raises(RuntimeError, match="loading interrupted"), native_boolean_schema():
        assert SpectrumDataFrame.__dict__["_get_unified_schema"] is not original
        raise RuntimeError("loading interrupted")

    assert SpectrumDataFrame.__dict__["_get_unified_schema"] is original


def test_unsupported_metadata_fails_before_streaming(tmp_path):
    path = tmp_path / "unsupported.parquet"
    pq.write_table(pa.table({"unsupported": pa.array([b"audit"], type=pa.binary())}), path)
    original = SpectrumDataFrame.__dict__["_get_unified_schema"]

    with pytest.raises(ValueError, match="omitted columns.*unsupported"), native_boolean_schema():
        SpectrumDataFrame._get_unified_schema([str(path)])

    assert SpectrumDataFrame.__dict__["_get_unified_schema"] is original


def test_conflicting_boolean_metadata_is_rejected(tmp_path):
    paths = [tmp_path / "text.parquet", tmp_path / "boolean.parquet"]
    pq.write_table(pa.table({"audit": ["true"]}), paths[0])
    pq.write_table(pa.table({"audit": [True]}), paths[1])

    with pytest.raises(ValueError, match="Conflicting Boolean schema.*audit"), native_boolean_schema():
        SpectrumDataFrame._get_unified_schema([str(path) for path in paths])
