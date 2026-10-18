import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pyarrow as pa
import pytest


def _parse_entry(spectrum):
    rt = float(spectrum["scanList"]["scan"][0]["scan start time"])
    assert isinstance(spectrum["m/z array"], np.ndarray)
    assert spectrum["m/z array"].size == 0
    assert isinstance(spectrum["intensity array"], np.ndarray)
    assert spectrum["intensity array"].size == 0
    ms_level = spectrum["ms level"]
    precursor_mz, charge = -1.0, 0
    if ms_level == 2:
        selected = spectrum["precursorList"]["precursor"][0]["selectedIonList"]["selectedIon"][0]
        precursor_mz = selected["selected ion m/z"]
        charge = int(selected.get("charge state") or 0)
    return rt, precursor_mz, -1.0, -1.0, ms_level, np.nan, charge, spectrum["m/z array"], spectrum["intensity array"]


@pytest.fixture
def selected_module(monkeypatch):
    native = ModuleType("alpharaw.mzml")
    native.parse_mzml_entry = _parse_entry
    monkeypatch.setitem(sys.modules, native.__name__, native)
    name = "experiments.benchmark.acquisition_mzml_native"
    module = importlib.import_module(name)
    yield module
    sys.modules.pop(name, None)


@pytest.fixture
def mzml_source(tmp_path):
    source = tmp_path / "acquisition.mzML"
    fixture = Path(__file__).resolve().parents[1] / "test_data/benchmark/acquisition_metadata.mzML"
    shutil.copyfile(fixture, source)
    return source


def test_indexed_xml_metadata_never_decodes_peaks_or_infers_missing_windows(selected_module, mzml_source):
    mzml_source.chmod(0o444)
    source_bytes = mzml_source.read_bytes()

    result = selected_module.read_metadata(mzml_source, np.array([1, 2]))

    assert result.column_names == [
        "spec_idx",
        "rt",
        "precursor_mz_observed",
        "charge_observed",
        "isolation_center",
        "isolation_window_target_mz",
        "isolation_window_lower_offset",
        "isolation_window_upper_offset",
    ]
    assert result.column("spec_idx").to_pylist() == [1, 2]
    assert result.column("rt").to_pylist() == [12.5, 900.0]
    assert result.column("precursor_mz_observed").to_pylist() == [500.125, 700.25]
    assert result.column("charge_observed").to_pylist() == [0, 3]
    assert result.column("isolation_center").to_pylist() == [500.75, None]
    assert result.column("isolation_window_target_mz").to_pylist() == [500.75, None]
    assert result.column("isolation_window_lower_offset").to_pylist() == [1.0, 0.5]
    assert result.column("isolation_window_upper_offset").to_pylist() == [2.0, 0.5]
    assert mzml_source.read_bytes() == source_bytes
    assert set(mzml_source.parent.iterdir()) == {mzml_source}


def test_full_acquisition_retains_ms1_and_original_spectrum_positions(selected_module, mzml_source):
    result = selected_module.read_metadata(mzml_source)

    assert result.column("spec_idx").to_pylist() == [0, 1, 2]
    assert result.column("rt").to_pylist() == [1.0, 12.5, 900.0]
    assert result.column("precursor_mz_observed").to_pylist() == [-1.0, 500.125, 700.25]
    assert result.column("charge_observed").to_pylist() == [0, 0, 3]
    assert result.column("isolation_center").to_pylist() == [None, 500.75, None]
    assert result.column("isolation_window_lower_offset").to_pylist() == [None, 1.0, 0.5]
    assert result.column("isolation_window_upper_offset").to_pylist() == [None, 2.0, 0.5]


def test_reads_only_selected_positions_with_peak_decoding_disabled(selected_module, mzml_source, monkeypatch):
    calls, options = [], []

    class PeakTrap:
        def __array__(self):
            raise AssertionError("fragment peaks must never be decoded")

    class Reader:
        def __init__(self, source, **kwargs):
            options.append((source, kwargs))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            calls.append("closed")

        def __len__(self):
            return 1000

        def __iter__(self):
            raise AssertionError("unselected mzML spectra must never be parsed")

        def get_by_index(self, index):
            calls.append(index)
            return {
                "scanList": {"scan": [{"scan start time": 10.0 + index}]},
                "ms level": 2,
                "precursorList": {"precursor": [{"selectedIonList": {"selectedIon": [{"selected ion m/z": 500.0}]}}]},
                "m/z array": PeakTrap(),
                "intensity array": PeakTrap(),
                "search_sequence": "PRIVATE",
            }

    monkeypatch.setattr(selected_module.mzml, "MzML", Reader)
    result = selected_module.read_metadata(mzml_source, np.array([1, 2]))

    assert options == [(str(mzml_source), {"decode_binary": False, "use_index": True})]
    assert calls == [1, 2, "closed"]
    assert result.column("rt").to_pylist() == [11.0, 12.0]
    assert "search_sequence" not in result.column_names


@pytest.mark.parametrize("indices", [[-1], [3], [1000]])
def test_out_of_bounds_selected_positions_fail(selected_module, mzml_source, indices):
    with pytest.raises(ValueError, match="outside the mzML"):
        selected_module.read_metadata(mzml_source, np.array(indices))


def test_ms1_selection_fails_instead_of_silently_omitting_requested_spectra(selected_module, mzml_source):
    with pytest.raises(ValueError, match="not an MS/MS spectrum"):
        selected_module.read_metadata(mzml_source, np.array([0]))


@pytest.fixture
def empty_reader(selected_module, monkeypatch):
    class Reader:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def __iter__(self):
            return iter(())

        def __len__(self):
            return 0

        def get_by_index(self, _index):
            raise AssertionError("full extraction must use sequential reads")

    monkeypatch.setattr(selected_module.mzml, "MzML", Reader)
    return Reader


def test_empty_acquisition_returns_typed_metadata(selected_module, mzml_source, empty_reader):
    result = selected_module.read_metadata(mzml_source)

    assert result.num_rows == 0
    assert result.schema == pa.schema(
        [
            ("spec_idx", pa.int64()),
            ("rt", pa.float64()),
            ("precursor_mz_observed", pa.float64()),
            ("charge_observed", pa.int64()),
            ("isolation_center", pa.float64()),
            ("isolation_window_target_mz", pa.float64()),
            ("isolation_window_lower_offset", pa.float64()),
            ("isolation_window_upper_offset", pa.float64()),
        ]
    )


def test_full_acquisition_rejects_mismatched_spectrum_index(selected_module, mzml_source, empty_reader, monkeypatch):
    monkeypatch.setattr(empty_reader, "__len__", lambda _self: 1)
    with pytest.raises(AssertionError, match="spectrum index and parsed metadata disagree"):
        selected_module.read_metadata(mzml_source)


def test_native_alpharaw_scalar_parsing_matches_metadata(mzml_source, tmp_path):
    native_python = os.environ.get("RAWISO_PYTHON")
    if native_python is None:
        pytest.skip("set RAWISO_PYTHON to the prepared AlphaRaw interpreter")
    code = """
from pathlib import Path
import sys
import numpy as np
from alpharaw.mzml import parse_mzml_entry
from pyteomics import mzml
from experiments.benchmark.acquisition_mzml_native import read_metadata
source = Path(sys.argv[1])
table = read_metadata(source, np.array([1, 2]))
with mzml.MzML(str(source), decode_binary=False, use_index=True) as reader:
    for row in table.to_pylist():
        item = reader.get_by_index(row["spec_idx"])
        item["m/z array"] = np.array([100.0, 200.0])
        item["intensity array"] = np.array([1.0, 2.0])
        expected = parse_mzml_entry(item)
        assert (row["rt"], row["precursor_mz_observed"], row["charge_observed"]) == (expected[0], expected[1], expected[6])
assert table.column("charge_observed").to_pylist() == [0, 3]
assert table.column("isolation_center").to_pylist() == [500.75, None]
assert read_metadata(source).column("spec_idx").to_pylist() == [0, 1, 2]
"""
    environment = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
    }
    result = subprocess.run(  # noqa: S603
        [native_python, "-c", code, str(mzml_source)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
