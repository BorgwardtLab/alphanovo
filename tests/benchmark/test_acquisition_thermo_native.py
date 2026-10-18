# ruff: noqa: N802 - emulate the native Thermo reader API

import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest


@pytest.fixture
def reader_module(monkeypatch):
    raw_module = ModuleType("alpharaw.raw_access.pythermorawfilereader")
    raw_module.RawFileReader = object
    thermo_module = ModuleType("alpharaw.thermo")
    thermo_module._get_mono_and_charge = lambda trailer, _event: (trailer["mono"], trailer["charge"])
    monkeypatch.setitem(sys.modules, raw_module.__name__, raw_module)
    monkeypatch.setitem(sys.modules, thermo_module.__name__, thermo_module)
    name = "experiments.benchmark.acquisition_thermo_native"
    module = importlib.import_module(name)
    yield module
    sys.modules.pop(name, None)


@pytest.fixture
def raw_source(tmp_path):
    raw = tmp_path / "acquisition.raw"
    raw.write_bytes(b"original acquisition")
    return raw


@pytest.fixture
def metadata_reader(reader_module, monkeypatch):
    class Reader:
        FirstSpectrumNumber = 1
        LastSpectrumNumber = 100

        def __init__(self):
            self.closed = False
            self.scans = []

        def GetMSOrderForScanNum(self, _scan):
            return 2

        def GetScanEventForScanNum(self, scan):
            self.scans.append(scan)
            return SimpleNamespace(
                GetReaction=lambda _index: SimpleNamespace(PrecursorMass=500.0 + scan),
                GetIsolationWidth=lambda _index: 1.4,
            )

        def GetTrailerExtraForScanNum(self, scan):
            return {"mono": 0.0 if scan == 21 else 499.75 + scan, "charge": 0 if scan == 21 else 3}

        def RTFromScanNum(self, scan):
            return scan / 10

        def GetCentroidMassListFromScanNum(self, _scan):
            raise AssertionError("metadata extraction must never load centroid peaks")

        def GetProfileMassListFromScanNum(self, _scan):
            raise AssertionError("metadata extraction must never load profile peaks")

        def Close(self):
            self.closed = True

    reader = Reader()
    monkeypatch.setattr(reader_module, "RawFileReader", lambda _path: reader)
    return reader


def test_selected_extraction_reads_only_native_metadata_and_preserves_unknown_charge(
    reader_module, raw_source, metadata_reader
):
    original = raw_source.read_bytes()

    result = reader_module.read_metadata(raw_source, np.array([10, 20]))

    assert result.column("spec_idx").to_pylist() == [10, 20]
    assert result.column("rt").to_pylist() == [1.1, 2.1]
    assert result.column("precursor_mz_observed").to_pylist() == [510.75, 521.0]
    assert result.column("charge_observed").to_pylist() == [3, 0]
    assert result.column("isolation_center").to_pylist() == [511.0, 521.0]
    assert result.column("isolation_window_target_mz").to_pylist() == [511.0, 521.0]
    assert result.column("isolation_window_lower_offset").to_pylist() == [0.7, 0.7]
    assert result.column("isolation_window_upper_offset").to_pylist() == [0.7, 0.7]
    assert metadata_reader.scans == [11, 21]
    assert metadata_reader.closed
    assert raw_source.read_bytes() == original
    assert set(raw_source.parent.iterdir()) == {raw_source}


def test_reader_preserves_requested_selection_order(reader_module, raw_source, metadata_reader):
    result = reader_module.read_metadata(raw_source, np.array([20, 10]))

    assert result.column("spec_idx").to_pylist() == [20, 10]
    assert result.column("precursor_mz_observed").to_pylist() == [521.0, 510.75]
    assert metadata_reader.scans == [21, 11]


@pytest.mark.parametrize("indices", [[-1], [100], [101]])
def test_out_of_bounds_selected_scans_fail_and_close_reader(reader_module, raw_source, metadata_reader, indices):
    with pytest.raises(ValueError, match="outside the acquisition"):
        reader_module.read_metadata(raw_source, np.array(indices))

    assert metadata_reader.closed
    assert metadata_reader.scans == []


def test_reader_closes_when_selected_scan_is_not_msms(reader_module, raw_source, metadata_reader, monkeypatch):
    monkeypatch.setattr(metadata_reader, "GetMSOrderForScanNum", lambda _scan: 1)

    with pytest.raises(ValueError, match="not an MS/MS spectrum"):
        reader_module.read_metadata(raw_source, np.array([10]))

    assert metadata_reader.closed
    assert metadata_reader.scans == []


def test_full_acquisition_retains_ms1_and_native_scan_indices(reader_module, raw_source, metadata_reader, monkeypatch):
    metadata_reader.FirstSpectrumNumber = 7
    metadata_reader.LastSpectrumNumber = 9
    monkeypatch.setattr(metadata_reader, "GetMSOrderForScanNum", lambda scan: 1 if scan == 7 else 2)

    result = reader_module.read_metadata(raw_source)

    assert result.column("spec_idx").to_pylist() == [6, 7, 8]
    assert result.column("rt").to_pylist() == [0.7, 0.8, 0.9]
    assert result.column("precursor_mz_observed").to_pylist() == [-1.0, 507.75, 508.75]
    assert result.column("charge_observed").to_pylist() == [0, 3, 3]
    assert result.column("isolation_center").to_pylist() == [-1.0, 508.0, 509.0]
    assert result.column("isolation_window_target_mz").to_pylist() == [None, 508.0, 509.0]
    assert result.column("isolation_window_lower_offset").to_pylist() == [None, 0.7, 0.7]
    assert result.column("isolation_window_upper_offset").to_pylist() == [None, 0.7, 0.7]
    assert metadata_reader.scans == [8, 9]
    assert metadata_reader.closed


@pytest.mark.parametrize("selected", [False, True])
def test_nonpositive_precursor_uses_ms1_sentinel_only_for_whole_acquisition(
    reader_module, raw_source, metadata_reader, monkeypatch, selected
):
    metadata_reader.FirstSpectrumNumber = 21
    metadata_reader.LastSpectrumNumber = 21
    monkeypatch.setattr(
        metadata_reader,
        "GetScanEventForScanNum",
        lambda _scan: SimpleNamespace(
            GetReaction=lambda _index: SimpleNamespace(PrecursorMass=-2.0),
            GetIsolationWidth=lambda _index: 1.4,
        ),
    )
    monkeypatch.setattr(metadata_reader, "GetTrailerExtraForScanNum", lambda _scan: {"mono": -4.0, "charge": 5})

    result = reader_module.read_metadata(raw_source, np.array([20]) if selected else None)

    assert result.column("spec_idx").to_pylist() == [20]
    assert result.column("precursor_mz_observed").to_pylist() == ([-2.0] if selected else [-1.0])
    assert result.column("charge_observed").to_pylist() == ([5] if selected else [0])
    assert result.column("isolation_center").to_pylist() == ([-2.0] if selected else [-1.0])
    assert result.column("isolation_window_target_mz").to_pylist() == ([-2.0] if selected else [None])
    assert result.column("isolation_window_lower_offset").to_pylist() == ([0.7] if selected else [None])
    assert result.column("isolation_window_upper_offset").to_pylist() == ([0.7] if selected else [None])
    assert metadata_reader.closed


@pytest.mark.parametrize("selected", [False, True])
def test_nan_trailer_mz_preserves_the_selected_and_whole_reader_conventions(
    reader_module, raw_source, metadata_reader, monkeypatch, selected
):
    metadata_reader.FirstSpectrumNumber = 21
    metadata_reader.LastSpectrumNumber = 21
    monkeypatch.setattr(metadata_reader, "GetTrailerExtraForScanNum", lambda _scan: {"mono": float("nan"), "charge": 3})

    result = reader_module.read_metadata(raw_source, np.array([20]) if selected else None)

    mz = result.column("precursor_mz_observed")[0].as_py()
    if selected:
        assert mz == 521.0
    else:
        assert np.isnan(mz)
    assert result.column("charge_observed").to_pylist() == [3]
    assert result.column("isolation_center").to_pylist() == [521.0]


def test_empty_full_acquisition_returns_the_fixed_metadata_schema(reader_module, raw_source, metadata_reader):
    metadata_reader.LastSpectrumNumber = 0

    result = reader_module.read_metadata(raw_source)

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
    assert metadata_reader.closed
    assert metadata_reader.scans == []


def test_reader_closes_when_native_metadata_read_raises(reader_module, raw_source, metadata_reader, monkeypatch):
    def fail_read(_scan):
        raise RuntimeError("native reader failure")

    monkeypatch.setattr(metadata_reader, "GetTrailerExtraForScanNum", fail_read)

    with pytest.raises(RuntimeError, match="native reader failure"):
        reader_module.read_metadata(raw_source, np.array([10]))

    assert metadata_reader.closed
