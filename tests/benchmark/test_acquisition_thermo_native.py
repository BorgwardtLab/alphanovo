# ruff: noqa: N802 - emulate the native Thermo reader API

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner


@pytest.fixture
def selected_module(monkeypatch):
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
def extraction_inputs(tmp_path):
    raw = tmp_path / "acquisition.raw"
    raw.write_bytes(b"original acquisition")
    selection = tmp_path / "selected.parquet"
    pq.write_table(pa.table({"spec_idx": [20, 10]}), selection)
    return raw, selection, tmp_path / "metadata.parquet"


@pytest.fixture
def metadata_reader(selected_module, monkeypatch):
    class Reader:
        FirstSpectrumNumber = 1
        LastSpectrumNumber = 100

        def __init__(self, _path):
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
            raise AssertionError("selected extraction must never load peaks")

        def Close(self):
            self.closed = True

    reader = Reader("")
    monkeypatch.setattr(selected_module, "RawFileReader", lambda _path: reader)
    return reader


def test_selected_extraction_reads_only_native_metadata_and_preserves_unknown_charge(
    selected_module, extraction_inputs, metadata_reader
):
    raw, selection, output = extraction_inputs
    original = raw.read_bytes()

    selected_module.extract_selected(raw, selection, output)

    result = pq.read_table(output)
    assert result.column("spec_idx").to_pylist() == [10, 20]
    assert result.column("rt").to_pylist() == [1.1, 2.1]
    assert result.column("precursor_mz_observed").to_pylist() == [510.75, 521.0]
    assert result.column("charge_observed").to_pylist() == [3, 0]
    assert result.column("isolation_center").to_pylist() == [511.0, 521.0]
    assert metadata_reader.scans == [11, 21]
    assert metadata_reader.closed
    assert raw.read_bytes() == original


@pytest.mark.parametrize("indices", [[], [10, 10], [-1], [101], [10.5], [None]])
def test_invalid_selected_scans_never_publish_metadata(selected_module, extraction_inputs, metadata_reader, indices):
    raw, selection, output = extraction_inputs
    pq.write_table(pa.table({"spec_idx": indices}), selection)
    with pytest.raises(ValueError):
        selected_module.extract_selected(raw, selection, output)
    assert not output.exists()


def test_reader_closes_when_selected_scan_is_not_msms(selected_module, extraction_inputs, metadata_reader, monkeypatch):
    raw, selection, output = extraction_inputs
    monkeypatch.setattr(metadata_reader, "GetMSOrderForScanNum", lambda _scan: 1)
    with pytest.raises(ValueError, match="not an MS/MS spectrum"):
        selected_module.extract_selected(raw, selection, output)
    assert metadata_reader.closed
    assert not output.exists()


def test_existing_metadata_is_preserved_before_reader_open(selected_module, extraction_inputs, monkeypatch):
    raw, selection, output = extraction_inputs
    output.write_bytes(b"previous metadata")
    monkeypatch.setattr(selected_module, "RawFileReader", lambda _path: pytest.fail("must not open RAW"))
    with pytest.raises(FileExistsError):
        selected_module.extract_selected(raw, selection, output)
    assert output.read_bytes() == b"previous metadata"


def test_selected_cli_accepts_exact_planned_arguments(selected_module, extraction_inputs, monkeypatch):
    calls = []
    monkeypatch.setattr(selected_module, "extract_selected", lambda *args: calls.append(args))
    result = CliRunner().invoke(selected_module.app, [str(path) for path in extraction_inputs])
    assert result.exit_code == 0, result.output
    assert calls == [extraction_inputs]
