import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner


def _parse_entry(spectrum):
    rt = float(spectrum["scanList"]["scan"][0]["scan start time"])
    selected = spectrum["precursorList"]["precursor"][0]["selectedIonList"]["selectedIon"][0]
    assert isinstance(spectrum["m/z array"], np.ndarray)
    assert spectrum["m/z array"].size == 0
    assert isinstance(spectrum["intensity array"], np.ndarray)
    assert spectrum["intensity array"].size == 0
    return (
        rt,
        selected["selected ion m/z"],
        -1.0,
        -1.0,
        spectrum["ms level"],
        np.nan,
        int(selected.get("charge state") or 0),
        spectrum["m/z array"],
        spectrum["intensity array"],
    )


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
def extraction_inputs(tmp_path):
    source = tmp_path / "acquisition.mzML"
    source.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <cvList count="2">
    <cv id="MS" fullName="Proteomics Standards Initiative Mass Spectrometry Ontology" version="4" URI="https://example.org/ms.obo"/>
    <cv id="UO" fullName="Unit Ontology" version="1" URI="https://example.org/uo.obo"/>
  </cvList>
  <run id="fixture"><spectrumList count="3">
    <spectrum id="scan=100" index="0" defaultArrayLength="0">
      <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>
      <scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="1" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/></scan></scanList>
    </spectrum>
    <spectrum id="scan=742" index="1" defaultArrayLength="1">
      <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>
      <scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="12.5" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/></scan></scanList>
      <precursorList count="1"><precursor>
        <isolationWindow>
          <cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500.75"/>
          <cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="1"/>
          <cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="2"/>
        </isolationWindow>
        <selectedIonList count="1"><selectedIon><cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="500.125"/></selectedIon></selectedIonList>
      </precursor></precursorList>
      <binaryDataArrayList count="2">
        <binaryDataArray encodedLength="12"><cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/><cvParam cvRef="MS" accession="MS:1000576" name="no compression"/><binary>NEVER_DECODE</binary></binaryDataArray>
        <binaryDataArray encodedLength="12"><cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/><cvParam cvRef="MS" accession="MS:1000576" name="no compression"/><binary>NEVER_DECODE</binary></binaryDataArray>
      </binaryDataArrayList>
    </spectrum>
    <spectrum id="scan=900" index="2" defaultArrayLength="0">
      <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>
      <scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="900" unitCvRef="UO" unitAccession="UO:0000010" unitName="second"/></scan></scanList>
      <precursorList count="1"><precursor>
        <isolationWindow>
          <cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="0.5"/>
          <cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="0.5"/>
        </isolationWindow>
      <selectedIonList count="1"><selectedIon>
        <cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="700.25"/>
        <cvParam cvRef="MS" accession="MS:1000041" name="charge state" value="3"/>
      </selectedIon></selectedIonList></precursor></precursorList>
    </spectrum>
  </spectrumList></run>
</mzML>
"""
    )
    selection = tmp_path / "selected.parquet"
    pq.write_table(pa.table({"spec_idx": [2, 1], "search_sequence": ["PRIVATE", "PRIVATE"]}), selection)
    return source, selection, tmp_path / "metadata.parquet"


def test_indexed_xml_extraction_never_decodes_peaks_or_infers_missing_windows(selected_module, extraction_inputs):
    source, selection, output = extraction_inputs
    source.chmod(0o444)
    selection.chmod(0o444)
    source_bytes, selection_bytes = source.read_bytes(), selection.read_bytes()

    selected_module.extract_selected(source, selection, output)

    result = pq.read_table(output)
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
    assert source.read_bytes() == source_bytes
    assert selection.read_bytes() == selection_bytes
    assert output.stat().st_mode & 0o040
    assert set(source.parent.iterdir()) == {source, selection, output}


def test_reads_only_selected_positions_with_peak_decoding_disabled(selected_module, extraction_inputs, monkeypatch):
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

    source, selection, output = extraction_inputs
    monkeypatch.setattr(selected_module.mzml, "MzML", Reader)
    selected_module.extract_selected(source, selection, output)

    assert options == [(str(source.resolve()), {"decode_binary": False, "use_index": True})]
    assert calls == [1, 2, "closed"]
    assert pq.read_table(output).column("rt").to_pylist() == [11.0, 12.0]


@pytest.mark.parametrize("indices", [[], [1, 1], [-1], [3], [1000], [1.5], [None], [True]])
def test_invalid_selection_never_publishes_metadata(selected_module, extraction_inputs, indices):
    source, selection, output = extraction_inputs
    pq.write_table(pa.table({"spec_idx": indices}), selection)
    with pytest.raises(ValueError):
        selected_module.extract_selected(source, selection, output)
    assert not output.exists()
    assert not list(output.parent.glob(".metadata.parquet.*"))


def test_missing_selection_column_fails_before_opening_mzml(selected_module, extraction_inputs, monkeypatch):
    source, selection, output = extraction_inputs
    pq.write_table(pa.table({"scan": [1]}), selection)
    monkeypatch.setattr(selected_module.mzml, "MzML", lambda *_args, **_kwargs: pytest.fail("must not open mzML"))
    with pytest.raises(ValueError, match="selection lacks acquisition spec_idx"):
        selected_module.extract_selected(source, selection, output)
    assert not output.exists()


def test_ms1_selection_fails_without_silently_omitting_requested_rows(selected_module, extraction_inputs, monkeypatch):
    source, selection, output = extraction_inputs
    pq.write_table(pa.table({"spec_idx": [0]}), selection)
    monkeypatch.setattr(selected_module, "parse_mzml_entry", lambda _entry: (1.0, -1.0, -1.0, -1.0, 1, 0.0, 0, [], []))
    with pytest.raises(ValueError, match="not an MS/MS spectrum"):
        selected_module.extract_selected(source, selection, output)
    assert not output.exists()


@pytest.mark.parametrize("existing", ["file", "symlink", "broken-symlink"])
def test_existing_output_is_preserved_before_acquisition_reader_opens(
    selected_module, extraction_inputs, tmp_path, monkeypatch, existing
):
    source, selection, output = extraction_inputs
    if existing == "file":
        output.write_bytes(b"previous metadata")
    else:
        other = tmp_path / "other"
        if existing == "symlink":
            other.touch()
        output.symlink_to(other)
    monkeypatch.setattr(selected_module.mzml, "MzML", lambda *_args, **_kwargs: pytest.fail("must not open mzML"))
    with pytest.raises(FileExistsError):
        selected_module.extract_selected(source, selection, output)
    assert output.read_bytes() == b"previous metadata" if existing == "file" else output.is_symlink()


@pytest.mark.parametrize("which", [0, 1])
def test_output_must_not_replace_either_input(selected_module, extraction_inputs, which):
    source, selection, _output = extraction_inputs
    destination = (source, selection)[which]
    before = destination.read_bytes()
    with pytest.raises(ValueError, match="distinct from both inputs"):
        selected_module.extract_selected(source, selection, destination)
    assert destination.read_bytes() == before


@pytest.mark.parametrize("which", [0, 1])
def test_physical_input_changes_abort_publication(selected_module, extraction_inputs, monkeypatch, which):
    source, selection, output = extraction_inputs
    original = selected_module._read_selected

    def changed(path, indices):
        table = original(path, indices)
        target = (source, selection)[which]
        target.write_bytes(target.read_bytes() + b"changed")
        return table

    monkeypatch.setattr(selected_module, "_read_selected", changed)
    with pytest.raises(RuntimeError, match="input changed while being read"):
        selected_module.extract_selected(source, selection, output)
    assert not output.exists()


def test_atomic_publication_refuses_competing_destination(selected_module, extraction_inputs, monkeypatch):
    source, selection, output = extraction_inputs

    def competing_publish(_temporary, destination):
        destination.write_bytes(b"other worker")
        raise FileExistsError(destination)

    monkeypatch.setattr(selected_module.os, "link", competing_publish)
    with pytest.raises(FileExistsError):
        selected_module.extract_selected(source, selection, output)
    assert output.read_bytes() == b"other worker"
    assert not list(output.parent.glob(".metadata.parquet.*"))


def test_cli_accepts_exact_scheduled_selected_metadata_arguments(selected_module, extraction_inputs, monkeypatch):
    calls = []
    monkeypatch.setattr(selected_module, "extract_selected", lambda *args: calls.append(args))
    result = CliRunner().invoke(selected_module.app, [str(path) for path in extraction_inputs])
    assert result.exit_code == 0, result.output
    assert calls == [extraction_inputs]


def test_native_alpharaw_scalar_parsing_matches_selected_metadata(extraction_inputs, tmp_path):
    native_python = os.environ.get("RAWISO_PYTHON")
    if native_python is None:
        pytest.skip("set RAWISO_PYTHON to the prepared AlphaRaw interpreter")
    source, selection, output = extraction_inputs
    code = """
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
from alpharaw.mzml import parse_mzml_entry
from pyteomics import mzml
from experiments.benchmark.acquisition_mzml_native import extract_selected
source, selection, output = map(Path, sys.argv[1:])
extract_selected(source, selection, output)
table = pq.read_table(output)
with mzml.MzML(str(source), decode_binary=False, use_index=True) as reader:
    for row in table.to_pylist():
        item = reader.get_by_index(row["spec_idx"])
        item["m/z array"] = np.array([100.0, 200.0])
        item["intensity array"] = np.array([1.0, 2.0])
        expected = parse_mzml_entry(item)
        assert (row["rt"], row["precursor_mz_observed"], row["charge_observed"]) == (expected[0], expected[1], expected[6])
assert table.column("charge_observed").to_pylist() == [0, 3]
assert table.column("isolation_center").to_pylist() == [500.75, None]
"""
    environment = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
    }
    result = subprocess.run(  # noqa: S603
        [native_python, "-c", code, str(source), str(selection), str(output)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
