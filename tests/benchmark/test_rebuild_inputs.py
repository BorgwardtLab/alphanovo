"""Rebuilt model inputs retain acquisition charges and reference populations."""

import base64
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml
from pyteomics import mgf, mzml
from typer.testing import CliRunner

from experiments.benchmark.rebuild_inputs import (
    _prepare_reference,
    _read_acquisition,
    _read_mzml_spectrum,
    app,
    rebuild,
)


@pytest.mark.parametrize("source_spectrum_ids", [["101", "147"], ["00101", "00147"]])
def test_raw_extraction_retains_native_scan_identifiers(tmp_path, source_spectrum_ids):
    path = tmp_path / "extracted.parquet"
    pd.DataFrame({"source_spec_idx": [0, 3], "source_spectrum_id": source_spectrum_ids}).to_parquet(path)
    acquired = _read_acquisition(tmp_path / "run.raw", np.array([0, 3]), path, mzml_positive_intensity_only=False)
    assert acquired.index.tolist() == [0, 3]
    assert acquired.source_spectrum_id.tolist() == source_spectrum_ids


def _binary_array(values: list[float], *, intensity: bool = False) -> str:
    encoded = base64.b64encode(np.asarray(values, dtype="<f8").tobytes()).decode()
    accession, name = ("MS:1000515", "intensity array") if intensity else ("MS:1000514", "m/z array")
    return (
        f'<binaryDataArray encodedLength="{len(encoded)}">'
        '<cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>'
        '<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>'
        f'<cvParam cvRef="MS" accession="{accession}" name="{name}" value=""/>'
        f"<binary>{encoded}</binary></binaryDataArray>"
    )


def _write_mzml(path: Path, charge_unknown: int | None, mass_first: float = 100.0) -> None:
    spectra = []
    for index, scan, charge, rt, masses, intensities in [
        (0, 101, 3, 1, [mass_first, 200.0], [5.0, 10.0]),
        (1, 205, charge_unknown, 2, [150.0, 250.0], [15.0, 20.0]),
    ]:
        charge_parameter = (
            f'<cvParam cvRef="MS" accession="MS:1000041" name="charge state" value="{charge}"/>'
            if charge is not None
            else ""
        )
        spectra.append(
            f'<spectrum index="{index}" id="controllerType=0 controllerNumber=1 scan={scan}" defaultArrayLength="2">'
            '<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>'
            '<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>'
            '<scanList count="1"><scan>'
            f'<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}" '
            'unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>'
            '</scan></scanList><precursorList count="1"><precursor><isolationWindow>'
            '<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500"/>'
            '<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="0.7"/>'
            '<cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="0.8"/>'
            '</isolationWindow><selectedIonList count="1"><selectedIon>'
            '<cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="500"/>'
            f"{charge_parameter}</selectedIon></selectedIonList></precursor></precursorList>"
            '<binaryDataArrayList count="2">'
            f"{_binary_array(masses)}{_binary_array(intensities, intensity=True)}"
            "</binaryDataArrayList></spectrum>"
        )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">'
        '<cvList count="2">'
        '<cv id="MS" fullName="PSI-MS" version="4.1.0" URI="https://purl.obolibrary.org/obo/ms.obo"/>'
        '<cv id="UO" fullName="Unit Ontology" version="1.0" URI="https://purl.obolibrary.org/obo/uo.obo"/>'
        '</cvList><run id="run"><spectrumList count="2">'
        f"{''.join(spectra)}</spectrumList></run></mzML>"
    )


@pytest.fixture
def rebuild_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr("experiments.benchmark.rebuild_inputs.configure_logging", lambda *_args: None)
    source = tmp_path / "source"
    source.mkdir()
    acquisition = source / "run.mzML"
    _write_mzml(acquisition, None)
    reference = source / "reference.hdf"
    with h5py.File(reference, "w") as handle:
        precursors = handle.create_group("library/precursor_df")
        for name, values in {
            "spec_idx": [41, 52],
            "source_spec_idx": [1, 0],
            "raw_name": [b"run", b"run"],
            "charge": [2, 2],
            "charge_reference": [2, 2],
            "charge_observed": [2, 2],
            "precursor_mz": [600.0, 600.0],
            "precursor_mz_observed": [999.0, 999.0],
            "rt": [2.0, 1.0],
            "rt_norm": [1.0, 0.5],
            "sequence": [b"PEPTIDE", b"PEPTIDE"],
            "mods": [b"", b""],
            "mod_sites": [b"", b""],
            "nAA": [7, 7],
            "ms_level": [2, 2],
            "flat_frag_start_idx": [0, 2],
            "flat_frag_stop_idx": [2, 4],
            "isolation_window_target_mz": [499.0, 499.0],
            "isolation_window_lower_offset": [0.5, 0.5],
            "isolation_window_upper_offset": [0.5, 0.5],
        }.items():
            precursors[name] = values
        fragments = handle.create_group("library/fragment_df")
        fragments["mz"] = [150.0, 250.0, 100.0, 200.0]
        fragments["intensity"] = [15.0, 20.0, 5.0, 10.0]
    manifest = source / "acquisitions.csv"
    manifest.write_text("raw_name,acquisition_source\nrun,run.mzML\nunused,unavailable.mzML\n")
    configuration = tmp_path / "configuration"
    configuration.mkdir()
    config_path = configuration / "rebuild.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "raw": None,
                "benchmarks": [
                    {
                        "name": "example",
                        "dataset": "test",
                        "species": "mouse",
                        "reference_hdf": "../source/reference.hdf",
                        "acquisition_manifest": "../source/acquisitions.csv",
                        "acquisition_keys": ["raw_name"],
                        "source_index_column": "source_spec_idx",
                        "source_index_offset": 0,
                        "mzml_positive_intensity_only": False,
                        "charge_reference_column": "charge_reference",
                        "precursor_match_mode": "window",
                        "rt_minutes_tolerance": 0.000001,
                    }
                ],
            }
        )
    )
    return {
        "acquisition": acquisition,
        "reference": reference,
        "manifest": manifest,
        "config": config_path,
        "output": tmp_path / "rebuilt",
    }


@pytest.fixture(params=[np.float32, np.float64])
def acquisition_selection(request, monkeypatch):
    masses = {
        1: np.array([300.123456789]),
        3: np.array([101.123456789, 203.987654321]),
    }
    intensities = {1: np.array([30.125]), 3: np.array([10.25, 20.5])}
    selected = [3, 1, 3]
    fragments = {
        "mz": np.concatenate([masses[index] for index in selected]).astype(request.param),
        "intensity": np.concatenate([intensities[index] for index in selected]).astype(request.param),
    }
    frame = pd.DataFrame(
        {
            "spec_idx": [12, 10, 15],
            "acquisition_source": ["b.mzML", "a.mzML", "b.mzML"],
            "acquisition_spec_idx": selected,
            "sequence": ["MPEP", "ACDE", "MPEP"],
            "mods": ["", "", "Oxidation@M"],
            "mod_sites": ["", "", "1"],
            "nAA": np.array([4, 4, 4], dtype=np.int16),
            "charge_observed": np.zeros(3, dtype=np.float32),
            "charge": 2,
            "precursor_mz": 600.0,
            "rt": [1.0, 0.5, 1.0],
            "flat_frag_start_idx": np.array([0, 2, 3], dtype=np.uint32),
            "flat_frag_stop_idx": np.array([2, 3, 5], dtype=np.uint32),
        },
        index=[7, 3, 9],
    )

    def read_acquisition(source, indices, raw_output, *, mzml_positive_intensity_only):
        assert raw_output is None
        assert not mzml_positive_intensity_only
        return pd.DataFrame(
            [
                {
                    "source_spec_idx": index,
                    "source_spectrum_id": f"scan={index}",
                    "rt": 0.5 if index == 1 else 1.0,
                    "charge_observed": np.nan if index == 1 else 3.0,
                    "precursor_mz_observed": 500.25,
                    "precursor_mz_source": "isolation_target",
                    "isolation_window_target_mz": 500.25,
                    "isolation_window_lower_offset": 0.5,
                    "isolation_window_upper_offset": 0.7,
                    "mzs": masses[index],
                    "intensities": intensities[index],
                }
                for index in indices
            ]
        ).set_index("source_spec_idx")

    monkeypatch.setattr("experiments.benchmark.rebuild_inputs._read_acquisition", read_acquisition)
    return frame, fragments


def test_rebuild_aligns_repeated_acquisitions_and_preserves_storage(acquisition_selection, tmp_path):
    frame, fragments = acquisition_selection
    original = frame.copy()
    result, peaks = _prepare_reference(
        frame,
        fragments,
        {"rt_minutes_tolerance": 1e-6, "mzml_positive_intensity_only": False},
        None,
        tmp_path,
    )

    assert result.index.tolist() == [7, 3, 9]
    assert result.spec_idx.tolist() == frame.spec_idx.tolist()
    assert result.source_file.tolist() == ["b.mzML", "a.mzML", "b.mzML"]
    assert result.source_spectrum_id.tolist() == ["scan=3", "scan=1", "scan=3"]
    np.testing.assert_equal(result.charge_observed.to_numpy(), [3.0, np.nan, 3.0])
    np.testing.assert_equal(result.charge.to_numpy(), result.charge_observed.to_numpy())
    assert result.charge_observed.dtype == np.float32
    assert result.nAA.dtype == np.int16
    assert result.flat_frag_start_idx.dtype == np.uint32
    assert result.flat_frag_stop_idx.dtype == np.uint32
    assert result.mods.tolist() == ["", "", "Oxidation@M"]
    assert result.mod_sites.tolist() == ["", "", "1"]
    assert result.precursor_mz_observed.tolist() == [500.25] * 3
    assert result.precursor_mz_reference.tolist() == [600.0] * 3
    for column in peaks:
        assert peaks[column].dtype == fragments[column].dtype
        np.testing.assert_array_equal(peaks[column], fragments[column])
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("multiple-precursors", "multiple precursor assignments"),
        ("multiple-selected-ions", "multiple selected ions"),
    ],
)
def test_acquisition_requires_one_unambiguous_assignment(rebuild_inputs, problem, message):
    with mzml.MzML(str(rebuild_inputs["acquisition"]), use_index=False) as reader:
        spectrum = next(reader)
    precursors = spectrum["precursorList"]["precursor"]
    ions = precursors[0]["selectedIonList"]["selectedIon"]
    if problem == "multiple-precursors":
        precursors.append(deepcopy(precursors[0]))
    else:
        ions.append(deepcopy(ions[0]))

    with pytest.raises(AssertionError, match=message):
        _read_mzml_spectrum(spectrum, 0, positive_intensity_only=False)


def test_rebuild_requires_acquisition_mapping_for_every_reference(rebuild_inputs):
    rebuild_inputs["manifest"].write_text("raw_name,acquisition_source\nother,run.mzML\n")

    with pytest.raises((ValueError, AssertionError), match="[Mm]apping|[Aa]cquisition|missing|Missing"):
        rebuild(rebuild_inputs["config"], rebuild_inputs["output"])

    assert not (rebuild_inputs["output"] / "example/input.hdf").exists()


@pytest.mark.parametrize("mismatch", ["retention-time", "fragment-masses"])
def test_rebuild_rejects_a_wrong_acquisition_join(rebuild_inputs, mismatch):
    with h5py.File(rebuild_inputs["reference"], "r+") as handle:
        if mismatch == "retention-time":
            handle["library/precursor_df/rt"][1] = 10.0
        else:
            handle["library/fragment_df/mz"][2] = 101.0

    with pytest.raises((ValueError, AssertionError), match="[Rr]etention|[Rr][Tt]|[Pp]eak|[Ff]ragment|[Ss]pectrum"):
        rebuild(rebuild_inputs["config"], rebuild_inputs["output"])

    assert not (rebuild_inputs["output"] / "example/input.hdf").exists()


@pytest.mark.parametrize("positive_intensity_only", [False, True])
def test_mzml_peak_convention_preserves_nonzero_pairs(rebuild_inputs, positive_intensity_only):
    with mzml.MzML(str(rebuild_inputs["acquisition"])) as reader:
        spectrum = reader.get_by_index(0)
    spectrum["m/z array"] = np.array([100.0, 150.0, 200.0])
    spectrum["intensity array"] = np.array([5.0, 0.0, 10.0])
    acquired = _read_mzml_spectrum(spectrum, 0, positive_intensity_only=positive_intensity_only)
    selected = [0, 2] if positive_intensity_only else [0, 1, 2]
    np.testing.assert_array_equal(acquired["mzs"], spectrum["m/z array"][selected])
    np.testing.assert_array_equal(acquired["intensities"], spectrum["intensity array"][selected])
    assert acquired["precursor_mz_observed"] == 500.0
    assert acquired["charge_observed"] == 3


@pytest.mark.parametrize(("charge_unknown", "charge_expected"), [(None, np.nan), (0, np.nan), (2, 2)])
def test_rebuild_keeps_complete_labeled_entries_and_acquisition_values(rebuild_inputs, charge_unknown, charge_expected):
    paths = rebuild_inputs
    _write_mzml(paths["acquisition"], charge_unknown)
    original = paths["reference"].read_bytes()
    reports = rebuild(paths["config"], paths["output"])
    assert reports[0]["reference_psms"] == 2
    assert reports[0]["reference_spectra"] == 2
    assert reports[0]["unknown_charge_entries"] == int(not charge_unknown)
    destination = paths["output"] / "example"
    reference = pd.read_parquet(paths["output"] / "references.parquet")
    assert reference.input_entry_id.tolist() == ["0", "1"]
    assert reference.source_spectrum_id.tolist() == [
        "controllerType=0 controllerNumber=1 scan=205",
        "controllerType=0 controllerNumber=1 scan=101",
    ]
    with h5py.File(destination / "example.hdf") as handle:
        group = handle["library/precursor_df"]
        np.testing.assert_equal(group["charge"][:], [charge_expected, 3])
        assert group["sequence"].asstr()[:].tolist() == ["PEPTIDE", "PEPTIDE"]
        assert group["precursor_mz"][:].tolist() == [500.0, 500.0]
        assert group["rt"][:].tolist() == [2.0, 1.0]
        assert group["rt_norm"][:].tolist() == [1.0, 0.5]
        np.testing.assert_array_equal(handle["library/fragment_df/mz"][:], [150.0, 250.0, 100.0, 200.0])
    with mgf.MGF(str(destination / "example.mgf")) as spectra:
        assert [spectrum["params"]["rtinseconds"] for spectrum in spectra] == [120.0, 60.0]
    assert paths["reference"].read_bytes() == original


def test_rebuild_cli(rebuild_inputs):
    paths = rebuild_inputs
    result = CliRunner().invoke(app, [str(paths["config"]), "--output-dir", str(paths["output"])])
    assert result.exit_code == 0, result.exception
    assert (paths["output"] / "input_mapping.parquet").is_file()


def test_rebuild_deduplicates_exact_psms_across_configured_files(rebuild_inputs):
    paths = rebuild_inputs
    config = yaml.safe_load(paths["config"].read_text())
    config["benchmarks"].append({**config["benchmarks"][0], "name": "repeat"})
    paths["config"].write_text(yaml.safe_dump(config))
    reports = rebuild(paths["config"], paths["output"])
    assert [report["reference_psms"] for report in reports] == [2, 0]
    assert len(pd.read_parquet(paths["output"] / "references.parquet")) == 2
    assert not (paths["output"] / "repeat/repeat.hdf").exists()
