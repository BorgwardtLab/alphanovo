"""Rebuilt model inputs retain acquisition charges and reference populations."""

import base64
import json
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml
from pyteomics import mgf, mzml
from typer.testing import CliRunner

from experiments.benchmark.rebuild_inputs import _read_mzml_spectrum, app, rebuild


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


def _write_mzml(path: Path, charge_unknown: int | None) -> None:
    spectra = []
    for index, scan, charge, rt, masses, intensities in [
        (0, 101, 3, 1, [100.0, 200.0], [5.0, 10.0]),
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
def rebuild_inputs(tmp_path):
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
            "precursor_mz_observed": [500.0, 500.0],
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
                        "reference_hdf": "../source/reference.hdf",
                        "acquisition_manifest": "../source/acquisitions.csv",
                        "acquisition_keys": ["raw_name"],
                        "source_index_column": "source_spec_idx",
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


@pytest.mark.parametrize("charge_unknown", [None, 0], ids=["missing-charge", "zero-charge"])
def test_rebuild_uses_acquisition_charge_and_preserves_unavailable_references(rebuild_inputs, charge_unknown):
    _write_mzml(rebuild_inputs["acquisition"], charge_unknown)
    sources_before = {name: rebuild_inputs[name].read_bytes() for name in ["acquisition", "reference", "manifest"]}

    records = rebuild(rebuild_inputs["config"], rebuild_inputs["output"])

    assert records == [
        {
            "benchmark": "example",
            "reference_spectrum_entries": 2,
            "native_spectrum_entries": 1,
            "unknown_charge_entries": 1,
            "charge_disagreements": 1,
        }
    ]
    output = rebuild_inputs["output"] / "example"
    with h5py.File(output / "reference.hdf", "r") as handle:
        precursors = handle["library/precursor_df"]
        assert precursors["spec_idx"][:].tolist() == [41, 52]
        assert precursors["source_spec_idx"][:].tolist() == [1, 0]
        assert precursors["sequence"].asstr()[:].tolist() == ["PEPTIDE", "PEPTIDE"]
        assert precursors["charge_reference"][:].tolist() == [2, 2]
        assert precursors["charge"][:].tolist() == [0, 3]
        assert precursors["charge_observed"][:].tolist() == [0, 3]
        np.testing.assert_array_equal(precursors["precursor_mz_reference"][:], [600.0, 600.0])
        np.testing.assert_array_equal(precursors["precursor_mz"][:], [500.0, 500.0])
        np.testing.assert_array_equal(precursors["precursor_mz_observed"][:], [500.0, 500.0])
        np.testing.assert_array_equal(precursors["rt_norm"][:], [1.0, 0.5])
        np.testing.assert_array_equal(precursors["isolation_window_target_mz"][:], [500.0, 500.0])
        np.testing.assert_array_equal(precursors["isolation_window_lower_offset"][:], [0.7, 0.7])
        np.testing.assert_array_equal(precursors["isolation_window_upper_offset"][:], [0.8, 0.8])
    with h5py.File(output / "input.hdf", "r") as handle:
        precursors = handle["library/precursor_df"]
        assert precursors["spec_idx"][:].tolist() == [0]
        assert precursors["charge"][:].tolist() == [3]
        assert precursors["charge_observed"][:].tolist() == [3]
        np.testing.assert_array_equal(precursors["precursor_mz"][:], [500.0])
        np.testing.assert_array_equal(precursors["rt_norm"][:], [0.5])
        assert "charge_reference" not in precursors
        for column in ["sequence", "mods", "mod_sites"]:
            assert precursors[column].asstr()[:].tolist() == [""]
        assert precursors["nAA"][:].tolist() == [0]
        np.testing.assert_array_equal(handle["library/fragment_df/mz"][:], [100.0, 200.0])
        np.testing.assert_array_equal(handle["library/fragment_df/intensity"][:], [5.0, 10.0])
    with mgf.MGF(str(output / "input.mgf")) as reader:
        (spectrum,) = reader
    assert int(spectrum["params"]["charge"][0]) == 3
    assert spectrum["params"]["pepmass"][0] == 500.0
    assert "seq" not in spectrum["params"]
    assert spectrum["params"]["scans"] == "0"
    assert float(spectrum["params"]["rtinseconds"]) == 60.0
    np.testing.assert_array_equal(spectrum["m/z array"], [100.0, 200.0])
    np.testing.assert_array_equal(spectrum["intensity array"], [5.0, 10.0])
    for filename in ["input.hdf.availability.json", "input.mgf.availability.json"]:
        availability = json.loads((output / filename).read_text())
        assert availability["source_rows"] == [1]
        assert availability["unavailable_rows"] == [0]
        assert availability["source_spectra"] == 2
        assert availability["native_spectra"] == 1
    charges = pd.read_csv(output / "charges.csv")
    assert charges["charge_reference"].tolist() == [2, 2]
    assert charges["charge_observed"].tolist() == [0, 3]
    assert {name: rebuild_inputs[name].read_bytes() for name in sources_before} == sources_before


def test_rebuild_retains_full_reference_population_when_every_charge_is_unknown(rebuild_inputs):
    acquisition = rebuild_inputs["acquisition"]
    _write_mzml(acquisition, 0)
    acquisition.write_text(
        acquisition.read_text().replace('name="charge state" value="3"', 'name="charge state" value="0"')
    )

    records = rebuild(rebuild_inputs["config"], rebuild_inputs["output"])

    assert records == [
        {
            "benchmark": "example",
            "reference_spectrum_entries": 2,
            "native_spectrum_entries": 0,
            "unknown_charge_entries": 2,
            "charge_disagreements": 0,
        }
    ]
    output = rebuild_inputs["output"] / "example"
    with h5py.File(output / "reference.hdf", "r") as handle:
        precursors = handle["library/precursor_df"]
        assert precursors["spec_idx"][:].tolist() == [41, 52]
        assert precursors["sequence"].asstr()[:].tolist() == ["PEPTIDE", "PEPTIDE"]
        assert precursors["charge_reference"][:].tolist() == [2, 2]
        assert precursors["charge_observed"][:].tolist() == [0, 0]
    with h5py.File(output / "input.hdf", "r") as handle:
        for column in ["spec_idx", "charge", "charge_observed", "sequence", "nAA"]:
            assert handle[f"library/precursor_df/{column}"].shape == (0,)
        assert handle["library/fragment_df/mz"].shape == (0,)
        assert handle["library/fragment_df/intensity"].shape == (0,)
    assert (output / "input.mgf").read_bytes() == b""
    for filename in ["input.hdf.availability.json", "input.mgf.availability.json"]:
        availability = json.loads((output / filename).read_text())
        assert availability["source_rows"] == []
        assert availability["unavailable_rows"] == [0, 1]
        assert availability["source_spectra"] == 2
        assert availability["native_spectra"] == 0
    charges = pd.read_csv(output / "charges.csv")
    assert charges["charge_reference"].tolist() == [2, 2]
    assert charges["charge_observed"].tolist() == [0, 0]


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("multiple-precursors", "multiple precursor assignments"),
        ("multiple-selected-ions", "multiple selected ions"),
        ("fractional-charge", "charge must be an integer"),
    ],
)
def test_acquisition_charge_requires_one_unambiguous_integral_assignment(rebuild_inputs, problem, message):
    with mzml.MzML(str(rebuild_inputs["acquisition"]), use_index=False) as reader:
        spectrum = next(reader)
    precursors = spectrum["precursorList"]["precursor"]
    ions = precursors[0]["selectedIonList"]["selectedIon"]
    if problem == "multiple-precursors":
        precursors.append(deepcopy(precursors[0]))
    elif problem == "multiple-selected-ions":
        ions.append(deepcopy(ions[0]))
    else:
        ions[0]["charge state"] = 2.5

    with pytest.raises(AssertionError, match=message):
        _read_mzml_spectrum(spectrum, 0)


def test_rebuild_cli_resolves_paths_against_configuration_and_manifest(rebuild_inputs, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path.parent)
    result = CliRunner().invoke(
        app,
        [str(rebuild_inputs["config"]), "--output-dir", str(rebuild_inputs["output"])],
    )

    assert result.exit_code == 0, result.exception
    with h5py.File(rebuild_inputs["output"] / "example/input.hdf", "r") as handle:
        assert handle["library/precursor_df/charge"][:].tolist() == [3]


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


def test_rebuild_refuses_existing_outputs(rebuild_inputs):
    output = rebuild_inputs["output"] / "example"
    output.mkdir(parents=True)
    existing = output / "input.hdf"
    existing.write_bytes(b"existing model input")

    with pytest.raises((FileExistsError, ValueError, AssertionError)):
        rebuild(rebuild_inputs["config"], rebuild_inputs["output"])

    assert existing.read_bytes() == b"existing model input"


def test_rebuild_refuses_writes_inside_source_directory(rebuild_inputs):
    reference_before = rebuild_inputs["reference"].read_bytes()

    with pytest.raises((ValueError, AssertionError)):
        rebuild(rebuild_inputs["config"], rebuild_inputs["reference"].parent / "rebuilt")

    assert rebuild_inputs["reference"].read_bytes() == reference_before
    assert not (rebuild_inputs["reference"].parent / "rebuilt").exists()
