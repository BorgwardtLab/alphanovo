"""Preparation joins acquisition identities without changing the release population."""

import base64
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from alphabase.spectral_library.flat import SpecLibFlat
from typer.testing import CliRunner

from experiments.benchmark import prepare_nine_species as preparation
from experiments.benchmark.evaluation import align_predictions, load_references
from experiments.benchmark.scoring import HEADLINE_METRICS, score_predictions, summarize_scores


def _mzml(spectra):
    entries = []
    for index, spectrum in enumerate(spectra):
        arrays = []
        for field, accession, name in (
            ("mzs", "MS:1000514", "m/z array"),
            ("intensities", "MS:1000515", "intensity array"),
        ):
            binary = base64.b64encode(np.array(spectrum[field], dtype="<f8").tobytes()).decode()
            arrays.append(
                f'<binaryDataArray encodedLength="{len(binary)}">'
                f'<cvParam accession="{accession}" name="{name}" cvRef="MS"/>'
                '<cvParam accession="MS:1000523" name="64-bit float" cvRef="MS"/>'
                '<cvParam accession="MS:1000576" name="no compression" cvRef="MS"/>'
                f"<binary>{binary}</binary></binaryDataArray>"
            )
        selected_ion_mz = (
            f'<cvParam accession="MS:1000744" name="selected ion m/z" value="{spectrum["mz"]}" cvRef="MS"/>'
            if spectrum.get("include_selected_ion_mz", True)
            else ""
        )
        charge = (
            f'<cvParam accession="MS:1000041" name="charge state" value="{spectrum["charge"]}" cvRef="MS"/>'
            if spectrum["charge"]
            else ""
        )
        entries.append(
            f'<spectrum index="{index}" id="controllerType=0 controllerNumber=1 scan={spectrum["scan"]}" defaultArrayLength="2">'
            '<cvParam accession="MS:1000511" name="ms level" value="2" cvRef="MS"/>'
            '<scanList count="1"><scan>'
            f'<cvParam accession="MS:1000016" name="scan start time" value="{spectrum["rt"] / 60}" '
            'unitName="minute" unitAccession="UO:0000031" unitCvRef="UO" cvRef="MS"/>'
            '</scan></scanList><precursorList count="1"><precursor><isolationWindow>'
            f'<cvParam accession="MS:1000827" name="isolation window target m/z" value="{spectrum["mz"]}" cvRef="MS"/>'
            '<cvParam accession="MS:1000828" name="isolation window lower offset" value="0.7" cvRef="MS"/>'
            '<cvParam accession="MS:1000829" name="isolation window upper offset" value="0.8" cvRef="MS"/>'
            '</isolationWindow><selectedIonList count="1"><selectedIon>'
            f"{selected_ion_mz}{charge}</selectedIon></selectedIonList></precursor></precursorList>"
            f'<binaryDataArrayList count="2">{"".join(arrays)}</binaryDataArrayList></spectrum>'
        )
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><run id="test">'
        f'<spectrumList count="{len(entries)}">{"".join(entries)}</spectrumList></run></mzML>'
    )


@pytest.fixture
def preparation_inputs(tmp_path, monkeypatch):
    records = [
        {"raw": "a.raw", "scan": 7, "charge": 2, "mz": 500.25, "rt": 100.0, "label": "-17.027C+57.021HEGGQSYK"},
        {"raw": "a.raw", "scan": 8, "charge": 0, "mz": 600.5, "rt": 110.0, "label": "PEPTIDE"},
        {"raw": "b.raw", "scan": 7, "charge": 3, "mz": 700.75, "rt": 120.0, "label": "M[Oxidation]PEP"},
        {"raw": "b.raw", "scan": 8, "charge": 2, "mz": 800.25, "rt": 130.0, "label": "ACD"},
    ]
    source = tmp_path / "release.mgf"
    source.write_text(
        "".join(
            f"BEGIN IONS\nTITLE=scan={record['scan']}\nSCANS={record['scan']}\n"
            f"PEPMASS={record['mz']}\nCHARGE={record['charge']}+\nRTINSECONDS={record['rt']}\n"
            f"SEQ={record['label']}\n{100 + index}.1234567 10.123456789\n200.7654321 20.5\nEND IONS\n"
            for index, record in enumerate(records)
        )
    )
    mapping = pd.DataFrame(
        [
            {
                "species": "Mouse",
                "mgf_row": index,
                "project": "PXD-test",
                "raw_name": record["raw"],
                "scan": record["scan"],
                "charge": record["charge"],
                "precursor_mz": record["mz"],
                "retention_time": record["rt"],
            }
            for index, record in enumerate(records)
        ]
    )
    mapping.to_csv(tmp_path / "source_map.csv", index=False)
    for name in ("a.raw", "b.raw"):
        (tmp_path / name).write_bytes(b"native boundary fixture")
    config = {
        "dataset": "nine_species",
        "source_map": "source_map.csv",
        "output_dir": "prepared",
        "producer": {"command": ["fake-thermo"], "version": "1.3.4"},
        "species": {"mus_musculus": {"source_species": "Mouse", "mgf": "release.mgf"}},
        "raw_files": [{"project": "PXD-test", "raw_name": name, "path": name} for name in ("a.raw", "b.raw")],
    }
    config_path = tmp_path / "prepare.yaml"
    config_path.write_text(yaml.safe_dump(config))
    acquired = {
        name: [
            {**record, "mzs": [100.12345672 + index, 200.76543212], "intensities": [10.123456789, 20.5]}
            for index, record in enumerate(records)
            if record["raw"] == name
        ]
        for name in ("a.raw", "b.raw")
    }
    original_run = subprocess.run

    def run_producer(command, **kwargs):
        if command[0] != "fake-thermo":
            return original_run(command, **kwargs)
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command, 0, "ThermoRawFileParser 1.3.4\n", "")
        fields = dict(argument.split("=", 1) for argument in command[1:])
        Path(fields["-b"]).write_text(_mzml(acquired[Path(fields["-i"]).name]))
        return subprocess.CompletedProcess(command, 0, "Converted RAW\n", "")

    monkeypatch.setattr(preparation.subprocess, "run", run_producer)
    return config_path, source, mapping, acquired


@pytest.mark.parametrize("charge_missing", [False, True])
def test_prepare_preserves_full_references_peaks_and_acquisition_identity(preparation_inputs, charge_missing):
    config, source, _mapping, acquired = preparation_inputs
    if charge_missing:
        source.write_text(source.read_text().replace("CHARGE=0+\n", ""))
    acquired["a.raw"][0]["mzs"] = [11.0, 12.0]
    acquired["a.raw"][0]["intensities"] = [1.0, 2.0]
    original = source.read_bytes()
    summary = preparation.prepare_nine_species(config)
    assert summary["species"]["mus_musculus"] == {
        "reference_spectra": 4,
        "reference_psms": 4,
        "inference_psms": 3,
        "unavailable_charge_psms": 1,
    }
    assert source.read_bytes() == original
    output = config.parent / "prepared"
    mapping = pd.read_parquet(output / "input_mapping.parquet")
    assert all(Path(path).is_file() for path in mapping.native_path)
    references = load_references(yaml.safe_load((output / "references.yaml").read_text())["references"], parent=output)
    assert len(references) == 4
    assert references[["source_file", "source_spectrum_id"]].drop_duplicates().shape[0] == 4
    assert references["source_file"].tolist() == ["a.raw", "a.raw", "b.raw", "b.raw"]
    assert references["source_spectrum_id"].tolist() == ["7", "8", "7", "8"]
    assert references["backbone_id"].tolist() == ["CHEGGQSYK", "PEPTLDE", "MPEP", "ACD"]
    assert all(len(row.target_masses) == len(row.backbone_id) for row in references.itertuples())
    directory = output / "mus_musculus"
    assert not (directory / "spectrum_map.csv").exists()
    reference = SpecLibFlat()
    reference.load_hdf(str(directory / "mus_musculus.hdf"))
    assert reference.precursor_df["mod_sites"].tolist() == ["1;1", "", "1", ""]
    assert reference.precursor_df["precursor_mz"].tolist() == [500.25, 600.5, 700.75, 800.25]
    np.testing.assert_equal(reference.precursor_df["charge"].to_numpy(), [2, np.nan if charge_missing else 0, 3, 2])
    assert reference.precursor_df["nAA"].gt(0).all()
    assert reference.precursor_df["isolation_window_lower_offset"].eq(0.7).all()
    np.testing.assert_array_equal(
        reference.fragment_df["mz"],
        [100.1234567, 200.7654321, 101.1234567, 200.7654321, 102.1234567, 200.7654321, 103.1234567, 200.7654321],
    )


@pytest.mark.parametrize("error", ["missing-scan", "precursor", "charge", "source-map", "producer"])
def test_preparation_fails_without_installing_partial_inputs(preparation_inputs, error):
    config, source, mapping, acquired = preparation_inputs
    if error == "missing-scan":
        acquired["a.raw"].pop()
    elif error == "precursor":
        acquired["a.raw"][0]["mz"] += 0.1
    elif error == "charge":
        acquired["a.raw"][0]["charge"] = 3
    elif error == "source-map":
        mapping.loc[1, "scan"] = mapping.loc[0, "scan"]
        mapping.to_csv(config.parent / "source_map.csv", index=False)
    else:
        settings = yaml.safe_load(config.read_text())
        settings["producer"]["version"] = "1.4.0"
        config.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError):
        preparation.prepare_nine_species(config)
    assert not (config.parent / "prepared").exists()


def test_preparation_rejects_missing_selected_ion_mz_with_matching_isolation_target(preparation_inputs):
    config, _source, mapping, acquired = preparation_inputs
    scan = acquired["a.raw"][0]
    assert scan["mz"] == mapping.loc[0, "precursor_mz"]
    scan["include_selected_ion_mz"] = False
    with pytest.raises(ValueError, match="selected scan 7 lacks the release producer's selected-ion m/z"):
        preparation.prepare_nine_species(config)
    assert not (config.parent / "prepared").exists()


@pytest.mark.parametrize("label", [None, "", "   ", "PEPXIDE", "M[Unknown]PEPTIDE"])
def test_preparation_rejects_unusable_reference_labels_before_conversion(preparation_inputs, label, monkeypatch):
    config, source, _mapping, _acquired = preparation_inputs
    replacement = "" if label is None else f"SEQ={label}\n"
    source.write_text(source.read_text().replace("SEQ=PEPTIDE\n", replacement))

    def convert(*args, **kwargs):
        raise AssertionError("reference labels must be validated before conversion")

    monkeypatch.setattr(preparation.MGFParser, "process_single_file", convert)
    with pytest.raises(ValueError, match="spectrum 1"):
        preparation.prepare_nine_species(config)
    assert not (config.parent / "prepared").exists()


@pytest.mark.parametrize("damage", ["changed-peak", "missing-peak"])
def test_conversion_validation_rejects_altered_release_peaks(preparation_inputs, damage):
    config, _source, _mapping, _acquired = preparation_inputs
    preparation.prepare_nine_species(config)
    path = config.parent / "prepared/mus_musculus/mus_musculus.hdf"
    original, altered = SpecLibFlat(), SpecLibFlat()
    original.load_hdf(str(path))
    altered.load_hdf(str(path))
    if damage == "changed-peak":
        altered._fragment_df.loc[0, "mz"] += 1.0
    else:
        altered._precursor_df.loc[0, "flat_frag_stop_idx"] -= 1
    with pytest.raises(ValueError, match="conversion changes released peaks"):
        preparation._validate_conversion(original, altered, np.arange(4))


@pytest.fixture
def prepared_inputs(preparation_inputs):
    config, *_ = preparation_inputs
    preparation.prepare_nine_species(config)
    return config.parent / "prepared"


@pytest.mark.parametrize("predicted", [[2, 0], []])
def test_preparation_formatting_scoring_retains_explicit_alignment_and_full_recall(
    prepared_inputs, tmp_path, predicted
):
    references = load_references(
        yaml.safe_load((prepared_inputs / "references.yaml").read_text())["references"], parent=prepared_inputs
    )
    native = references.iloc[predicted][["dataset", "species", "input_file", "input_entry_id", "target_masses"]].rename(
        columns={"target_masses": "pred_masses"}
    )
    path = tmp_path / "predictions.parquet"
    native.to_parquet(path, index=False)
    scored = score_predictions(align_predictions(path, references), "Casanovo")
    assert scored["source_spectrum_id"].tolist() == references["source_spectrum_id"].tolist()
    assert scored["is_correct"].tolist() == [bool(predicted), False, bool(predicted), False]
    metrics = summarize_scores(scored).set_index("metric")["value"]
    assert metrics[HEADLINE_METRICS["pep_recall"]] == len(predicted) / 4
    assert metrics[HEADLINE_METRICS["pep_precision"]] == 1.0


def test_preparation_cli_and_existing_output_protection(preparation_inputs, monkeypatch):
    config, _source, _mapping, _acquired = preparation_inputs
    monkeypatch.setattr(preparation, "configure_logging", lambda *_args: None)
    result = CliRunner().invoke(preparation.app, [str(config)])
    assert result.exit_code == 0, result.exception
    reference = config.parent / "prepared/references.yaml"
    original = reference.read_bytes()
    with pytest.raises(FileExistsError):
        preparation.prepare_nine_species(config)
    assert reference.read_bytes() == original
