import csv
import hashlib
import json

import h5py
import numpy as np
import pytest

from alphanovo.utils.converters.modification_parser import ModificationParser
from alphanovo.utils.converters.speclib_to_mgf import format_sequence_with_mods
from experiments.benchmark import prepare_nine_species_references as projection
from experiments.benchmark.deleak import build_keep_manifest


def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


@pytest.fixture
def native_inputs(tmp_path):
    mgf = tmp_path / "original.mgf"
    labels = ["PEPTIDE", "-17.027INIQ+0.984LSDVLQK", "-17.027C+57.021PEPTIDE"]
    text = "\r\n"
    for index, label in enumerate(labels):
        text += (
            f"BEGIN IONS\r\nTITLE=Index={index},SourceFile=original\r\nSCANS={index}\r\n"
            f"PEPMASS={500.123456789 + index}\r\nCHARGE=2+\r\nRTINSECONDS={60 + index}\r\n"
            f"SEQ={label}\r\n100.123456789 100\r\n200.234567891 200\r\nEND IONS\r\n\r\n"
        )
    mgf.write_bytes(text.encode())
    hdf = tmp_path / "native.hdf"
    with h5py.File(hdf, "w") as handle:
        handle.attrs["source"] = "independently acquired"
        library = handle.create_group("library")
        library.create_dataset("calibration", data=np.float32(1.25)).attrs["unit"] = "ratio"
        group = library.create_group("precursor_df")
        group.attrs["source"] = "complete native population"
        columns = {
            "spec_idx": np.arange(3, dtype=np.int64),
            "source_spec_idx": np.asarray([929, 23, 851], dtype=np.int32),
            "charge": np.asarray([2, 2, 2], dtype=np.int8),
            "charge_observed": np.asarray([2, 2, 2], dtype=np.int16),
            "precursor_mz": np.asarray([500.123456789, 501.123456789, 502.123456789]),
            "precursor_mz_observed": np.asarray([500.123456789, 501.123456789, 502.123456789]),
            "rt": np.asarray([60, 61, 62], dtype=np.float64),
            "rt_norm": np.asarray([60, 61, 62], dtype=np.float64) / 62,
            "isolation_window_target_mz": [500.1, 501.1, 502.1],
            "isolation_window_lower_offset": np.asarray([0.7, 0.8, 0.9], dtype=np.float32),
            "isolation_window_upper_offset": np.asarray([1.0, 0.9, 0.8], dtype=np.float32),
            "flat_frag_start_idx": np.asarray([0, 2, 4], dtype=np.uint32),
            "flat_frag_stop_idx": np.asarray([2, 4, 6], dtype=np.uint32),
            "nAA": np.zeros(3, dtype=np.int64),
        }
        for name, values in columns.items():
            group.create_dataset(name, data=values).attrs["source_field"] = name
        for name in ("sequence", "mods", "mod_sites"):
            group.create_dataset(name, data=["", "", ""], dtype=h5py.string_dtype("utf-8"))
        fragments = library.create_group("fragment_df")
        fragments.create_dataset("mz", data=[100.123456789, 200.234567891] * 3, compression="gzip")
        fragments.create_dataset("intensity", data=np.asarray([100, 200] * 3, dtype=np.float32), compression="lzf")
        fragments.create_dataset("annotation", data=np.arange(6, dtype=np.int16)).attrs["kind"] = "raw metadata"
        for name in ("protein_df", "fragment_mz_df", "fragment_intensity_df"):
            library.create_group(name)
    receipt = hdf.with_suffix(".hdf.receipt.json")

    def refresh():
        receipt.write_text(
            json.dumps(
                {
                    "state": "complete_acquisition_only_native_input",
                    "species": "fixture",
                    "source_spectra": 3,
                    "hdf_spectra": 3,
                    "native_hdf_sha256": digest(hdf),
                    "source_reference_mgf_sha256": digest(mgf),
                }
            )
        )

    refresh()
    return hdf, mgf, refresh


def test_projection_retains_all_spectra_and_every_measurement(native_inputs, tmp_path):
    hdf, mgf, _refresh = native_inputs
    before = {path: path.read_bytes() for path in (hdf, mgf)}
    output = tmp_path / "references"

    report = projection.project_species("fixture", hdf, mgf, output)

    assert report["source_spectra"] == report["reference_spectra"] == 3
    assert report["strict_original_spectra"] == 2
    assert report["explicit_literal_delta_spectra"] == 1
    assert report["all_other_hdf_values_and_attributes_verified_exact"]
    for path, content in before.items():
        assert path.read_bytes() == content
    written_mgf = (output / "mgf/fixture.mgf").read_bytes()
    assert b"SEQ=-17.027C+57.021PEPTIDE\r\n" in written_mgf
    assert b"SEQ=[MassShift:-17.027000]-INIQ[" in written_mgf
    assert [line for line in written_mgf.splitlines(keepends=True) if not line.startswith(b"SEQ=")] == [
        line for line in before[mgf].splitlines(keepends=True) if not line.startswith(b"SEQ=")
    ]
    with (output / "audit/fixture.csv").open() as handle:
        audit = list(csv.DictReader(handle))
    assert [int(record["spec_idx"]) for record in audit] == [0, 1, 2]
    assert audit[1]["original_sequence"] == "-17.027INIQ+0.984LSDVLQK"
    assert audit[1]["sequence"] == "INIQLSDVLQK"
    assert audit[2]["scoring_sequence"] == "-17.027C+57.021PEPTIDE"
    with h5py.File(hdf, "r") as original, h5py.File(output / "hdf/fixture.hdf", "r") as copied:
        precursor = copied["library/precursor_df"]
        assert precursor["sequence"].asstr()[:].tolist() == ["PEPTIDE", "INIQLSDVLQK", "CPEPTIDE"]
        assert precursor["mod_sites"].asstr()[:].tolist() == ["", "0;4", "1;1"]
        assert precursor["mods"].asstr()[1] == "MassShift:-17.027000@Any_N-term;Deamidated@Q"
        assert precursor["nAA"][:].tolist() == [7, 11, 8]
        for name in ("charge_observed", "source_spec_idx", "rt_norm", "isolation_window_lower_offset"):
            np.testing.assert_array_equal(precursor[name][:], original["library/precursor_df/" + name][:])
        for name in original["library/fragment_df"]:
            np.testing.assert_array_equal(
                copied["library/fragment_df/" + name][:], original["library/fragment_df/" + name][:]
            )
        assert dict(copied.attrs) == dict(original.attrs)
        assert copied["library/calibration"][()] == original["library/calibration"][()]
    for name, info in report["outputs"].items():
        assert digest(output / ("audit/fixture.csv" if name == "audit" else f"{name}/fixture.{name}")) == info["sha256"]


def test_projected_references_feed_strict_full_population_manifest(native_inputs, tmp_path):
    hdf, mgf, _refresh = native_inputs
    output = tmp_path / "references"
    projection.project_species("fixture", hdf, mgf, output)

    manifest, metadata = build_keep_manifest(
        output / "mgf", output / "hdf", [], exclusion_loader=lambda _paths: {"PEPTLDE"}
    )

    assert metadata["accepted"] == metadata["total"] == 3
    assert manifest["hdf_spec_idx"].tolist() == [0, 1, 2]
    assert manifest["retained"].tolist() == [False, True, True]
    assert manifest["bare_sequence"].tolist() == ["PEPTLDE", "LNLQLSDVLQK", "CPEPTLDE"]


def test_strict_original_overlapping_modifications_are_never_reserialized(monkeypatch):
    def forbidden(*_args):
        raise AssertionError("already accepted chemistry must keep its source spelling")

    monkeypatch.setattr(projection, "format_sequence_with_mods", forbidden)

    scoring, sequence, mods, sites, count, policy = projection.project_label("-17.027C+57.021PEPTIDE")

    assert scoring == "-17.027C+57.021PEPTIDE"
    assert (sequence, sites, count, policy) == ("CPEPTIDE", "1;1", 8, "strict_original")
    assert mods == "Ammonia-loss@C^Any_N-term;Carbamidomethyl@C"


def test_literal_projection_preserves_composite_delta_and_exact_backbone():
    scoring, sequence, mods, sites, count, policy = projection.project_label("+43.006-17.027GIPEPTIDE")

    assert scoring == "[MassShift:+25.979000]-GIPEPTIDE"
    assert (sequence, mods, sites, count, policy) == (
        "GIPEPTIDE",
        "MassShift:+25.979000@Any_N-term",
        "0",
        9,
        "explicit_literal_delta",
    )
    assert ModificationParser.parse_modifications(scoring) == (sequence, [mods], [0], count)


@pytest.mark.parametrize("stereochemistry", ["1R,3S,5R", "1S,3S,5S"])
def test_projection_preserves_exported_nested_modification_names(stereochemistry):
    annotation = f"Pro->({stereochemistry})-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P"
    label = format_sequence_with_mods("IPAI", annotation, "2")

    scoring, sequence, mods, sites, count, policy = projection.project_label(label)

    assert (scoring, sequence, mods, sites, count, policy) == (
        label,
        "IPAI",
        annotation,
        "2",
        4,
        "strict_original",
    )
    for arbitrary in ("I[arbitrary[3.1.0]label]PAI", "[arbitrary[3.1.0]label]-IPAI", "IPAI-[arbitrary[3.1.0]label]"):
        assert projection._backbone(arbitrary) == "IPAI"


@pytest.mark.parametrize("label", ["IP[name[3.1.0]AI", "IP[name[3.1.0]]AI]"])
def test_projection_rejects_unbalanced_nested_modification_names(label):
    with pytest.raises(ValueError, match="unsupported original reference syntax"):
        projection.project_label(label)


def test_rejected_projection_cannot_normalize_away_isoleucine(monkeypatch):
    monkeypatch.setattr(
        projection, "parse_prediction", lambda _raw: ("PEPTLDE", ["MassShift:-17.027000@Any_N-term"], [0])
    )
    with pytest.raises(ValueError, match="original amino-acid backbone"):
        projection.project_label("-17.027PEPTIDE")


@pytest.mark.parametrize("changed", ["[MassShift:-17.000000]-PEPTIDE", "PEP[MassShift:-17.027000]TIDE"])
def test_literal_projection_rejects_changed_delta_or_site(monkeypatch, changed):
    monkeypatch.setattr(projection, "format_sequence_with_mods", lambda *_args: changed)
    with pytest.raises(ValueError, match="identity or position"):
        projection.project_label("-17.027PEPTIDE")


def test_unknown_charge_stays_in_the_full_reference_population(native_inputs, tmp_path):
    hdf, mgf, refresh = native_inputs
    with h5py.File(hdf, "r+") as handle:
        handle["library/precursor_df/charge"][1] = 0
        handle["library/precursor_df/charge_observed"][1] = 0
    mgf.write_bytes(mgf.read_bytes().replace(b"CHARGE=2+\r\nRTINSECONDS=61", b"CHARGE=0+\r\nRTINSECONDS=61"))
    refresh()
    output = tmp_path / "references"

    report = projection.project_species("fixture", hdf, mgf, output)

    assert report["reference_spectra"] == 3
    with h5py.File(output / "hdf/fixture.hdf", "r") as handle:
        assert handle["library/precursor_df/charge_observed"][:].tolist() == [2, 0, 2]
        assert handle["library/precursor_df/sequence"].asstr()[1] == "INIQLSDVLQK"


@pytest.mark.parametrize("changed_path", ["mgf", "hdf"])
def test_changed_native_inputs_fail_before_output(native_inputs, tmp_path, changed_path):
    hdf, mgf, _refresh = native_inputs
    path = mgf if changed_path == "mgf" else hdf
    with path.open("ab") as handle:
        handle.write(b"changed")
    output = tmp_path / "references"

    with pytest.raises(ValueError, match="immutable construction receipt"):
        projection.project_species("fixture", hdf, mgf, output)

    assert not output.exists()


@pytest.mark.parametrize("column", ["library/fragment_df/intensity", "library/precursor_df/isolation_window_target_mz"])
def test_copy_cannot_change_peaks_or_acquired_windows(native_inputs, tmp_path, monkeypatch, column):
    hdf, mgf, _refresh = native_inputs
    copy = projection.shutil.copyfile

    def corrupt_copy(source, destination):
        copy(source, destination)
        with h5py.File(destination, "r+") as handle:
            handle[column][0] += 1

    monkeypatch.setattr(projection.shutil, "copyfile", corrupt_copy)
    output = tmp_path / "references"
    with pytest.raises(ValueError, match="acquisition, peak or metadata value"):
        projection.project_species("fixture", hdf, mgf, output)
    assert not list(output.rglob("fixture.*"))


def test_existing_completed_reference_is_never_overwritten(native_inputs, tmp_path):
    hdf, mgf, _refresh = native_inputs
    output = tmp_path / "references"
    projection.project_species("fixture", hdf, mgf, output)
    before = (output / "hdf/fixture.hdf").read_bytes()

    with pytest.raises(FileExistsError, match="fresh species output"):
        projection.project_species("fixture", hdf, mgf, output)

    assert (output / "hdf/fixture.hdf").read_bytes() == before


def test_missing_reference_label_cannot_shrink_the_native_population(native_inputs, tmp_path):
    hdf, mgf, refresh = native_inputs
    mgf.write_bytes(b"BEGIN IONS".join(mgf.read_bytes().split(b"BEGIN IONS")[:3]))
    refresh()
    output = tmp_path / "references"

    with pytest.raises(ValueError, match="omits native source spectra"):
        projection.project_species("fixture", hdf, mgf, output)

    assert not list(output.rglob("fixture.*"))
