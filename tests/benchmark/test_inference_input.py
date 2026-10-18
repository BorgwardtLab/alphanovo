import json
from pathlib import Path

import pytest

from experiments.benchmark.inference_input import stage_mgf


@pytest.fixture
def labelled_spectrum() -> str:
    return (
        "BEGIN IONS\nTITLE=Index=4\nSCANS=4\nPEPMASS=500.23456789\n"
        "CHARGE=2+\nRTINSECONDS=12.5\nSEQ=Q-17.027PEPTIDE\n"
        "PROTEIN=search_hit\nSCORE=123\n100.123456789 42.0\nEND IONS\n"
    )


def test_model_input_is_invariant_to_reference_labels(tmp_path: Path, labelled_spectrum: str) -> None:
    reference = tmp_path / "reference.mgf"
    target = tmp_path / "input.mgf"
    reference.write_text(labelled_spectrum)
    stage_mgf(reference, target)
    original = target.read_bytes()
    reference.write_text(labelled_spectrum.replace("Q-17.027PEPTIDE", "DIFFERENT").replace("SCORE=123", "SCORE=-9"))
    stage_mgf(reference, target)

    assert target.read_bytes() == original
    assert b"SEQ=" not in original
    assert b"PROTEIN=" not in original
    assert b"SCORE=" not in original
    assert b"PEPMASS=500.23456789\nCHARGE=2+" in original
    assert b"TITLE=Index=4\nSCANS=4" in original
    assert b"100.123456789 42.0" in original


def test_staging_keeps_order_and_refreshes_changed_spectra(tmp_path: Path, labelled_spectrum: str) -> None:
    reference = tmp_path / "reference.mgf"
    target = tmp_path / "inputs" / "native.mgf"
    reference.write_text(labelled_spectrum * 2)
    stage_mgf(reference, target)
    assert target.read_text().count("BEGIN IONS") == 2
    reference.write_text(labelled_spectrum.replace("PEPMASS=500.23456789", "PEPMASS=600.4"))
    stage_mgf(reference, target)
    assert target.read_text().count("BEGIN IONS") == 1
    assert "PEPMASS=600.4" in target.read_text()
    assert not list(target.parent.glob(".*.mgf.*"))


def test_staging_cannot_overwrite_reference(tmp_path: Path, labelled_spectrum: str) -> None:
    reference = tmp_path / "reference.mgf"
    reference.write_text(labelled_spectrum)
    with pytest.raises(ValueError, match="different paths"):
        stage_mgf(reference, reference)
    assert reference.read_text() == labelled_spectrum


def test_unknown_charge_is_common_unavailable_without_losing_reference_rows(tmp_path: Path, labelled_spectrum: str):
    reference, target = tmp_path / "full.mgf", tmp_path / "native.mgf"
    known_last = labelled_spectrum.replace("Index=4", "Index=12").replace("SCANS=4", "SCANS=12")
    reference.write_text(labelled_spectrum + labelled_spectrum.replace("CHARGE=2+", "CHARGE=0+") + known_last)
    before = reference.read_bytes()
    stage_mgf(reference, target)
    native = target.read_text()
    assert native.count("BEGIN IONS") == 2
    assert "TITLE=Index=0\nSCANS=0" in native
    assert "TITLE=Index=1\nSCANS=1" in native
    assert "CHARGE=0+" not in native
    assert "SEQ=" not in native
    assert reference.read_bytes() == before
    receipt = json.loads(target.with_suffix(".mgf.availability.json").read_text())
    assert receipt["source_spectra"] == 3
    assert receipt["source_rows"] == [0, 2]
    assert receipt["unavailable_rows"] == [1]


@pytest.mark.parametrize("unavailable_prefix", [1, 2])
def test_leading_unavailable_spectra_do_not_leave_a_blank_first_native_line(
    tmp_path: Path, labelled_spectrum: str, unavailable_prefix: int
):
    reference, target = tmp_path / "full.mgf", tmp_path / "native.mgf"
    unavailable = labelled_spectrum.replace("CHARGE=2+", "CHARGE=0+") + "\n\n"
    reference.write_text(unavailable * unavailable_prefix + labelled_spectrum + "\n" + labelled_spectrum)
    before = reference.read_bytes()

    stage_mgf(reference, target)

    with target.open() as native:
        assert next(native) == "BEGIN IONS\n"
    payload = target.read_text()
    assert payload.count("BEGIN IONS") == 2
    assert "TITLE=Index=0\nSCANS=0" in payload
    assert "TITLE=Index=1\nSCANS=1" in payload
    assert "END IONS\n\nBEGIN IONS" in payload
    assert payload.count("PEPMASS=500.23456789\nCHARGE=2+") == 2
    assert payload.count("100.123456789 42.0\n") == 2
    assert "CHARGE=0+" not in payload
    assert "SEQ=" not in payload
    assert reference.read_bytes() == before
    receipt = json.loads(target.with_suffix(".mgf.availability.json").read_text())
    assert receipt["source_spectra"] == unavailable_prefix + 2
    assert receipt["native_spectra"] == 2
    assert receipt["source_rows"] == [unavailable_prefix, unavailable_prefix + 1]
    assert receipt["unavailable_rows"] == list(range(unavailable_prefix))


def test_known_only_staging_preserves_spectrum_separators(tmp_path: Path, labelled_spectrum: str):
    reference, target = tmp_path / "full.mgf", tmp_path / "native.mgf"
    acquisition = "".join(
        line
        for line in labelled_spectrum.splitlines(keepends=True)
        if not line.startswith(("SEQ=", "PROTEIN=", "SCORE="))
    )
    payload = acquisition + "\n\n" + acquisition + "\n"
    reference.write_text(payload)

    stage_mgf(reference, target)

    assert target.read_text() == payload
    assert reference.read_text() == payload
