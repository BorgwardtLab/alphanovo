"""MGF exclusions use peptide backbones independently of modification notation."""

from pathlib import Path

import pytest
from pyteomics import mgf

from scripts.preprocessing.filter_mgf import filter_mgf_file, get_sequence_from_params


@pytest.fixture(
    params=[
        "PEPM[UNIMOD:35]K",
        "PEPM[Oxidation]K",
        "PEPM[+15.995]K",
        "[UNIMOD:1]-PEPM[UNIMOD:35]K-[UNIMOD:2]",
        "PEPM[UNIMOD:35][+1.125]K",
        "PEPM+15.995K",
    ]
)
def labeled_mgf(tmp_path: Path, request: pytest.FixtureRequest) -> tuple[Path, str]:
    label = request.param
    path = tmp_path / "input.mgf"
    records = [
        {
            "params": {"title": str(index), "pepmass": 500.25, "charge": "2+", "seq": sequence},
            "m/z array": [100.5, 200.5],
            "intensity array": [10.0, 20.0],
        }
        for index, sequence in enumerate([label, "AA", "PEPM[UNIMOD:35"])
    ]
    mgf.write(records, str(path))
    return path, label


@pytest.mark.parametrize("exclude_modified", [False, True])
def test_filter_mgf_preserves_or_excludes_modified_spectra_by_backbone(
    labeled_mgf: tuple[Path, str], tmp_path: Path, *, exclude_modified: bool
):
    source, label = labeled_mgf
    output = tmp_path / "filtered.mgf"
    exclusions = {"PEPMK"} if exclude_modified else set()

    total, kept = filter_mgf_file(source, output, exclusions)

    assert (total, kept) == (3, 1 if exclude_modified else 2)
    spectra = list(mgf.read(str(output), use_index=False))
    assert [spectrum["params"]["seq"] for spectrum in spectra] == (["AA"] if exclude_modified else [label, "AA"])
    for spectrum in spectra:
        assert spectrum["m/z array"].tolist() == [100.5, 200.5]
        assert spectrum["intensity array"].tolist() == [10.0, 20.0]


@pytest.mark.parametrize("params", [{}, {"seq": ""}, {"seq": " "}, {"seq": "PEPM[UNIMOD:35"}])
def test_missing_or_invalid_peptide_label_has_no_backbone(params: dict):
    assert get_sequence_from_params(params) is None
