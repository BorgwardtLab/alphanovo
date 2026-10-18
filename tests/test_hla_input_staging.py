import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from experiments.immunopeptidomics.shared import hdf_to_mgf, input_evidence


@pytest.fixture
def hdf_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    source = tmp_path / "run.hdf"
    source.write_bytes(b"source-v1")
    gt = tmp_path / "gt.parquet"
    pd.DataFrame({"rawbase": ["run", "run"], "scan": [1, 2], "peptide_unmod": ["AAAA", "CCCC"]}).to_parquet(gt)
    library = SimpleNamespace(
        load_hdf=lambda path: None,
        precursor_df=pd.DataFrame(
            {
                "spec_idx": [1, 2],
                "precursor_mz": [400.0, 500.0],
                "precursor_mz_observed": [400.2, 500.3],
                "charge": [2, 2],
                "charge_observed": [3, 4],
                "rt": [12.5, 13.0],
                "flat_frag_start_idx": [0, 1],
                "flat_frag_stop_idx": [1, 2],
            }
        ),
        _fragment_df=pd.DataFrame({"mz": [100.0, 200.0], "intensity": [10.0, 20.0]}),
    )
    monkeypatch.setattr(hdf_to_mgf, "SpecLibFlat", lambda: library)
    return source, gt


@pytest.mark.parametrize("change", ["selection", "output"])
def test_conversion_reuse_requires_matching_spectrum_selection(
    hdf_source: tuple[Path, Path],
    tmp_path: Path,
    change: str,
) -> None:
    source, gt = hdf_source
    output = tmp_path / "run.mgf"
    keep = {1, 2}
    assert hdf_to_mgf.export(str(source), str(output), keep, gt_parquet=str(gt)) == 2
    assert input_evidence.mgf_scans(output) == [1, 2]
    assert hdf_to_mgf.export(str(source), str(output), keep, gt_parquet=str(gt)) == 2
    if change == "selection":
        keep = {1}
    else:
        output.write_text(output.read_text().replace("SCANS=2", "SCANS=3"))
    before = output.read_bytes()
    with pytest.raises(ValueError, match="incomplete or mismatched conversion"):
        hdf_to_mgf.export(str(source), str(output), keep, gt_parquet=str(gt))
    assert output.read_bytes() == before
    assert hdf_to_mgf.export(str(source), str(output), keep, gt_parquet=str(gt), refresh=True) == len(keep)
    assert set(input_evidence.mgf_scans(output)) == keep


def test_export_rejects_unavailable_labelled_spectra_before_writing(
    hdf_source: tuple[Path, Path], tmp_path: Path
) -> None:
    source, gt = hdf_source
    output = tmp_path / "incomplete.mgf"
    with pytest.raises(ValueError, match="lacks 1 requested labelled spectra"):
        hdf_to_mgf.export(str(source), str(output), {1, 2, 3}, gt_parquet=str(gt))
    assert not output.exists()


def test_incomplete_existing_mgf_is_not_reused(hdf_source: tuple[Path, Path], tmp_path: Path) -> None:
    source, gt = hdf_source
    output = tmp_path / "old.mgf"
    output.write_text("BEGIN IONS\nSCANS=1\nEND IONS\n")
    with pytest.raises(ValueError, match="incomplete or mismatched conversion"):
        hdf_to_mgf.export(str(source), str(output), {1, 2}, gt_parquet=str(gt))


def test_hla_export_uses_observed_masses_without_reference_labels(
    hdf_source: tuple[Path, Path], tmp_path: Path
) -> None:
    source, gt = hdf_source
    output = tmp_path / "input.mgf"
    hdf_to_mgf.export(str(source), str(output), {1, 2}, gt_parquet=str(gt))
    content = output.read_text()
    assert "PEPMASS=400.2" in content
    assert "PEPMASS=500.3" in content
    assert "PEPMASS=400.0" not in content
    assert "CHARGE=3+" in content
    assert "CHARGE=4+" in content
    assert "CHARGE=2+" not in content
    assert "RTINSECONDS=750.0" in content
    assert "RTINSECONDS=780.0" in content
    assert "SEQ=" not in content
    assert content.count("BEGIN IONS") == 2


def test_hla_export_refuses_legacy_mass_conversion(hdf_source: tuple[Path, Path], tmp_path: Path) -> None:
    source, gt = hdf_source
    output = tmp_path / "input.mgf"
    hdf_to_mgf.export(str(source), str(output), {1, 2}, gt_parquet=str(gt))
    marker = output.with_suffix(".mgf.conversion.json")
    record = json.loads(marker.read_text())
    del record["identity"]["precursor_mz_column"]
    marker.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="refresh"):
        hdf_to_mgf.export(str(source), str(output), {1, 2}, gt_parquet=str(gt))
