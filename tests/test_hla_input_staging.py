from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from experiments.immunopeptidomics.shared import hdf_to_mgf, input_evidence


@pytest.fixture
def hdf_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    from alphabase.spectral_library import flat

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
                "charge": [2, 2],
                "flat_frag_start_idx": [0, 1],
                "flat_frag_stop_idx": [1, 2],
            }
        ),
        _fragment_df=pd.DataFrame({"mz": [100.0, 200.0], "intensity": [10.0, 20.0]}),
    )
    monkeypatch.setattr(flat, "SpecLibFlat", lambda: library)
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
