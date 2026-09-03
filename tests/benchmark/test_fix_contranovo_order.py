"""Tests for the ContraNovo prediction-reorder fix."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.fix_contranovo_order import reorder_index_csv, reorder_scan_csv


def test_reorder_index_restores_mgf_order(tmp_path):
    """A lexicographically-written dense Index=N file sorts back to numeric order."""
    csv = tmp_path / "Sp.csv"
    pd.DataFrame(
        {
            "spectrum_id": [f"Index={i},SourceFile=Sp" for i in (0, 2, 3, 1)],
            "prediction": ["row0", "row2", "row3", "row1"],
        }
    ).to_csv(csv, index=False)
    assert reorder_index_csv(csv) == 4
    assert pd.read_csv(csv)["prediction"].tolist() == ["row0", "row1", "row2", "row3"]


def test_reorder_index_non_dense_raises(tmp_path):
    csv = tmp_path / "Sp.csv"
    pd.DataFrame(
        {"spectrum_id": [f"Index={i},SourceFile=Sp" for i in (0, 1, 10, 2)], "prediction": list("abcd")}
    ).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="dense"):
        reorder_index_csv(csv)


def _mgf(path, specs):
    """specs: list of (scan, pepmass, charge, seq) in file order."""
    blocks = [
        f"BEGIN IONS\nTITLE=x scan={s}\nSCANS={s}\nPEPMASS={mz}\nCHARGE={z}+\nSEQ={seq}\n100.0 1.0\nEND IONS\n"
        for s, mz, z, seq in specs
    ]
    path.write_text("".join(blocks))


def test_reorder_scan_matches_by_composite_key(tmp_path):
    """scan=N cells reorder to MGF order via (scan, charge, float32 mz), colliding scans and all."""
    mgf = tmp_path / "Sp.mgf"
    # Two spectra share scan=10 but differ in precursor mz -> the composite key still separates them.
    _mgf(mgf, [(10, 500.10, 2, "PEPTIDER"), (10, 700.20, 3, "SAMPLERK"), (11, 400.05, 2, "AAAAAAAK")])
    csv = tmp_path / "Sp.csv"
    # CSV in scrambled (lexicographic-ish) order; predictions tagged to their true spectrum.
    pd.DataFrame(
        {
            "spectrum_id": ["c scan=11", "c scan=10", "c scan=10"],
            "prediction": ["for11", "for10a", "for10b"],
            "charge": [2, 3, 2],
            "precursor_mz": [np.float32(400.05), np.float32(700.20), np.float32(500.10)],
        }
    ).to_csv(csv, index=False)
    n, nonbenign = reorder_scan_csv(csv, mgf, require_clean=True)
    assert n == 3
    assert nonbenign == 0
    # MGF order: (10,500.10)->for10b, (10,700.20)->for10a, (11,400.05)->for11
    assert pd.read_csv(csv)["prediction"].tolist() == ["for10b", "for10a", "for11"]


def test_reorder_scan_flags_different_peptide_collision(tmp_path):
    """Two distinct peptides sharing scan+charge+mz are a non-benign collision."""
    mgf = tmp_path / "Sp.mgf"
    _mgf(mgf, [(5, 510.25, 2, "EIDTGSELR"), (5, 510.25, 2, "TLENGSPSSK")])
    csv = tmp_path / "Sp.csv"
    pd.DataFrame(
        {
            "spectrum_id": ["c scan=5", "c scan=5"],
            "prediction": ["p1", "p2"],
            "charge": [2, 2],
            "precursor_mz": [np.float32(510.25), np.float32(510.25)],
        }
    ).to_csv(csv, index=False)
    # require_clean=True must refuse (order can't be resolved from headers)
    with pytest.raises(ValueError, match="re-inference"):
        reorder_scan_csv(csv, mgf, require_clean=True)
    # require_clean=False still writes a full permutation and reports the collision.
    n, nonbenign = reorder_scan_csv(csv, mgf, require_clean=False)
    assert n == 2
    assert nonbenign == 2


def test_reorder_scan_raises_on_keyset_mismatch(tmp_path):
    """A real mis-count (keys differ) fails loudly rather than mis-aligning."""
    mgf = tmp_path / "Sp.mgf"
    _mgf(mgf, [(1, 100.0, 2, "AK"), (2, 200.0, 2, "BK")])
    csv = tmp_path / "Sp.csv"
    pd.DataFrame(
        {
            "spectrum_id": ["c scan=1", "c scan=9"],
            "prediction": ["a", "b"],
            "charge": [2, 2],
            "precursor_mz": [np.float32(100.0), np.float32(999.0)],
        }
    ).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="multisets differ"):
        reorder_scan_csv(csv, mgf, require_clean=False)
