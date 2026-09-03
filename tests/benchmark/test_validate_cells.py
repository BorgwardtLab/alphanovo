"""Tests for per-cell HDF/MGF correspondence guard."""

from pathlib import Path

import pytest

from experiments.benchmark.registry import DatasetCell
from experiments.benchmark.validate_cells import assert_aligned, check_cell


def _make_cell(
    tmp_path: Path, hdf_stems: list[str] | None, mgf_stems: list[str], mgf_ion_counts: dict[str, int]
) -> DatasetCell:
    """Build a DatasetCell backed by tiny temp dirs."""
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    for stem in mgf_stems:
        count = mgf_ion_counts.get(stem, 0)
        content = "".join(["BEGIN IONS\nEND IONS\n"] * count)
        (mgf_dir / f"{stem}.mgf").write_text(content)

    if hdf_stems is None:
        hdf_dir = None
    else:
        hdf_dir = tmp_path / "hdf"
        hdf_dir.mkdir()
        for stem in hdf_stems:
            (hdf_dir / f"{stem}.hdf").touch()

    return DatasetCell(key="test_cell", species_set="test", hdf_dir=hdf_dir, mgf_dir=mgf_dir)


def test_check_cell_matching_species(tmp_path):
    cell = _make_cell(
        tmp_path,
        hdf_stems=["human", "yeast"],
        mgf_stems=["human", "yeast"],
        mgf_ion_counts={"human": 3, "yeast": 5},
    )
    report = check_cell(cell)
    assert report["species_hdf"] == {"human", "yeast"}
    assert report["species_mgf"] == {"human", "yeast"}
    assert report["common"] == {"human", "yeast"}
    assert report["only_hdf"] == set()
    assert report["only_mgf"] == set()
    assert report["mgf_counts"] == {"human": 3, "yeast": 5}


def test_check_cell_mismatching_species(tmp_path):
    cell = _make_cell(
        tmp_path,
        hdf_stems=["human", "yeast"],
        mgf_stems=["human", "mouse"],
        mgf_ion_counts={"human": 2, "mouse": 4},
    )
    report = check_cell(cell)
    assert report["species_hdf"] == {"human", "yeast"}
    assert report["species_mgf"] == {"human", "mouse"}
    assert report["common"] == {"human"}
    assert report["only_hdf"] == {"yeast"}
    assert report["only_mgf"] == {"mouse"}
    assert report["mgf_counts"] == {"human": 2, "mouse": 4}


def test_check_cell_hdf_dir_none(tmp_path):
    cell = _make_cell(
        tmp_path,
        hdf_stems=None,
        mgf_stems=["human"],
        mgf_ion_counts={"human": 7},
    )
    report = check_cell(cell)
    assert report["species_hdf"] is None
    assert report["species_mgf"] == {"human"}
    assert report["common"] is None
    assert report["only_hdf"] is None
    assert report["only_mgf"] is None
    assert report["mgf_counts"] == {"human": 7}


def test_assert_aligned_passes_on_match(tmp_path):
    cell = _make_cell(
        tmp_path,
        hdf_stems=["human", "yeast"],
        mgf_stems=["human", "yeast"],
        mgf_ion_counts={"human": 1, "yeast": 1},
    )
    assert_aligned(cell)


def test_assert_aligned_raises_on_mismatch(tmp_path):
    cell = _make_cell(
        tmp_path,
        hdf_stems=["human", "yeast"],
        mgf_stems=["human", "mouse"],
        mgf_ion_counts={"human": 1, "mouse": 1},
    )
    with pytest.raises(ValueError, match="species mismatch"):
        assert_aligned(cell)


def test_assert_aligned_skips_none_hdf(tmp_path):
    cell = _make_cell(
        tmp_path,
        hdf_stems=None,
        mgf_stems=["human"],
        mgf_ion_counts={"human": 1},
    )
    # preprocessing-pending cell: no hdf_dir, assert_aligned must not raise
    assert_aligned(cell)


def test_mgf_spectrum_count_zero(tmp_path):
    cell = _make_cell(
        tmp_path,
        hdf_stems=["human"],
        mgf_stems=["human"],
        mgf_ion_counts={"human": 0},
    )
    report = check_cell(cell)
    assert report["mgf_counts"] == {"human": 0}
