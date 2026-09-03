import h5py
import numpy as np
import pytest

from experiments.benchmark.registry import DatasetCell
from experiments.benchmark.score import hdf_keeps_all_spectra


def _write_hdf(path, n):
    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            "library/precursor_df/sequence",
            data=np.array([f"PEP{i}K".encode() for i in range(n)]),
        )


def _write_mgf(path, n):
    path.write_text("".join(f"BEGIN IONS\nTITLE=Index={i}\nSEQ=PEP{i}K\nEND IONS\n" for i in range(n)))


def _cell(hdf_dir, mgf_dir):
    return DatasetCell(
        key="c", species_set="s", hdf_dir=str(hdf_dir) if hdf_dir is not None else None, mgf_dir=str(mgf_dir)
    )


@pytest.fixture
def dirs(tmp_path):
    hdf_dir = tmp_path / "hdf"
    mgf_dir = tmp_path / "mgf"
    hdf_dir.mkdir()
    mgf_dir.mkdir()
    return hdf_dir, mgf_dir


def test_true_when_every_species_hdf_matches_mgf(dirs):
    """A cell whose HDF kept every spectrum must opt competitors into pyro-Glu parsing."""
    hdf_dir, mgf_dir = dirs
    for sp, n in [("Alpha", 30), ("Beta", 12)]:
        _write_hdf(hdf_dir / f"{sp}.hdf", n)
        _write_mgf(mgf_dir / f"{sp}.mgf", n)

    assert hdf_keeps_all_spectra(_cell(hdf_dir, mgf_dir)) is True


def test_false_when_any_species_hdf_is_short(dirs):
    """One species whose HDF dropped spectra forces the strict (drop) path for the cell."""
    hdf_dir, mgf_dir = dirs
    _write_hdf(hdf_dir / "Alpha.hdf", 30)
    _write_mgf(mgf_dir / "Alpha.mgf", 30)
    _write_hdf(hdf_dir / "Beta.hdf", 10)  # HDF dropped 2
    _write_mgf(mgf_dir / "Beta.mgf", 12)

    assert hdf_keeps_all_spectra(_cell(hdf_dir, mgf_dir)) is False


def test_false_when_hdf_dir_missing(dirs):
    """No HDF (preprocessing-pending cell) is treated as strict, the safe default."""
    _, mgf_dir = dirs
    _write_mgf(mgf_dir / "Alpha.mgf", 5)

    assert hdf_keeps_all_spectra(_cell(None, mgf_dir)) is False


def test_false_when_no_common_species(dirs):
    """Disjoint HDF/MGF species sets cannot be confirmed equal, so stay strict."""
    hdf_dir, mgf_dir = dirs
    _write_hdf(hdf_dir / "Alpha.hdf", 5)
    _write_mgf(mgf_dir / "Beta.mgf", 5)

    assert hdf_keeps_all_spectra(_cell(hdf_dir, mgf_dir)) is False
