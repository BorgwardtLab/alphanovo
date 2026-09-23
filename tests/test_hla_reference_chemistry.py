"""PXD006939 reference labels must never erase unresolved HDF chemistry."""

from pathlib import Path

import h5py
import pytest

from experiments.immunopeptidomics.shared.PXD006939 import build_gt


def _write_hdf(path: Path, mods: str | None, sites: str = "2") -> None:
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=["AM"], dtype=h5py.string_dtype())
        precursor.create_dataset("spec_idx", data=[4])
        if mods is not None:
            precursor.create_dataset("mods", data=[mods], dtype=h5py.string_dtype())
            precursor.create_dataset("mod_sites", data=[sites], dtype=h5py.string_dtype())


def test_pxd_read_run_retains_source_chemistry_and_scan_offset(tmp_path: Path):
    path = tmp_path / "source.hdf"
    _write_hdf(path, "Oxidation@M")

    frame = build_gt.read_run(path)

    assert frame[["scan", "sequence", "mods", "mod_sites", "peptide_unmod", "nAA"]].to_dict("records") == [
        {"scan": 5, "sequence": "AM", "mods": "Oxidation@M", "mod_sites": "2", "peptide_unmod": "AM", "nAA": 2}
    ]


@pytest.mark.parametrize(
    ("mods", "sites"),
    [(None, ""), ("Oxidation@M", "1"), ("Oxidation@M", ""), ("UnknownModification@M", "2")],
)
def test_pxd_read_run_rejects_absent_or_unresolved_chemistry(tmp_path: Path, mods: str | None, sites: str):
    path = tmp_path / "source.hdf"
    _write_hdf(path, mods, sites)

    with pytest.raises(ValueError):
        build_gt.read_run(path)
