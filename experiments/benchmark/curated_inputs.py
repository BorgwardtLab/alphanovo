"""Validate curated acquisition-only inputs without modifying spectra."""

from pathlib import Path

import h5py
import numpy as np
import typer

from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

app = typer.Typer(add_completion=False)


def validate_hdf(path: Path, *, precursor_match_mode: str = "ppm") -> None:
    """Require label-free spectra with measured precursors for AlphaNovo inference.

    Parameters
    ----------
    path : Path
        Curated native HDF prepared by the baseline repository.
    precursor_match_mode : str
        Explicit ``window`` or ``ppm`` decoding condition.
    """
    if precursor_match_mode not in {"ppm", "window"}:
        raise ValueError(f"unknown precursor match mode: {precursor_match_mode!r}")
    with h5py.File(path, "r") as handle:
        group = handle["library/precursor_df"]
        required = {
            "precursor_mz",
            "precursor_mz_observed",
            "charge",
            "charge_observed",
            "sequence",
            "mods",
            "mod_sites",
            "nAA",
            "spec_idx",
            "rt",
            "rt_norm",
            "flat_frag_start_idx",
            "flat_frag_stop_idx",
        }
        if missing := required - group.keys():
            raise ValueError(f"{path}: missing curated input fields {sorted(missing)}")
        mz = group["precursor_mz_observed"][:]
        charge = group["charge_observed"][:]
        if mz.ndim != 1 or not mz.size or any(group[name].shape != mz.shape for name in required):
            raise ValueError(f"{path}: curated precursor columns must have equal nonempty shapes")
        if not np.all(np.isfinite(mz) & (mz > 0)):
            raise ValueError(f"{path}: invalid observed precursor m/z")
        if not np.all(np.isfinite(charge) & (charge > 0) & (charge == np.floor(charge))):
            raise ValueError(f"{path}: invalid observed precursor charge")
        if not np.array_equal(group["precursor_mz"][:], mz):
            raise ValueError(f"{path}: model precursor m/z differs from acquisition m/z")
        if not np.array_equal(group["charge"][:], charge):
            raise ValueError(f"{path}: model charge differs from acquisition charge")
        _validate_reference_absence(group)
        _validate_spectra(group)
        if precursor_match_mode == "window":
            _validate_windows(group, mz.shape)


def validate_reference_pair(reference: Path, native: Path, *, precursor_match_mode: str = "ppm") -> None:
    """Require curated inputs to preserve the reference's available spectra in order.

    Parameters
    ----------
    reference : Path
        Full labelled reference library, including unavailable acquisition charges.
    native : Path
        Curated input containing the positive-charge reference spectra.
    precursor_match_mode : str
        Explicit ``window`` or ``ppm`` decoding condition.
    """
    validate_hdf(native, precursor_match_mode=precursor_match_mode)
    fields = ("precursor_mz_observed", "charge_observed", "rt", "rt_norm")
    indices = ("spec_idx", "flat_frag_start_idx", "flat_frag_stop_idx", "charge")
    with h5py.File(reference, "r") as original, h5py.File(native, "r") as prepared:
        source = original["library/precursor_df"]
        target = prepared["library/precursor_df"]
        available = _reference_availability(source, (*fields, *indices))
        count = int(available.sum())
        if target["spec_idx"].shape != (count,):
            raise ValueError(f"{native}: curated spectrum count differs from available references")
        expected = source["spec_idx"][:] if np.all(available) else np.arange(count, dtype=np.int64)
        if not np.array_equal(target["spec_idx"][:], expected):
            raise ValueError(f"{native}: curated spectrum identifiers differ from the reference order")
        selected_fields = (*fields, *ISOLATION_WINDOW_COLUMNS) if precursor_match_mode == "window" else fields
        for name in selected_fields:
            if name not in source or source[name].shape != available.shape:
                raise ValueError(f"{reference}: missing or inconsistent reference field {name}")
            if not np.array_equal(target[name][:], source[name][:][available], equal_nan=True):
                raise ValueError(f"{native}: curated {name} differs from the available reference spectra in order")
        lengths_source = source["flat_frag_stop_idx"][:] - source["flat_frag_start_idx"][:]
        lengths_target = target["flat_frag_stop_idx"][:] - target["flat_frag_start_idx"][:]
        if not np.array_equal(lengths_target, lengths_source[available]):
            raise ValueError(f"{native}: curated fragment counts differ from the available reference spectra")


def _reference_availability(source: h5py.Group, columns: tuple[str, ...]) -> np.ndarray:
    if missing := set(columns) - source.keys():
        raise ValueError(f"{source.file.filename}: missing reference spectrum fields {sorted(missing)}")
    charges = source["charge_observed"][:]
    if charges.ndim != 1 or not charges.size or any(source[name].shape != charges.shape for name in columns):
        raise ValueError(f"{source.file.filename}: reference precursor columns must have equal nonempty shapes")
    if not np.all(np.isfinite(charges) & (charges >= 0) & (charges == np.floor(charges))):
        raise ValueError(f"{source.file.filename}: invalid observed reference charge")
    if not np.array_equal(source["charge"][:], charges):
        raise ValueError(f"{source.file.filename}: reference charge differs from acquisition charge")
    return charges > 0


def _validate_spectra(group: h5py.Group) -> None:
    identifiers = group["spec_idx"][:]
    if not np.all(np.isfinite(identifiers) & (identifiers >= 0) & (identifiers == np.floor(identifiers))):
        raise ValueError(f"{group.file.filename}: invalid curated spectrum identifiers")
    if not np.all(identifiers == 0) and len(np.unique(identifiers)) != len(identifiers):
        raise ValueError(f"{group.file.filename}: duplicate curated spectrum identifiers")
    fragments = group.file["library/fragment_df"]
    if fragments["mz"].ndim != 1 or fragments["mz"].shape != fragments["intensity"].shape:
        raise ValueError(f"{group.file.filename}: inconsistent curated fragment arrays")
    starts, stops = (group[name][:] for name in ("flat_frag_start_idx", "flat_frag_stop_idx"))
    valid = np.isfinite(starts) & np.isfinite(stops)
    valid &= (starts == np.floor(starts)) & (stops == np.floor(stops))
    valid &= (starts >= 0) & (starts <= stops) & (stops <= len(fragments["mz"]))
    if not np.all(valid):
        raise ValueError(f"{group.file.filename}: fragment indices fall outside curated spectra")


def _validate_reference_absence(group: h5py.Group) -> None:
    for name in ("sequence", "mods", "mod_sites"):
        if np.any(group[name].asstr()[:] != ""):
            raise ValueError(f"{group.file.filename}: curated inference input contains reference labels in {name}")
    if np.any(group["nAA"][:] != 0):
        raise ValueError(f"{group.file.filename}: curated inference input contains reference lengths")


def _validate_windows(group: h5py.Group, shape: tuple[int, ...]) -> None:
    if missing := set(ISOLATION_WINDOW_COLUMNS) - group.keys():
        raise ValueError(f"{group.file.filename}: missing acquisition isolation-window fields {sorted(missing)}")
    if any(group[name].shape != shape for name in ISOLATION_WINDOW_COLUMNS):
        raise ValueError(f"{group.file.filename}: isolation-window columns have inconsistent shapes")
    target, lower, upper = (group[name][:] for name in ISOLATION_WINDOW_COLUMNS)
    valid = np.isfinite(target) & np.isfinite(lower) & np.isfinite(upper)
    valid &= (target > 0) & (lower >= 0) & (upper >= 0) & (target - lower > 0)
    if not np.all(valid):
        raise ValueError(f"{group.file.filename}: invalid acquisition isolation windows")


@app.command()
def validate(path: Path, precursor_match_mode: str = typer.Option(...)) -> None:
    """Check a curated HDF or every HDF in a configured input directory."""
    paths = [path] if path.is_file() else sorted(path.glob("*.hdf"))
    if not paths:
        raise typer.BadParameter(f"no curated HDF inputs found under {path}")
    for source in paths:
        validate_hdf(source, precursor_match_mode=precursor_match_mode)


if __name__ == "__main__":
    app()
