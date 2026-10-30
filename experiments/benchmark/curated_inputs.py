"""Validate complete labeled acquisition inputs without changing their cohort."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer

from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS
from experiments.benchmark.labeled_spectra import read_labeled_spectra
from experiments.benchmark.spectrum_identity import SPECTRUM_IDENTITY, validate_spectrum_identity

app = typer.Typer(add_completion=False)


def validate_hdf(path: Path, *, precursor_match_mode: str = "ppm") -> None:
    """Require complete labeled spectra with measured precursors for AlphaNovo inference.

    Parameters
    ----------
    path : Path
        Curated native HDF retaining complete reference labels and acquisition metadata.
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
            "source_file",
            "source_spectrum_id",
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
        if not np.all(np.isnan(charge) | (np.isfinite(charge) & (charge >= 0) & (charge == np.floor(charge)))):
            raise ValueError(f"{path}: invalid observed precursor charge")
        if not np.array_equal(group["precursor_mz"][:], mz):
            raise ValueError(f"{path}: model precursor m/z differs from acquisition m/z")
        model_charge = group["charge"][:]
        unavailable = (np.isnan(charge) | (charge == 0)) & (np.isnan(model_charge) | (model_charge == 0))
        if not np.all((model_charge == charge) | unavailable):
            raise ValueError(f"{path}: model charge differs from acquisition charge")
        _validate_spectra(group)
        if precursor_match_mode == "window":
            _validate_windows(group, mz.shape)

    read_labeled_spectra(path)


def validate_reference_pair(reference: Path, native: Path, *, precursor_match_mode: str = "ppm") -> None:
    """Require prepared inputs and labeled scoring references to have the same keys."""
    for path in (reference, native):
        validate_hdf(path, precursor_match_mode=precursor_match_mode)
    expected = read_labeled_spectra(reference).set_index(SPECTRUM_IDENTITY).sort_index()
    observed = read_labeled_spectra(native).set_index(SPECTRUM_IDENTITY).sort_index()
    if not expected.equals(observed):
        raise ValueError("labeled input identities or annotations differ from scoring references")
    columns = ["precursor_mz", "charge", "rt", "rt_norm"]
    metadata = []
    for path in (reference, native):
        with h5py.File(path) as handle:
            group = handle["library/precursor_df"]
            frame = pd.DataFrame({name: group[name].asstr()[:] for name in SPECTRUM_IDENTITY})
            for name in columns:
                frame[name] = group[name][:]
            frame["fragments"] = group["flat_frag_stop_idx"][:] - group["flat_frag_start_idx"][:]
        metadata.append(frame.set_index(SPECTRUM_IDENTITY).sort_index())
    if not metadata[0].equals(metadata[1]):
        raise ValueError("labeled input acquisition metadata or fragment counts differ from scoring references")


def _validate_spectra(group: h5py.Group) -> None:
    identities = pd.DataFrame({name: group[name].asstr()[:] for name in SPECTRUM_IDENTITY})
    validate_spectrum_identity(identities, where=group.file.filename, require_unique=False)
    fragments = group.file["library/fragment_df"]
    if fragments["mz"].ndim != 1 or fragments["mz"].shape != fragments["intensity"].shape:
        raise ValueError(f"{group.file.filename}: inconsistent curated fragment arrays")
    starts, stops = (group[name][:] for name in ("flat_frag_start_idx", "flat_frag_stop_idx"))
    valid = np.isfinite(starts) & np.isfinite(stops)
    valid &= (starts == np.floor(starts)) & (stops == np.floor(stops))
    valid &= (starts >= 0) & (starts <= stops) & (stops <= len(fragments["mz"]))
    if not np.all(valid):
        raise ValueError(f"{group.file.filename}: fragment indices fall outside curated spectra")


def _validate_windows(group: h5py.Group, shape: tuple[int, ...]) -> None:
    if missing := set(ISOLATION_WINDOW_COLUMNS) - group.keys():
        raise ValueError(f"{group.file.filename}: missing acquisition isolation-window fields {sorted(missing)}")
    if any(group[name].shape != shape for name in ISOLATION_WINDOW_COLUMNS):
        raise ValueError(f"{group.file.filename}: isolation-window columns have inconsistent shapes")
    available = group["charge_observed"][:] > 0
    target, lower, upper = (group[name][:][available] for name in ISOLATION_WINDOW_COLUMNS)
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
