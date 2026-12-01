"""Validate complete labeled acquisition inputs without changing their cohort."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer

from alphanovo.peptides import peptide_annotations
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS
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
        _validate_labels(group)


def _validate_labels(group: h5py.Group) -> None:
    columns = (group[name][:] for name in ("sequence", "mods", "mod_sites"))
    for index, label in enumerate(zip(*columns, strict=True)):
        sequence, mods, sites = (value.decode() if isinstance(value, bytes) else str(value) for value in label)
        try:
            peptide_annotations(sequence, mods, sites)
        except ValueError as error:
            source, identifier = (group[name].asstr()[index] for name in SPECTRUM_IDENTITY)
            reason = str(error) if sequence.strip() else "a nonempty reference label is required"
            raise ValueError(f"{group.file.filename}: {source}/{identifier}: {reason}") from error


def _validate_spectra(group: h5py.Group) -> None:
    identities = pd.DataFrame({name: group[name].asstr()[:] for name in SPECTRUM_IDENTITY})
    validate_spectrum_identity(identities, where=group.file.filename)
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
