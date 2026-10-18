"""Prepare acquisition-only HDF inputs for native benchmark inference."""

import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
import typer

from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS
from experiments.benchmark.artifacts import _write_json

app = typer.Typer(add_completion=False)

_REQUIRED_SPECTRUM_COLUMNS = ("rt", "rt_norm", "spec_idx", "flat_frag_start_idx", "flat_frag_stop_idx")
_ACQUISITION_COLUMNS = (
    "charge",
    "charge_observed",
    "precursor_mz_observed",
    *_REQUIRED_SPECTRUM_COLUMNS,
    "source_spec_idx",
    "scan",
    "scan_id",
    "raw_name",
    "source_file",
    "metadata_project_name",
    "metadata_partition_name",
    "metadata_raw_name",
    "activation",
    "nce",
    "ms_level",
    *ISOLATION_WINDOW_COLUMNS,
)


def _precursor_availability(path: Path, *, minimum_charge: int) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        group = handle["library/precursor_df"]
        required = ("precursor_mz_observed", "charge_observed", "charge")
        missing = [name for name in required if name not in group]
        if missing:
            raise ValueError(f"{path}: missing acquisition fields {missing}; rebuild from original acquisitions")
        mzs = group["precursor_mz_observed"][:]
        charges = group["charge_observed"][:]
        model_charges = group["charge"][:]
    if mzs.ndim != 1 or charges.shape != mzs.shape or model_charges.shape != mzs.shape:
        raise ValueError(f"{path}: precursor columns have inconsistent shapes")
    if not np.all(np.isfinite(mzs) & (mzs > 0)):
        raise ValueError(f"{path}: invalid observed precursor m/z")
    if not np.all(np.isfinite(charges) & (charges >= minimum_charge) & (charges == np.floor(charges))):
        raise ValueError(f"{path}: invalid observed precursor charge")
    if not np.array_equal(model_charges, charges):
        raise ValueError(f"{path}: model charge differs from acquisition charge; rebuild the inference HDF")
    return charges > 0


def validate_hdf(path: Path) -> None:
    """Require valid measured precursors for every staged native spectrum.

    Parameters
    ----------
    path : Path
        Native HDF with positive acquisition m/z and charge, containing no unavailable rows.
    """
    _precursor_availability(path, minimum_charge=1)


def _copy_column(source: h5py.Group, destination: h5py.Group, name: str) -> None:
    """Copy one physical dataset without inherited annotations or source links."""
    source.copy(source[name], destination, name=name, without_attrs=True, expand_soft=True, expand_external=True)


def _write_precursors(source: h5py.Group, target: h5py.Group, available: np.ndarray) -> None:
    missing = [name for name in _REQUIRED_SPECTRUM_COLUMNS if name not in source]
    if missing:
        raise ValueError(f"{source.file.filename}: missing native spectrum fields {missing}")
    filtered = not np.all(available)
    n_spectra = int(available.sum())
    for name in _ACQUISITION_COLUMNS:
        if name not in source:
            continue
        if source[name].shape != available.shape:
            raise ValueError(f"{source.file.filename}: precursor column {name} has inconsistent shape")
        if filtered:
            target.create_dataset(name, data=source[name][:][available], dtype=source[name].dtype)
        else:
            _copy_column(source, target, name)
    target["precursor_mz"] = source["precursor_mz_observed"][:][available]
    if filtered:
        del target["spec_idx"]
        target["spec_idx"] = np.arange(n_spectra, dtype=np.int64)
    for name in ("sequence", "mods", "mod_sites"):
        target.create_dataset(name, data=np.full(n_spectra, "", dtype=object), dtype=h5py.string_dtype("utf-8"))
    target["nAA"] = np.zeros(n_spectra, dtype=np.int64)


def _write_fragments(original: h5py.File, staged: h5py.File, available: np.ndarray) -> None:
    source = original["library/fragment_df"]
    if source["mz"].shape != source["intensity"].shape:
        raise ValueError(f"{original.filename}: fragment m/z and intensity shapes differ")
    source_precursors = original["library/precursor_df"]
    starts = source_precursors["flat_frag_start_idx"][:]
    stops = source_precursors["flat_frag_stop_idx"][:]
    if not np.all((starts >= 0) & (starts <= stops) & (stops <= len(source["mz"]))):
        raise ValueError(f"{original.filename}: fragment indices fall outside the copied spectra")
    fragments = staged.create_group("library/fragment_df")
    if np.all(available):
        for name in ("mz", "intensity"):
            _copy_column(source, fragments, name)
        return
    starts, stops = starts[available], stops[available]
    for name in ("mz", "intensity"):
        values = source[name][:]
        fragments[name] = np.concatenate([values[start:stop] for start, stop in zip(starts, stops, strict=True)])
    precursors = staged["library/precursor_df"]
    offsets = np.concatenate([[0], np.cumsum(stops - starts, dtype=np.int64)])
    for name, values in (("flat_frag_start_idx", offsets[:-1]), ("flat_frag_stop_idx", offsets[1:])):
        del precursors[name]
        precursors[name] = values


def _write_input_hdf(source: Path, destination: Path, available: np.ndarray) -> None:
    """Write the native loader schema while excluding all reference chemistry."""
    with h5py.File(source, "r") as original, h5py.File(destination, "w") as staged:
        precursors = staged.create_group("library/precursor_df")
        _write_precursors(original["library/precursor_df"], precursors, available)
        _write_fragments(original, staged, available)
        for name in ("protein_df", "fragment_mz_df", "fragment_intensity_df"):
            staged.create_group(f"library/{name}")


def stage_hdf(source: Path, destination: Path) -> Path:
    """Create a separate HDF containing acquisition fields and empty reference labels.

    Parameters
    ----------
    source : Path
        Labelled HDF with verified acquisition precursor m/z and charge.
    destination : Path
        New HDF path. Existing files are refused.

    Returns
    -------
    Path
        Saved HDF containing only charge-known spectra. If any reference charge is
        unknown, native spectrum IDs are dense and the availability receipt maps
        them to the unchanged full reference spectra.
    """
    receipt = destination.with_suffix(destination.suffix + ".availability.json")
    if destination.exists() or destination.is_symlink() or receipt.exists() or receipt.is_symlink():
        raise FileExistsError(f"inference input already exists: {destination}")
    available = _precursor_availability(source, minimum_charge=0)
    if not np.any(available):
        raise ValueError(f"{source}: no known acquisition charge; native inference is unavailable")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_handle, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(temporary_handle)
    temporary = Path(temporary_name)
    try:
        _write_input_hdf(source, temporary, available)
        validate_hdf(temporary)
        os.link(temporary, destination)
        _write_json(
            receipt,
            {
                "source": str(source.resolve()),
                "source_spectra": len(available),
                "native_spectra": int(available.sum()),
                "source_rows": np.flatnonzero(available).tolist(),
                "unavailable_rows": np.flatnonzero(~available).tolist(),
                "unavailable_reason": "unavailable_acquisition_charge",
            },
        )
    finally:
        temporary.unlink()
    return destination


def _input_paths(path: Path) -> list[Path]:
    paths = [path] if path.is_file() else sorted(path.glob("*.hdf"))
    if not paths:
        raise typer.BadParameter(f"no HDF inputs found under {path}")
    return paths


@app.command()
def validate(path: Path) -> None:
    """Validate one HDF or all HDF files in a benchmark input directory."""
    for source in _input_paths(path):
        validate_hdf(source)


@app.command()
def stage(source: Path, destination: Path) -> None:
    """Stage an HDF to a new file, or an input directory to a new directory."""
    if destination.exists():
        raise FileExistsError(f"inference input already exists: {destination}")
    paths = _input_paths(source)
    if source.is_file():
        stage_hdf(source, destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as temporary:
        for path in paths:
            stage_hdf(path, Path(temporary) / path.name)
        Path(temporary).rename(destination)


if __name__ == "__main__":
    app()
