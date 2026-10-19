"""Select a real acquisition near the complete cohort's median geometry."""

import hashlib
import io
import json
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pandas as pd
import typer
from loguru import logger

app = typer.Typer(no_args_is_help=True)

SOURCE_COLUMNS = (
    "spec_idx",
    "source_spec_idx",
    "raw_name",
    "metadata_project_name",
    "rt",
    "charge",
    "precursor_mz",
    "precursor_mz_observed",
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)
ACQUISITION_IDENTITY_COLUMNS = ("metadata_partition_name", "metadata_raw_name")
INTEGER_COLUMNS = ("spec_idx", "source_spec_idx", "charge")
MASS_COLUMNS = (
    "precursor_mz",
    "precursor_mz_observed",
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)


def _validate_spectra(frame: pd.DataFrame) -> None:
    missing = {"dataset", *SOURCE_COLUMNS}.difference(frame.columns)
    if missing:
        raise ValueError(f"Source spectrum metadata lacks required fields: {sorted(missing)}")
    if frame.empty:
        raise ValueError("The complete source cohort must contain spectra.")
    for name in ("dataset", "raw_name", "metadata_project_name"):
        if not frame[name].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"Every spectrum requires an explicit {name} identity.")
    if frame.duplicated(["dataset", "spec_idx"]).any():
        raise ValueError("Each dataset/spec_idx pair must identify exactly one source spectrum entry.")
    for name in INTEGER_COLUMNS:
        if not pd.api.types.is_integer_dtype(frame[name].dtype) or pd.api.types.is_bool_dtype(frame[name].dtype):
            raise ValueError(f"{name} must contain defined integers.")
        minimum = 1 if name == "charge" else 0
        if frame[name].isna().any() or (frame[name] < minimum).any():
            raise ValueError(f"{name} contains invalid source values.")
    _validate_geometry(frame)


def _validate_geometry(frame: pd.DataFrame) -> None:
    masses = frame.loc[:, list(MASS_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(masses).all():
        raise ValueError("All precursor and recorded-window values must be finite.")
    if (masses[:, :3] <= 0).any() or (masses[:, 3:] < 0).any():
        raise ValueError("Precursor m/z must be positive and window offsets nonnegative.")
    if (masses[:, 3:].sum(axis=1) <= 0).any() or (masses[:, 2] - masses[:, 3] <= 0).any():
        raise ValueError("Every recorded window requires positive width and a positive lower bound.")
    retention_times = frame["rt"].to_numpy(dtype=float)
    if not np.isfinite(retention_times).all() or (retention_times < 0).any():
        raise ValueError("Source retention times must be finite and nonnegative.")


def select_typical_scan(frame: pd.DataFrame) -> dict:
    """Choose an existing spectrum closest to both complete-cohort medians.

    Parameters
    ----------
    frame : pandas.DataFrame
        Original spectrum metadata containing ``dataset`` and ``SOURCE_COLUMNS``.
        Repeated acquisitions remain separate spectrum entries. Reference masses,
        labels and predictions do not participate in selection.

    Returns
    -------
    dict
        Population counts, medians, selection distance and all original values of
        the selected spectrum. ``precursor_mz_observed`` remains the historical
        model input; it does not establish an independent observed MS1 precursor.
    """
    _validate_spectra(frame)
    ordered = frame.sort_values(["dataset", "spec_idx"], kind="stable").reset_index(drop=True)
    input_mz = ordered["precursor_mz_observed"].to_numpy(dtype=float)
    width = ordered["isolation_window_lower_offset"].to_numpy(dtype=float) + ordered[
        "isolation_window_upper_offset"
    ].to_numpy(dtype=float)
    median_mz, median_width = float(np.median(input_mz)), float(np.median(width))
    assert median_mz > 0
    assert median_width > 0
    distances = np.abs(input_mz - median_mz) / median_mz + np.abs(width - median_width) / median_width
    assert np.isfinite(distances).all()
    winner = int(np.argmin(distances))
    selected = ordered.iloc[[winner]].to_dict(orient="records")[0]
    result = {
        "n_spectra": len(ordered),
        "dataset_spectrum_counts": {name: int(count) for name, count in ordered.groupby("dataset").size().items()},
        "medians": {"model_input_mz": median_mz, "isolation_window_width_th": median_width},
        "distance": float(distances[winner]),
        "selected": selected,
        "selection": {
            "formula": "abs(input_mz - median_input_mz) / median_input_mz + abs(width - median_width) / median_width",
            "tie_breaking": ["dataset ascending", "spec_idx ascending"],
            "population": "every original source spectrum entry, retaining repeated acquisition appearances",
            "reference_labels_or_predictions_used": False,
        },
    }
    assert sum(result["dataset_spectrum_counts"].values()) == result["n_spectra"]
    return result


def _physical_identity(path: Path) -> dict:
    stat = path.stat()
    return {
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
    }


def _metadata_hash(columns: dict) -> str:
    digest = hashlib.sha256()
    for name, values in columns.items():
        encoded = json.dumps(
            {"name": name, "values": values}, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        digest.update(encoded.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _read_source(path: Path, dataset: str, project: str) -> tuple[pd.DataFrame, dict]:
    before = _physical_identity(path)
    names = (*SOURCE_COLUMNS, *ACQUISITION_IDENTITY_COLUMNS)
    with h5py.File(path, "r") as handle:
        group = handle["library/precursor_df"]
        missing = set(names).difference(group)
        if missing:
            raise ValueError(f"{path} lacks required metadata: {sorted(missing)}")
        arrays = {name: group[name][:] for name in names}
    if _physical_identity(path) != before:
        raise RuntimeError(f"Source HDF changed during metadata extraction: {path}")
    if any(values.ndim != 1 for values in arrays.values()):
        raise ValueError(f"Source spectrum metadata must be one-dimensional: {path}")
    columns = {
        name: [value.decode("utf-8") if isinstance(value, bytes) else value.item() for value in values]
        for name, values in arrays.items()
    }
    frame = pd.DataFrame({"dataset": dataset, **columns})
    _validate_spectra(frame)
    if set(frame["metadata_project_name"]) != {project}:
        raise ValueError(f"{dataset}: source acquisition project disagrees with the dataset declaration.")
    for name in ACQUISITION_IDENTITY_COLUMNS:
        if not frame[name].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{dataset}: every spectrum requires an explicit {name} identity.")
    identity = {
        "dataset": dataset,
        "path": str(path.resolve()),
        "physical_identity": before,
        "n_spectra": len(frame),
        "metadata_columns": list(names),
        "metadata_sha256": _metadata_hash(columns),
        "hash_scope": "named precursor metadata columns in original spectrum order; no peak arrays",
    }
    return frame, identity


def export_geometry(hdf_dir: Path, datasets_csv: Path, output_path: Path) -> dict:
    """Save one real scan's geometry and metadata provenance without drawing.

    Parameters
    ----------
    hdf_dir : pathlib.Path
        Read-only directory containing one ``<dataset>.hdf`` per declared dataset.
        Only original scalar precursor metadata is read.
    datasets_csv : pathlib.Path
        Complete cohort declaration with unique ``dataset`` identities and their
        required ``acquisition_project`` values.
    output_path : pathlib.Path
        Fresh JSON destination outside the source HDF directory. Existing files
        are never overwritten.

    Returns
    -------
    dict
        Selection receipt with source physical identities and SHA256 hashes of
        relevant precursor metadata. Independent MS1 measurements are absent and
        must be recovered separately from the chosen acquisition.
    """
    hdf_dir = hdf_dir.resolve(strict=True)
    datasets_csv = datasets_csv.resolve(strict=True)
    if output_path.is_symlink():
        raise FileExistsError(f"Geometry receipt destination is a symlink: {output_path}")
    output_path = output_path.resolve()
    if output_path.is_relative_to(hdf_dir) or output_path == datasets_csv:
        raise ValueError("Geometry output must be outside the read-only source inputs.")
    if output_path.exists():
        raise FileExistsError(f"Geometry receipt already exists: {output_path}")
    declaration_state = _physical_identity(datasets_csv)
    declaration_bytes = datasets_csv.read_bytes()
    declarations = pd.read_csv(io.BytesIO(declaration_bytes), dtype=str, keep_default_na=False)
    if not {"dataset", "acquisition_project"}.issubset(declarations.columns):
        raise ValueError("Dataset declarations require dataset and acquisition_project columns.")
    if declarations.empty or declarations["dataset"].duplicated().any():
        raise ValueError("The cohort requires nonempty, unique dataset declarations.")
    frames, sources = [], []
    for definition in declarations.to_dict(orient="records"):
        dataset, project = definition["dataset"], definition["acquisition_project"]
        if not dataset.strip() or Path(dataset).name != dataset or dataset in {".", ".."} or not project.strip():
            raise ValueError("Every dataset requires a literal filename identity and acquisition project.")
        frame, identity = _read_source(hdf_dir / f"{dataset}.hdf", dataset, project)
        frames.append(frame)
        sources.append(identity)
    if _physical_identity(datasets_csv) != declaration_state or datasets_csv.read_bytes() != declaration_bytes:
        raise RuntimeError("Dataset declarations changed during geometry preparation.")
    report = select_typical_scan(pd.concat(frames, ignore_index=True))
    report.update(
        {
            "sources": sources,
            "datasets": {
                "path": str(datasets_csv),
                "sha256": hashlib.sha256(declaration_bytes).hexdigest(),
                "definitions": declarations.to_dict(orient="records"),
            },
            "semantics": {
                "precursor_mz": "reference peptide theoretical m/z; unused for selection",
                "precursor_mz_observed": "historical model-input m/z; may equal the instrument isolation centre",
                "isolation_window_target_mz": "recorded instrument isolation centre",
                "observed_ms1": "not supplied; requires independent acquisition metadata for the selected scan",
                "source_spec_idx": "original zero-based acquisition scan index; native Thermo scan is index + 1",
                "rt": "original acquisition retention time in minutes",
                "charge": "historical input charge; independent acquisition charge is not supplied",
            },
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    logger.info("Selected one real scan from {} source spectrum entries; saved {}", report["n_spectra"], output_path)
    return report


@app.command()
def run(
    hdf_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    datasets: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option(help="Fresh JSON receipt for the selected real scan.")],
) -> None:
    """Export a median-near real scan and its original acquisition geometry."""
    export_geometry(hdf_dir, datasets, output)


if __name__ == "__main__":
    app()
