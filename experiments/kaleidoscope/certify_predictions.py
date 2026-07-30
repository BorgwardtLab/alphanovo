"""Certify legacy rank-zero predictions against their complete spectrum HDF."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import BinaryIO

import h5py
import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.data import Results, prediction_completion_path
from kaleidoscope.cli import publish_generation, validate_output_path
from kaleidoscope.search import normalize_il

app = typer.Typer(add_completion=False)
_REQUIRED_COLUMNS = frozenset({"spec_idx", "peptide_prediction_detokenized_unmodified", "score"})
_HDF_SPEC_IDX = "library/precursor_df/spec_idx"
_SUPPORTED_SEQUENCE = re.compile(r"[ACDEFGHIKMNPQRSTVWY]+")
_AUDIT_VERSION = 3


def _is_searchable_sequence(value: str) -> bool:
    normalized = normalize_il(value)
    return _SUPPORTED_SEQUENCE.fullmatch(normalized) is not None


def _acquisition_stem(path: Path, *, suffix: str) -> str:
    if not path.name.endswith(suffix):
        raise ValueError(f"certification source must end in {suffix!r}: {path}")
    stem = path.name.removesuffix(suffix).removesuffix("_predictions")
    if not stem:
        raise ValueError(f"certification source has no acquisition stem: {path}")
    return stem


def _public_output_directory(path: Path) -> Path:
    absolute = Path(os.path.abspath(path))
    return absolute.parent.resolve() / absolute.name


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def _same_existing_path(left: Path, right: Path) -> bool:
    try:
        return left.exists() and right.exists() and left.samefile(right)
    except OSError:
        return False


def _validate_destination_paths(sources: tuple[Path, ...], destinations: tuple[Path, ...]) -> None:
    for destination in destinations:
        resolved_destination = destination.resolve(strict=False)
        for candidate in {destination, resolved_destination}:
            for source in sources:
                if _paths_overlap(source, candidate) or _same_existing_path(source, candidate):
                    raise ValueError(f"certification output path overlaps source input: {destination} and {source}")


def _sha256_handle(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    handle.seek(0)
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    handle.seek(0)
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return _sha256_handle(handle)


def _file_identity(
    path: Path,
    *,
    include_sha256: bool = False,
    public_path: Path | None = None,
) -> dict[str, object]:
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    identity: dict[str, object] = {
        "path": str(resolved if public_path is None else public_path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if include_sha256:
        identity["sha256"] = _sha256(resolved)
    return identity


def _snapshot_identity(path: Path, handle: BinaryIO) -> dict[str, object]:
    stat = os.fstat(handle.fileno())
    return {
        "path": str(path.resolve(strict=True)),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256_handle(handle),
    }


def _validate_unchanged_snapshot(
    path: Path,
    before: dict[str, object],
    after: dict[str, object],
) -> None:
    if before != after:
        raise ValueError(f"certification input changed while it was being read: {path}")


def _read_prediction_snapshot(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    with path.resolve(strict=True).open("rb") as handle:
        before = _snapshot_identity(path, handle)
        predictions = pd.read_csv(handle)
        after = _snapshot_identity(path, handle)
    _validate_unchanged_snapshot(path, before, after)
    return predictions, before


def _read_hdf_spec_idx(path: Path) -> tuple[np.ndarray, dict[str, object]]:
    with path.resolve(strict=True).open("rb") as binary:
        before = _snapshot_identity(path, binary)
        with h5py.File(f"/proc/self/fd/{binary.fileno()}") as handle:
            if _HDF_SPEC_IDX not in handle:
                raise ValueError(f"spectrum HDF is missing {_HDF_SPEC_IDX!r}")
            spec_idx = np.asarray(handle[_HDF_SPEC_IDX])
        after = _snapshot_identity(path, binary)
    _validate_unchanged_snapshot(path, before, after)
    if spec_idx.ndim != 1 or not np.issubdtype(spec_idx.dtype, np.integer):
        raise ValueError("spectrum HDF spec_idx must be a one-dimensional integer array")
    if len(np.unique(spec_idx)) != len(spec_idx):
        raise ValueError("spectrum HDF contains duplicate spec_idx values")
    return spec_idx, before


def certify_predictions(  # noqa: PLR0915
    source_csv: Path,
    spectrum_hdf: Path,
    out_dir: Path,
) -> Path:
    """Publish a completion-certified copy of a legacy prediction CSV.

    Parameters
    ----------
    source_csv : pathlib.Path
        Legacy CSV containing exactly one rank-zero prediction per spectrum.
    spectrum_hdf : pathlib.Path
        AlphaBase HDF containing the complete source spectrum population.
    out_dir : pathlib.Path
        Managed output directory. The source CSV and HDF are never modified.

    Returns
    -------
    pathlib.Path
        Public prediction CSV within the atomically published generation.
    """
    prediction_stem = _acquisition_stem(source_csv, suffix=".csv")
    hdf_stem = _acquisition_stem(spectrum_hdf, suffix=".hdf")
    if prediction_stem != hdf_stem:
        raise ValueError(
            f"prediction CSV and spectrum HDF acquisition stems do not match: {prediction_stem!r} != {hdf_stem!r}"
        )
    source_csv = source_csv.resolve(strict=True)
    spectrum_hdf = spectrum_hdf.resolve(strict=True)

    stem = prediction_stem
    output_name = f"{stem}_predictions.csv"
    audit_name = f"{stem}_predictions.certification.json"
    public_out_dir = _public_output_directory(out_dir)
    public_output = public_out_dir / output_name
    public_completion = prediction_completion_path(public_output)
    public_audit = public_out_dir / audit_name
    _validate_destination_paths(
        (source_csv, spectrum_hdf),
        (public_out_dir, public_output, public_completion, public_audit),
    )
    validate_output_path(public_out_dir, generation_marker=audit_name)

    predictions, prediction_identity = _read_prediction_snapshot(source_csv)
    missing = _REQUIRED_COLUMNS - set(predictions)
    if missing:
        raise ValueError(f"prediction CSV is missing required columns: {sorted(missing)}")
    if predictions["spec_idx"].isna().any() or predictions["spec_idx"].duplicated().any():
        raise ValueError("legacy predictions must contain one non-missing row per spec_idx")
    prediction_ids = pd.to_numeric(predictions["spec_idx"], errors="raise").to_numpy(dtype=np.int64)
    if not np.array_equal(prediction_ids.astype(predictions["spec_idx"].dtype), predictions["spec_idx"].to_numpy()):
        raise ValueError("prediction spec_idx values must be integers")
    scores = pd.to_numeric(predictions["score"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("prediction scores must all be finite")
    sequences = predictions["peptide_prediction_detokenized_unmodified"]
    if sequences.isna().any() or not sequences.map(lambda value: isinstance(value, str)).all():
        raise ValueError("prediction peptide sequences must be non-missing strings")

    hdf_ids, hdf_identity = _read_hdf_spec_idx(spectrum_hdf)
    prediction_id_set = set(prediction_ids)
    hdf_id_set = set(hdf_ids)
    missing_prediction_ids = hdf_id_set - prediction_id_set
    if missing_prediction_ids:
        raise ValueError(
            f"prediction spec_idx population does not cover {len(missing_prediction_ids)} source-HDF spectra"
        )
    prediction_only_ids = prediction_id_set - hdf_id_set
    prediction_only_rows = np.isin(prediction_ids, list(prediction_only_ids))
    searchable_prediction_only = sequences[prediction_only_rows].map(_is_searchable_sequence)
    if searchable_prediction_only.any():
        raise ValueError("searchable prediction spec_idx values are absent from the source spectrum HDF")

    predictions["beam_rank"] = 0
    predictions["score_population_complete"] = True
    public_out_dir.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(
        tempfile.mkdtemp(
            prefix=f".{public_out_dir.name}.staging-",
            dir=public_out_dir.parent,
        )
    )
    try:
        Results(metrics=None, predictions=predictions, name=stem).save(
            staged,
            prediction_source={
                "expected_spec_idx_count": len(prediction_ids),
                "inference_batches_complete": True,
                "source_files": [hdf_identity],
            },
        )
        staged_output = staged / output_name
        audit = {
            "version": _AUDIT_VERSION,
            "contract": (
                "one finite rank-zero prediction for every unique source-HDF spec_idx; "
                "prediction-only rows must remain unsupported after runtime sequence normalization; "
                "no score filtering"
            ),
            "publication": {
                "layout": "managed_directory_generation",
                "public_output_dir": str(public_out_dir),
                "generation_marker": str(public_audit),
            },
            "source_predictions": prediction_identity,
            "source_spectrum_hdf": {
                **hdf_identity,
                "spec_idx_dataset": _HDF_SPEC_IDX,
                "spec_idx_count": len(hdf_ids),
                "prediction_only_unsearchable_spec_idx": sorted(int(spec_idx) for spec_idx in prediction_only_ids),
            },
            "output_predictions": {
                **_file_identity(
                    staged_output,
                    include_sha256=True,
                    public_path=public_output,
                ),
                "completion_sidecar": str(public_completion),
            },
        }
        with (staged / audit_name).open("x", encoding="utf-8") as handle:
            json.dump(audit, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        publish_generation(staged, public_out_dir, generation_marker=audit_name)
    finally:
        if staged.exists():
            shutil.rmtree(staged)

    logger.info("{}: certified {} complete rank-zero predictions", stem, len(predictions))
    return public_output


@app.command()
def main(
    source_csv: Path = typer.Option(..., exists=True, dir_okay=False, help="Legacy prediction CSV."),
    spectrum_hdf: Path = typer.Option(..., exists=True, dir_okay=False, help="Complete source spectrum HDF."),
    out_dir: Path = typer.Option(..., file_okay=False, help="Managed certification output directory."),
) -> None:
    """Certify and atomically publish one legacy prediction file without modifying its source."""
    certify_predictions(source_csv, spectrum_hdf, out_dir)


if __name__ == "__main__":
    app()
