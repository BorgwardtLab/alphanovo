"""Validate prediction completeness against the source spectrum population."""

import hashlib
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from kaleidoscope.search import normalize_il

_HDF_SPEC_IDX = "library/precursor_df/spec_idx"
_SUPPORTED_SEQUENCE = re.compile(r"[ACDEFGHIKMNPQRSTVWY]+")


def _acquisition_stem(path: Path, suffix: str) -> str:
    if not path.name.endswith(suffix):
        raise ValueError(f"prediction certification source must end in {suffix!r}: {path}")
    stem = path.name.removesuffix(suffix)
    if suffix == ".csv":
        stem = stem.removesuffix("_predictions_enriched")
    stem = stem.removesuffix("_predictions")
    if not stem:
        raise ValueError(f"prediction certification source has no acquisition stem: {path}")
    return stem


def _sha256_handle(handle: object) -> str:
    digest = hashlib.sha256()
    handle.seek(0)
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    handle.seek(0)
    return digest.hexdigest()


def _read_hdf_spec_idx(path: Path) -> tuple[np.ndarray, dict[str, object]]:
    """Read the spectrum identifiers from an HDF, rejecting a file that changes mid-read.

    One open file descriptor serves the whole read, and its inode and digest are compared before
    and after, so a file rewritten during the read is rejected rather than half-trusted.
    """
    resolved = path.resolve(strict=True)
    with resolved.open("rb") as binary:
        before = os.fstat(binary.fileno())
        digest = _sha256_handle(binary)
        with h5py.File(f"/proc/self/fd/{binary.fileno()}") as handle:
            if _HDF_SPEC_IDX not in handle:
                raise ValueError(f"spectrum HDF is missing {_HDF_SPEC_IDX!r}")
            spec_idx = np.asarray(handle[_HDF_SPEC_IDX])
        after = os.fstat(binary.fileno())
        observed_digest = _sha256_handle(binary)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ) or digest != observed_digest:
        raise ValueError(f"spectrum HDF changed while it was being read: {path}")
    if spec_idx.ndim != 1 or not np.issubdtype(spec_idx.dtype, np.integer):
        raise ValueError("spectrum HDF spec_idx must be a one-dimensional integer array")
    if len(np.unique(spec_idx)) != len(spec_idx):
        raise ValueError("spectrum HDF contains duplicate spec_idx values")
    identity: dict[str, object] = {
        "path": str(resolved),
        "sha256": digest,
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "spec_idx_dataset": _HDF_SPEC_IDX,
        "spec_idx_count": len(spec_idx),
    }
    return spec_idx, identity


def certify_prediction_population(
    predictions: pd.DataFrame,
    prediction_csv: str | Path,
    spectrum_hdf: str | Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """Check that the rank-zero predictions cover every spectrum in the source HDF.

    Parameters
    ----------
    predictions : pandas.DataFrame
        Parsed prediction rows after numeric identifier validation.
    prediction_csv : str or pathlib.Path
        Source prediction CSV.
    spectrum_hdf : str or pathlib.Path
        Complete source spectrum HDF.

    Returns
    -------
    tuple[dict[str, object], dict[str, object]]
        Spectrum-HDF identity and completion evidence for embedded result metadata.
    """
    prediction_path = Path(prediction_csv)
    hdf_path = Path(spectrum_hdf)
    prediction_stem = _acquisition_stem(prediction_path, ".csv")
    hdf_stem = _acquisition_stem(hdf_path, ".hdf")
    if prediction_stem != hdf_stem:
        raise ValueError(
            f"prediction CSV and spectrum HDF acquisition stems do not match: {prediction_stem!r} != {hdf_stem!r}"
        )
    rank_zero = predictions.loc[predictions["beam_rank"].eq(0)] if "beam_rank" in predictions else predictions
    prediction_ids = rank_zero["spec_idx"].to_numpy(dtype=np.int64)
    hdf_ids, hdf_identity = _read_hdf_spec_idx(hdf_path)
    prediction_id_set = set(prediction_ids)
    hdf_id_set = set(hdf_ids)
    missing_prediction_ids = hdf_id_set - prediction_id_set
    if missing_prediction_ids:
        raise ValueError(
            f"prediction spec_idx population does not cover {len(missing_prediction_ids)} source-HDF spectra"
        )
    prediction_only_ids = prediction_id_set - hdf_id_set
    prediction_only_rows = rank_zero["spec_idx"].isin(prediction_only_ids)
    prediction_only_sequences = rank_zero.loc[
        prediction_only_rows,
        "peptide_prediction_detokenized_unmodified",
    ]
    searchable_prediction_only = prediction_only_sequences.map(
        lambda value: _SUPPORTED_SEQUENCE.fullmatch(normalize_il(value)) is not None
    )
    if searchable_prediction_only.any():
        raise ValueError("searchable prediction spec_idx values are absent from the source spectrum HDF")
    evidence: dict[str, object] = {
        "completion_verified": True,
        "method": "source_spectrum_hdf",
        "expected_spec_idx_count": len(hdf_ids),
        "rank_zero_spec_idx_count": len(prediction_ids),
        "prediction_only_unsearchable_spec_idx": sorted(int(spec_idx) for spec_idx in prediction_only_ids),
    }
    return hdf_identity, evidence
