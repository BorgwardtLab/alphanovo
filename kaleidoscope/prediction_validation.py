"""Validate prediction completeness against the source spectrum population."""

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

import h5py
import numpy as np
import pandas as pd

from alphanovo.utils.mass_equivalent import normalize_il
from alphanovo.utils.prediction_provenance import (
    PREDICTION_PROVENANCE_SCHEMA,
    canonical_json_digest,
    prediction_provenance_path,
)

_HDF_SPEC_IDX = "library/precursor_df/spec_idx"
_SUPPORTED_SEQUENCE = re.compile(r"[ACDEFGHIKMNPQRSTVWY]+")
_SHA256 = re.compile(r"[0-9a-f]{64}")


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


def _stat_identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _read_hdf_spec_idx(path: Path) -> tuple[np.ndarray, dict[str, object]]:
    """Read the spectrum identifiers from an HDF, rejecting a file that changes mid-read.

    One open file descriptor serves the whole read, and its inode and digest are compared before
    and after, so a file rewritten during the read is rejected rather than half-trusted.
    """
    resolved = path.resolve(strict=True)
    path_before = resolved.stat()
    if not stat.S_ISREG(path_before.st_mode):
        raise ValueError(f"spectrum HDF is not a regular file: {path}")
    with resolved.open("rb") as binary:
        before = os.fstat(binary.fileno())
        digest = _sha256_handle(binary)
        with h5py.File(f"/proc/self/fd/{binary.fileno()}") as handle:
            if _HDF_SPEC_IDX not in handle:
                raise ValueError(f"spectrum HDF is missing {_HDF_SPEC_IDX!r}")
            spec_idx = np.asarray(handle[_HDF_SPEC_IDX])
        after = os.fstat(binary.fileno())
        observed_digest = _sha256_handle(binary)
    path_after = resolved.stat()
    if _stat_identity(path_before) != _stat_identity(before):
        raise ValueError(f"spectrum HDF changed before it was read: {path}")
    if _stat_identity(before) != _stat_identity(after) or digest != observed_digest:
        raise ValueError(f"spectrum HDF changed while it was being read: {path}")
    if _stat_identity(before) != _stat_identity(path_after):
        raise ValueError(f"spectrum HDF changed after it was read: {path}")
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


def _read_provenance_snapshot(path: Path) -> tuple[dict[str, object], dict[str, object]]:
    """Read one provenance JSON from a stable inode and return its content identity."""
    resolved = path.resolve(strict=True)
    path_before = resolved.stat()
    if not stat.S_ISREG(path_before.st_mode):
        raise ValueError(f"prediction provenance file is not a regular file: {path}")
    with resolved.open("rb") as binary:
        before = os.fstat(binary.fileno())
        digest = _sha256_handle(binary)
        try:
            payload = json.loads(binary.read())
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"prediction provenance file is not valid JSON: {path}") from error
        after = os.fstat(binary.fileno())
        observed_digest = _sha256_handle(binary)
    path_after = resolved.stat()
    if _stat_identity(path_before) != _stat_identity(before):
        raise ValueError(f"prediction provenance file changed before it was read: {path}")
    if _stat_identity(before) != _stat_identity(after) or digest != observed_digest:
        raise ValueError(f"prediction provenance file changed while it was being read: {path}")
    if _stat_identity(before) != _stat_identity(path_after):
        raise ValueError(f"prediction provenance file changed after it was read: {path}")
    if not isinstance(payload, dict):
        raise TypeError(f"prediction provenance file must contain an object: {path}")
    identity: dict[str, object] = {
        "path": str(resolved),
        "sha256": digest,
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
    }
    return payload, identity


def _require_file_identity(value: object, label: str) -> dict[str, object]:
    required = {"path", "sha256", "size"}
    if not isinstance(value, Mapping) or set(value) not in (required, required | {"mtime_ns"}):
        raise TypeError(f"prediction provenance {label} identity has an invalid shape")
    if not isinstance(value["path"], str) or not value["path"]:
        raise TypeError(f"prediction provenance {label} identity has no path")
    if not isinstance(value["sha256"], str) or _SHA256.fullmatch(value["sha256"]) is None:
        raise TypeError(f"prediction provenance {label} identity has no SHA-256 digest")
    size = value["size"]
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise TypeError(f"prediction provenance {label} identity has no non-negative size")
    if "mtime_ns" in value:
        mtime_ns = value["mtime_ns"]
        if isinstance(mtime_ns, bool) or not isinstance(mtime_ns, int) or mtime_ns < 0:
            raise TypeError(f"prediction provenance {label} identity has an invalid modification time")
    return dict(value)


def _require_implementation_path(value: object, index: int) -> str:
    if not isinstance(value, str) or not value.endswith(".py"):
        raise TypeError(f"prediction provenance implementation files[{index}] has an invalid path")
    relative_path = PurePosixPath(value)
    if relative_path.is_absolute() or relative_path.as_posix() != value or ".." in relative_path.parts:
        raise ValueError(f"prediction provenance implementation path is not canonical: {value}")
    if value != "scripts/inference.py" and not value.startswith("alphanovo/"):
        raise ValueError(f"prediction provenance implementation path is outside inference sources: {value}")
    return value


def _require_implementation_file(value: object, index: int) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256", "size"}:
        raise TypeError(f"prediction provenance implementation files[{index}] has an invalid identity shape")
    path = _require_implementation_path(value["path"], index)
    digest = value["sha256"]
    size = value["size"]
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise TypeError(f"prediction provenance implementation files[{index}] has no SHA-256 digest")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise TypeError(f"prediction provenance implementation files[{index}] has no non-negative size")
    return {"path": path, "sha256": digest, "size": size}


def _require_implementation_manifest(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != {"sha256", "files"}:
        raise TypeError("prediction provenance implementation manifest must contain exactly sha256 and files")
    files = value["files"]
    if not isinstance(files, list) or not files:
        raise TypeError("prediction provenance implementation manifest files must be a non-empty list")
    checked_files = [_require_implementation_file(identity, index) for index, identity in enumerate(files)]
    paths = [identity["path"] for identity in checked_files]
    if paths != sorted(set(paths)):
        raise ValueError("prediction provenance implementation paths must be unique and sorted")
    if "scripts/inference.py" not in paths:
        raise ValueError("prediction provenance implementation manifest does not include scripts/inference.py")
    if value["sha256"] != canonical_json_digest(checked_files):
        raise ValueError("prediction provenance implementation manifest digest does not match its files")
    return {"sha256": value["sha256"], "files": checked_files}


def _require_split_derivation(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != {
        "source_prediction_csv",
        "source_beam_rank",
        "split_implementation",
    }:
        raise TypeError("prediction generation split derivation has an invalid shape")
    rank = value["source_beam_rank"]
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise TypeError("prediction generation source_beam_rank must be a non-negative integer")
    return {
        "source_prediction_csv": _require_file_identity(
            value["source_prediction_csv"],
            "split source prediction CSV",
        ),
        "source_beam_rank": rank,
        "split_implementation": _require_file_identity(
            value["split_implementation"],
            "split implementation",
        ),
    }


def validate_prediction_generation_identity(value: object) -> dict[str, object]:
    """Validate the generation identity embedded in a completed search run.

    Parameters
    ----------
    value : object
        Candidate prediction-generation identity.

    Returns
    -------
    dict[str, object]
        Canonical validated identity, including split derivation when present.
    """
    required = {
        "provenance_file",
        "checkpoint",
        "score_generation_config",
        "score_generation_config_sha256",
        "generation_implementation_manifest",
        "source_input_sha256",
    }
    if not isinstance(value, Mapping) or set(value) not in (required, required | {"derivation"}):
        raise TypeError("prediction generation identity has unexpected or missing fields")
    score_config = value["score_generation_config"]
    if not isinstance(score_config, Mapping):
        raise TypeError("prediction generation score configuration must be an object")
    score_config = dict(score_config)
    score_digest = value["score_generation_config_sha256"]
    if not isinstance(score_digest, str) or _SHA256.fullmatch(score_digest) is None:
        raise TypeError("prediction generation score configuration has no SHA-256 digest")
    if score_digest != canonical_json_digest(score_config):
        raise ValueError("prediction generation score configuration digest does not match its config")
    source_digests = value["source_input_sha256"]
    if (
        not isinstance(source_digests, list)
        or not source_digests
        or any(not isinstance(digest, str) or _SHA256.fullmatch(digest) is None for digest in source_digests)
        or source_digests != sorted(set(source_digests))
    ):
        raise TypeError("prediction generation source input digests must be a non-empty sorted SHA-256 list")
    identity: dict[str, object] = {
        "provenance_file": _require_file_identity(value["provenance_file"], "provenance file"),
        "checkpoint": _require_file_identity(value["checkpoint"], "checkpoint"),
        "score_generation_config": score_config,
        "score_generation_config_sha256": score_digest,
        "generation_implementation_manifest": _require_implementation_manifest(
            value["generation_implementation_manifest"]
        ),
        "source_input_sha256": list(source_digests),
    }
    if "derivation" in value:
        identity["derivation"] = _require_split_derivation(value["derivation"])
    return identity


def validate_prediction_provenance(
    prediction_csv: Path,
    prediction_identity: Mapping[str, object],
    spectrum_hdf_identity: Mapping[str, object],
) -> dict[str, object]:
    """Require provenance matching a prediction CSV and source HDF.

    Parameters
    ----------
    prediction_csv : pathlib.Path
        Prediction CSV whose provenance is required.
    prediction_identity : collections.abc.Mapping
        Stable identity of the prediction CSV.
    spectrum_hdf_identity : collections.abc.Mapping
        Stable identity of the source spectrum HDF.

    Returns
    -------
    dict[str, object]
        Validated generation identity for run contracts.
    """
    provenance_path = prediction_provenance_path(prediction_csv)
    if not provenance_path.is_file():
        raise ValueError(f"prediction CSV requires provenance file: {provenance_path}")
    payload, provenance_identity = _read_provenance_snapshot(provenance_path)
    if payload.get("schema") != PREDICTION_PROVENANCE_SCHEMA:
        raise ValueError(f"prediction provenance file has an unsupported schema: {provenance_path}")

    recorded_prediction = _require_file_identity(payload.get("prediction_csv"), "CSV")
    if any(recorded_prediction[key] != prediction_identity.get(key) for key in ("sha256", "size")):
        raise ValueError("prediction provenance does not identify the supplied prediction CSV")

    checkpoint = _require_file_identity(payload.get("checkpoint"), "checkpoint")
    if "generation_implementation" in payload:
        raise ValueError("prediction provenance contains the removed singular implementation identity")
    implementation = _require_implementation_manifest(payload.get("generation_implementation_manifest"))
    score_config = payload.get("score_generation_config")
    if not isinstance(score_config, Mapping):
        raise TypeError("prediction provenance score_generation_config must be an object")
    score_config_digest = payload.get("score_generation_config_sha256")
    if score_config_digest != canonical_json_digest(score_config):
        raise ValueError("prediction provenance score-generation config digest does not match its config")

    source_inputs = payload.get("source_inputs")
    if not isinstance(source_inputs, list) or not source_inputs:
        raise TypeError("prediction provenance source_inputs must be a non-empty list")
    source_identities = [
        _require_file_identity(identity, f"source_inputs[{index}]") for index, identity in enumerate(source_inputs)
    ]
    source_digests = sorted(identity["sha256"] for identity in source_identities)
    if spectrum_hdf_identity.get("sha256") not in source_digests:
        raise ValueError("prediction provenance does not bind the supplied spectrum HDF")

    generation: dict[str, object] = {
        "provenance_file": provenance_identity,
        "checkpoint": checkpoint,
        "score_generation_config": dict(score_config),
        "score_generation_config_sha256": score_config_digest,
        "generation_implementation_manifest": implementation,
        "source_input_sha256": source_digests,
    }
    if "derivation" in payload:
        generation["derivation"] = payload["derivation"]
    return validate_prediction_generation_identity(generation)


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
