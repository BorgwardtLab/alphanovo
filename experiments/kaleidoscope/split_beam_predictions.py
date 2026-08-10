"""Split a multi-candidate prediction CSV into one file per beam rank.

Kaleidoscope searches one PSM per spectrum. This script therefore splits the ten candidates into
independent searches rather than weakening the spectrum-level target-versus-decoy accounting.
Recombining the searches gives every candidate a target/decoy verdict for beam competition.

Each slice is relabelled ``beam_rank = 0`` because the pipeline requires one rank-zero row for every
spectrum. The original rank is preserved in ``source_beam_rank`` for recombination.
"""

import json
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.prediction_provenance import (
    content_file_identity,
    prediction_provenance_path,
    publish_prediction_csv,
)
from kaleidoscope.prediction_validation import validate_prediction_provenance
from kaleidoscope.run_contract import is_safe_sample_id

app = typer.Typer(add_completion=False)


def _validate_stem(stem: str) -> str:
    if not is_safe_sample_id(stem):
        raise ValueError(f"stem must be one safe, nonempty basename: {stem!r}")
    posix = PurePosixPath(stem)
    windows = PureWindowsPath(stem)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        raise ValueError(f"stem must be one basename, not an absolute path: {stem!r}")
    if len(posix.parts) != 1 or len(windows.parts) != 1:
        raise ValueError(f"stem must be one basename without path components: {stem!r}")
    return stem


def _rank_target(out_dir: Path, rank: int, stem: str) -> Path:
    resolved_root = out_dir.resolve(strict=True)
    destination = resolved_root / f"rank{rank:02d}"
    destination.mkdir(exist_ok=True)
    if destination.is_symlink():
        raise ValueError(f"rank directory must not be a symbolic link: {destination}")
    resolved_destination = destination.resolve(strict=True)
    if not resolved_destination.is_dir() or resolved_destination.parent != resolved_root:
        raise ValueError(f"rank directory escapes the split root: {destination}")
    target = destination / f"{stem}_predictions.csv"
    if target.parent.resolve(strict=True) != resolved_destination:
        raise ValueError(f"prediction target parent is not its resolved rank directory: {target}")
    if target.resolve(strict=False).parent != resolved_destination:
        raise ValueError(f"prediction target escapes its resolved rank directory: {target}")
    return target


def _load_source_provenance(
    predictions: Path,
    spectrum_hdf: Path,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    prediction_identity = content_file_identity(predictions)
    spectrum_hdf_identity = content_file_identity(spectrum_hdf)
    provenance_path = prediction_provenance_path(predictions)
    before = content_file_identity(provenance_path)
    validate_prediction_provenance(predictions, prediction_identity, spectrum_hdf_identity)
    payload = json.loads(provenance_path.read_text(encoding="utf-8"))
    after = content_file_identity(provenance_path)
    if before != after:
        raise ValueError(f"prediction provenance changed while it was being read: {provenance_path}")
    if not isinstance(payload, dict):
        raise TypeError(f"prediction provenance must contain an object: {provenance_path}")
    return payload, prediction_identity, spectrum_hdf_identity


def _validate_rank_population(frame: pd.DataFrame, predictions: Path) -> tuple[int, ...]:
    required = {"beam_rank", "spec_idx"}
    missing_columns = sorted(required.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"{predictions} is missing required columns: {missing_columns}")
    numeric_ranks = pd.to_numeric(frame["beam_rank"], errors="raise")
    if len(frame) == 0 or not np.isfinite(numeric_ranks.to_numpy()).all():
        raise ValueError(f"{predictions} has no finite beam ranks")
    if not numeric_ranks.eq(np.floor(numeric_ranks)).all():
        raise ValueError(f"{predictions} has non-integral beam ranks")
    if numeric_ranks.lt(0).any() or numeric_ranks.gt(99).any():
        raise ValueError(f"{predictions} has beam ranks outside 0..99")
    if frame["spec_idx"].isna().any():
        raise ValueError(f"{predictions} has missing spectrum identifiers")
    frame["beam_rank"] = numeric_ranks.astype(np.int64)

    spectra = frame["spec_idx"].nunique()
    ranks = tuple(int(rank) for rank in sorted(frame["beam_rank"].unique()))
    for rank in ranks:
        rank_spec_idx = frame.loc[frame["beam_rank"].eq(rank), "spec_idx"]
        covered = rank_spec_idx.nunique()
        if covered != spectra:
            raise ValueError(f"rank {rank} covers {covered} of {spectra} spectra")
        if rank_spec_idx.duplicated().any():
            raise ValueError(f"rank {rank} has more than one row for some spectrum")
    return ranks


def split_predictions(predictions: Path, spectrum_hdf: Path, out_dir: Path, stem: str) -> tuple[Path, ...]:
    """Write atomic, provenance-certified prediction CSVs by beam rank.

    Parameters
    ----------
    predictions : pathlib.Path
        Multi-candidate prediction CSV.
    spectrum_hdf : pathlib.Path
        Spectrum HDF bound by the source prediction provenance.
    out_dir : pathlib.Path
        Parent directory for per-rank directories.
    stem : str
        Safe basename used for every slice.

    Returns
    -------
    tuple[pathlib.Path, ...]
        Written prediction CSV paths ordered by source beam rank.
    """
    safe_stem = _validate_stem(stem)
    source_provenance, source_prediction_csv, spectrum_hdf_identity = _load_source_provenance(
        predictions,
        spectrum_hdf,
    )
    frame = pd.read_csv(predictions)
    if content_file_identity(predictions) != source_prediction_csv:
        raise ValueError(f"prediction CSV changed while it was being split: {predictions}")
    ranks = _validate_rank_population(frame, predictions)
    split_implementation = content_file_identity(Path(__file__))
    out_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for rank in ranks:
        slice_ = frame.loc[frame["beam_rank"].eq(rank)].copy()
        slice_["source_beam_rank"] = rank
        slice_["beam_rank"] = 0
        target = _rank_target(out_dir, rank, safe_stem)
        payload = dict(source_provenance)
        payload.pop("prediction_csv", None)
        payload["derivation"] = {
            "source_prediction_csv": source_prediction_csv,
            "source_beam_rank": rank,
            "split_implementation": split_implementation,
        }
        publish_prediction_csv(slice_, target, payload, index=False)
        target_identity = content_file_identity(target)
        validate_prediction_provenance(target, target_identity, spectrum_hdf_identity)
        written.append(target)
        logger.info(f"wrote {target} ({len(slice_)} rows)")
    return tuple(written)


@app.command()
def main(
    predictions: Path = typer.Option(..., help="Multi-candidate prediction CSV to split."),
    spectrum_hdf: Path = typer.Option(..., help="Spectrum HDF bound by the source provenance."),
    out_dir: Path = typer.Option(..., help="Directory to write per-rank CSVs into."),
    stem: str = typer.Option(..., help="Run stem; each slice is written as <stem>_predictions.csv."),
) -> None:
    """Write provenance-certified prediction CSVs by beam rank."""
    split_predictions(predictions, spectrum_hdf, out_dir, stem)


if __name__ == "__main__":
    app()
