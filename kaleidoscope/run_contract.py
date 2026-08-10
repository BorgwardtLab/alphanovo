"""What a published run is made of: its artifact names, its input identities, its request.

A ``kaleidoscope run`` output directory is immutable and every Parquet file in it embeds one
contract naming the artifacts beside it, the content identity of every input the run read, and the
parameters the search used. Those definitions live here rather than in :mod:`kaleidoscope.pipeline`
so that cohort calibration and cohort attribution can bind a finished run without importing the
code that produced it.

Two identity strengths are published, and they are not interchangeable. ``file_identity`` records
only what a stat call can see and is used where a path is merely declared, such as a cohort
manifest row. ``content_file_identity`` and ``content_file_snapshot`` additionally hash the bytes;
the snapshot form also holds the input open for the whole time it is parsed and refuses the run if
the inode it was bound to changes.
"""

import hashlib
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from alphanovo.utils import prediction_provenance
from kaleidoscope.work_units import TARGET_UNIT_COST, VARIANT_ANCHORS_PER_UNIT

RUN_PARQUET_FILES = (
    "psm_results.parquet",
    "psm_mappings.parquet",
    "provenance.parquet",
    "airr_null_scores.parquet",
)
RUN_CSV_FILES = (
    "peptide_candidates.csv",
    "mapping_summary.csv",
    "category_split.csv",
    "category_summary.csv",
)
RUN_RESULT_FILES = frozenset((*RUN_PARQUET_FILES, *RUN_CSV_FILES))

# A sample label names a directory, a Parquet column value and a CSV cell. Whitespace and path
# components make the first two ambiguous; a leading formula character makes the third executable
# when a reviewer opens the CSV in a spreadsheet.
_SAMPLE_ID_BODY = re.compile(r"[^\s/\\]+")
_SPREADSHEET_FORMULA_PREFIXES = "=+-@"


def is_safe_sample_id(value: object) -> bool:
    """Report whether a sample label can be published without escaping.

    Parameters
    ----------
    value : object
        Candidate sample label.

    Returns
    -------
    bool
        ``True`` for a non-empty printable string that holds no whitespace, no path separator, no
        relative path component, and no leading ``=``, ``+``, ``-`` or ``@``.
    """
    return (
        isinstance(value, str)
        and _SAMPLE_ID_BODY.fullmatch(value) is not None
        and value.isprintable()
        and value[0] not in _SPREADSHEET_FORMULA_PREFIXES
        and value not in {os.curdir, os.pardir}
    )


def file_identity(path: str | Path | None) -> dict[str, object] | None:
    """Return a stable local-file identity for a run input.

    Parameters
    ----------
    path : str or pathlib.Path or None
        Input file. ``None`` records that the optional track was not searched.

    Returns
    -------
    dict[str, object] or None
        Resolved path, byte length, and nanosecond modification time, or ``None``.
    """
    if path is None:
        return None
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def content_file_identity(path: str | Path | None) -> dict[str, object] | None:
    """Return content identity for an optional run input.

    Parameters
    ----------
    path : str, pathlib.Path, or None
        File to identify. ``None`` records an absent optional input.

    Returns
    -------
    dict[str, object] or None
        Absolute path, size, nanosecond modification time, and SHA-256 digest, or ``None``.
    """
    if path is None:
        return None
    return prediction_provenance.content_file_identity(path)


def artifact_identity(path: Path) -> dict[str, int | str]:
    """Return the published identity of one file this run just wrote.

    Parameters
    ----------
    path : pathlib.Path
        Staged output file.

    Returns
    -------
    dict[str, int or str]
        SHA-256 digest and byte length. No path, because a published artifact is identified by the
        result directory that carries it.
    """
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"sha256": digest, "size": path.stat().st_size}


def _rewound_digest(handle: BinaryIO) -> str:
    """Digest a whole open file and leave it positioned at its start."""
    handle.seek(0)
    digest = hashlib.file_digest(handle, "sha256").hexdigest()
    handle.seek(0)
    return digest


@contextmanager
def content_file_snapshot(
    path: str | Path | None,
) -> Iterator[tuple[str | None, dict[str, object] | None]]:
    """Bind a parser path and identity to one open, unchanged input inode.

    Parameters
    ----------
    path : str, pathlib.Path, or None
        Uncompressed input path, or ``None`` for an absent optional input.

    Yields
    ------
    tuple[str or None, dict[str, object] or None]
        File-descriptor path for parsing and its content identity.

    Raises
    ------
    ValueError
        If the input is compressed, or if the open input changes before the context exits.
    """
    if path is None:
        yield None, None
        return
    resolved = Path(path).resolve(strict=True)
    if resolved.suffix.lower() == ".gz":
        raise ValueError("Kaleidoscope run inputs must be uncompressed for snapshot-bound parsing")
    handle = resolved.open("rb")
    before = os.fstat(handle.fileno())
    expected_digest = _rewound_digest(handle)
    identity: dict[str, object] = {
        "path": str(resolved),
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "sha256": expected_digest,
    }
    try:
        yield f"/proc/self/fd/{handle.fileno()}", identity
    finally:
        after = os.fstat(handle.fileno())
        observed_digest = _rewound_digest(handle)
        handle.close()
        if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ) or observed_digest != expected_digest:
            raise ValueError(f"run input changed while it was being processed: {resolved}")


def build_search_request(  # noqa: PLR0913
    sample: str,
    request_inputs: dict[str, object],
    implementation_identity: dict[str, object],
    bag_min_seed: int,
    ig_min_len: int,
    min_len: int,
    max_len: int,
    variant_sample: str | None,
    q_cutoff: float,
    window_size: int,
) -> dict[str, object]:
    """Collect everything that determines what a run searches and how.

    A separate step because the digest of this object is the run's identity: two runs with the
    same digest read the same inputs with the same code and the same parameters. Anything that
    can change a result has to appear here, so it is assembled in one place rather than
    accumulated across the pipeline.

    Parameters
    ----------
    sample : str
        Stable mass-spectrometry sample label.
    request_inputs : dict[str, object]
        Content identity of every input file, including absent optional ones.
    implementation_identity : dict[str, object]
        Identity of the loaded search implementation.
    bag_min_seed : int
        Minimum exact anchor for the extra bag-order search.
    ig_min_len, min_len, max_len : int
        AIRR and genomic peptide length bounds.
    variant_sample : str or None
        Variant-source sample identity.
    q_cutoff : float
        Inclusive spectrum-level Q-value cutoff.
    window_size : int
        Genomic bases per parallel work unit.

    Returns
    -------
    dict[str, object]
        Digestible description of the request.
    """
    return {
        "sample": sample,
        "inputs": request_inputs,
        "search_implementation": implementation_identity,
        "parameters": {
            "bag_min_seed": bag_min_seed,
            "ig_min_len": ig_min_len,
            "max_len": max_len,
            "min_len": min_len,
            "variant_sample": variant_sample,
            "q_cutoff": q_cutoff,
            "work_units": {
                "reference_bases": window_size,
                "transcript_target_cost": TARGET_UNIT_COST,
                "variant_anchors": VARIANT_ANCHORS_PER_UNIT,
                "same_position_variants_atomic": True,
            },
        },
    }
