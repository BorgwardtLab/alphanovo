"""Deterministic reference partitions around the same complete screening engine."""

import atexit
import hashlib
import json
import sqlite3
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path

from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.reinjection_cohort import screen_cohort
from experiments.metaproteomics_explorations.validation import require as _require

_OPEN: dict[str, tuple[screen.ReferenceIndex, list[dict]]] = {}
_CONTEXTS = ExitStack()


def _record(path: Path, payload: dict) -> None:
    with path.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _physical_state(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"inode": stat.st_ino, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def _validate_published_parts(metadata: dict) -> None:
    for part in metadata["partitions"]:
        identity = part["index"]
        expected = part["physical_state"]
        if (
            expected["size"] != identity["size"]
            or expected["mtime_ns"] != identity["mtime_ns"]
            or _physical_state(Path(identity["path"])) != expected
        ):
            raise ValueError(f"Reference index identity changed: {identity['path']}")


def prepare_partitions(fasta_path: Path, destination: Path, shards: int) -> dict:
    """Partition every original FASTA record once, preserving its bytes and ID.

    Parameters
    ----------
    fasta_path : Path
        Common frozen baseline FASTA.
    destination : Path
        Already reserved stage directory. Scientific outputs must not exist.
    shards : int
        Number of deterministic record-ordinal modulo partitions.

    Returns
    -------
    dict
        Input identity, record counts and identities of every emitted partition.
    """
    _require(not shards < 1, "Reference partition count must be positive")
    original = dda._file_identity(fasta_path)
    paths = [destination / f"reference_{shard:05d}.faa" for shard in range(shards)]
    counts = [0] * shards
    digest = hashlib.sha256()
    records = 0
    active = None
    with ExitStack() as stack:
        outputs = [stack.enter_context(path.open("xb")) for path in paths]
        with fasta_path.open("rb") as source:
            for line in source:
                digest.update(line)
                if line.startswith(b">"):
                    active = records % shards
                    records += 1
                    counts[active] += 1
                if active is None:
                    _require(not line.strip(), "Nonblank FASTA content before its first record")
                else:
                    outputs[active].write(line)
    _require(records and digest.hexdigest() == original["sha256"], "Empty or concurrently changed reference input")
    payload = {
        "status": "complete",
        "input": original,
        "shards": shards,
        "records": records,
        "partition_rule": "zero-based original FASTA record ordinal modulo shards",
        "partitions": [
            {"shard": shard, "records": counts[shard], "fasta": dda._file_identity(path)}
            for shard, path in enumerate(paths)
        ],
        "producer": dda._file_identity(Path(__file__)),
    }
    _record(destination / "PARTITIONS.json", payload)
    return payload


def build_partition(
    partition_manifest: Path, shard: int, destination: Path, settings: screen.ScreenSettings, *, native_digest: Path
) -> dict:
    """Build one exclusive SQLite index with the unchanged package-derived engine."""
    partitioning = json.loads(partition_manifest.read_text())
    _require(
        partitioning["status"] == "complete" and 0 <= shard < partitioning["shards"],
        "Invalid or incomplete reference partition manifest",
    )
    part = partitioning["partitions"][shard]
    _require(part["shard"] == shard, "Reference partition ordering changed")
    dda._validate_file_identity(part["fasta"], "reference partition")
    metadata = screen.build_reference_index(
        [Path(part["fasta"]["path"])], destination, settings, native_digest=native_digest
    )
    _require(metadata["proteins"] == part["records"], "Reference index did not consume every assigned FASTA record")
    return metadata


def merge_partitions(partition_manifest: Path, index_root: Path, settings: screen.ScreenSettings) -> Path:
    """Publish aggregate coverage only after all independently completed indexes agree.

    Each ``partitions/N/COMPLETE.json`` must have ``binding.partitioning``,
    ``binding.settings``, ``binding.shard``, ``coverage`` and ``outputs.index``.
    """
    partitioning = json.loads(partition_manifest.read_text())
    partition_identity = dda._file_identity(partition_manifest)
    _require(partitioning["status"] == "complete", "Reference partition preparation is incomplete")
    parts = []
    for shard in range(partitioning["shards"]):
        path = index_root / "partitions" / str(shard) / "COMPLETE.json"
        value = json.loads(path.read_text())
        _require(
            value["binding"]["partitioning"] == partition_identity
            and value["binding"]["settings"] == asdict(settings)
            and (value["binding"]["shard"] == shard),
            "Reference shard belongs to different inputs, settings or partition",
        )
        identity = value["outputs"]["index"]
        physical_state = _physical_state(Path(identity["path"]))
        dda._validate_file_identity(identity, "completed reference index partition")
        with closing(sqlite3.connect(f"file:{identity['path']}?mode=ro", uri=True)) as db:
            record = db.execute("SELECT value FROM metadata WHERE key='completion'").fetchone()
        _require(record is not None, "Reference partition has no committed scientific completion")
        metadata = json.loads(record[0])
        _require(
            metadata == value["coverage"]
            and metadata["status"] == "complete"
            and (metadata["settings"] == asdict(settings))
            and (
                metadata["inputs"]
                == [{key: partitioning["partitions"][shard]["fasta"][key] for key in ("path", "size", "sha256")}]
            )
            and (metadata["proteins"] == partitioning["partitions"][shard]["records"]),
            "Reference partition coverage or physical input differs",
        )
        _require(
            _physical_state(Path(identity["path"])) == physical_state,
            "Reference index changed during full digest validation",
        )
        parts.append(
            {
                "shard": shard,
                "index": identity,
                "metadata": metadata,
                "completion": dda._file_identity(path),
                "physical_state": physical_state,
            }
        )
    _require(
        not any(part["metadata"]["native_digest"] != parts[0]["metadata"]["native_digest"] for part in parts),
        "Reference partitions use different native digestion definitions",
    )
    metadata = {
        "status": "complete",
        "inputs": [partitioning["input"]],
        "settings": asdict(settings),
        "native_digest": parts[0]["metadata"]["native_digest"],
        "proteins": sum(part["metadata"]["proteins"] for part in parts),
        "occurrences": sum(part["metadata"]["occurrences"] for part in parts),
        "nonstandard_proteins": sum(part["metadata"]["nonstandard_proteins"] for part in parts),
        "excluded_nonstandard_intervals": sum(part["metadata"]["excluded_nonstandard_intervals"] for part in parts),
        "declared_alphabet": parts[0]["metadata"]["declared_alphabet"],
        "unsupported_reference_residues": sorted(
            {residue for part in parts for residue in part["metadata"]["unsupported_reference_residues"]}
        ),
        "partitions": parts,
        "partitioning": partition_identity,
        "producer": dda._file_identity(Path(__file__)),
    }
    _require(
        metadata["proteins"] == partitioning["records"],
        "Aggregate reference coverage differs from the frozen baseline",
    )
    path = index_root / "reference.json"
    if path.exists():
        _require(
            json.loads(path.read_text()) == metadata,
            "Existing aggregate reference proof differs from current completed partitions",
        )
        return path
    _record(path, metadata)
    return path


def reference_metadata(path: Path) -> dict:
    """Read aggregate coverage; physical shard validation occurs on first use."""
    value = screen.reference_index_metadata(path)
    dda._validate_file_identity(value["partitioning"], "reference partition coverage")
    partitioning = json.loads(Path(value["partitioning"]["path"]).read_text())
    _require(
        partitioning["status"] == "complete"
        and len(value["partitions"]) == partitioning["shards"]
        and (value["proteins"] == partitioning["records"])
        and (value["inputs"] == [partitioning["input"]]),
        "Reference partitions do not cover the frozen baseline",
    )
    _require(
        not any(
            part["metadata"]["status"] != "complete" or part["metadata"]["settings"] != value["settings"]
            for part in value["partitions"]
        ),
        "Reference partition scientific coverage differs",
    )
    return value


def _close_indexes() -> None:
    try:
        _CONTEXTS.close()
    finally:
        _OPEN.clear()


atexit.register(_close_indexes)


def _opened(path: Path) -> screen.ReferenceIndex:
    key = str(path.resolve())
    if key not in _OPEN:
        metadata = reference_metadata(path)
        identities = [dda._file_identity(path), metadata["partitioning"]]
        identities.extend(part["completion"] for part in metadata["partitions"])
        identities.extend(part["fragment_completion"] for part in metadata["partitions"] if "fragment_index" in part)
        identities.extend(part["catalog_completion"] for part in metadata["partitions"] if "catalog" in part)
        for identity in identities:
            dda._validate_file_identity(identity, "reference partition consumer")
        _validate_published_parts(metadata)
        with ExitStack() as opening:
            reader = opening.enter_context(screen.ReferenceIndex(path, immutable=True))
            _validate_published_parts(metadata)
            for connection in reader.connections:
                connection.execute("PRAGMA cache_size=-8192")
            _CONTEXTS.enter_context(opening.pop_all())
            _OPEN[key] = (reader, identities)
    return _OPEN[key][0]


def screen_complete_cohort(
    observations: list[screen.ScreenObservation],
    path: Path,
    settings: screen.ScreenSettings | None = None,
) -> tuple[list[dict], dict]:
    """Screen independently owned observations through a complete shared catalog.

    Parameters
    ----------
    observations : list of ScreenObservation
        Owned source spectra, preferably contiguous in native neutral mass.
    path : Path
        Complete reference descriptor binding every occurrence index and catalog.
    settings : ScreenSettings or None
        Frozen settings; omitted settings come directly from the reference.

    Returns
    -------
    tuple of list of dict and dict
        Scientific results in input order and computational resource counters.

    Notes
    -----
    Call ``finalize_reference`` before publishing the consuming stage.
    """
    reference = _opened(path)
    selected = screen.ScreenSettings(**reference.metadata["settings"]) if settings is None else settings
    _require(asdict(selected) == reference.metadata["settings"], "Cohort settings differ from the complete reference")
    return screen_cohort(observations, reference, selected)


def finalize_reference(path: Path) -> None:
    """Validate inputs and exit every cached reader before stage publication.

    Parameters
    ----------
    path : Path
        Consumed reference index, opened for validation if no observation queried it.

    Notes
    -----
    This terminal process-cache barrier closes all cached reference contexts.
    Small-file identity and context-exit failures propagate to the publisher.
    """
    try:
        _opened(path)
        for _, identities in _OPEN.values():
            for identity in identities:
                dda._validate_file_identity(identity, "completed reference consumer")
    finally:
        _close_indexes()


def screen_reference(
    observation: screen.ScreenObservation, path: Path, settings: screen.ScreenSettings, *, deadline: float | None = None
) -> dict:
    """Screen the union of every shard with one owner-specific source interpretation."""
    return _opened(path).screen(observation, settings, deadline=deadline)


def screen_complete_reference(
    observation: screen.ScreenObservation, path: Path, settings: screen.ScreenSettings, *, deadline: float | None = None
) -> dict:
    """Screen full frozen chemistry, retaining package rewrites as separate evidence.

    Parameters
    ----------
    observation : ScreenObservation
        Independently owned source form and measured spectrum.
    path : Path
        Composite index with digest-validated, immutable physical partitions.
    settings : ScreenSettings
        Frozen index and screening settings.
    deadline : float | None
        Absolute monotonic deadline; interrupted work is not reference absence.

    Returns
    -------
    dict
        Full-chemistry witnesses, explicit coverage and separate package fields.
    """
    return _opened(path).screen(observation, settings, deadline=deadline, full_chemistry=True)
