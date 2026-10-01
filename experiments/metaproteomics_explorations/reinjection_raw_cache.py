"""Exact, acquisition-bound raw-spectrum storage for independently owned queries."""

import ast
import hashlib
import inspect
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import numpy as np

from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_spectra as spectra
from experiments.metaproteomics_explorations.validation import require as _require

_VALIDATED: dict[str, tuple[dict, dict]] = {}


def scientific_producer_paths() -> list[str]:
    """Bind the reused native scan/precursor parser as well as its adapters."""
    return [str(Path(path).resolve()) for path in (spectra.__file__, __file__, inspect.getfile(spectra.MzMLParser))]


def _scan_digest(scans: set[int]) -> str:
    _require(
        not any(type(scan) is not int or scan < 1 for scan in scans),
        "Requested native scan numbers must be positive integers",
    )
    return hashlib.sha256(json.dumps(sorted(scans), separators=(",", ":")).encode()).hexdigest()


def build_cache(mzml: Path, scans: set[int], destination: Path) -> dict:
    """Persist exact selected arrays only after validating the complete acquisition.

    The caller reserves the stage and publishes the returned coverage plus the
    physical database identity. A failed read leaves no SQLite completion record.
    Cached arrays retain their original dtype, byte order, values and peak order.
    """
    if destination.exists():
        raise FileExistsError(destination)
    digest = _scan_digest(scans)
    source = dda._file_identity(mzml)
    producers = [dda._file_identity(Path(path)) for path in scientific_producer_paths()]
    count = peaks = 0
    with closing(sqlite3.connect(destination)) as db:
        db.executescript("""PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
            CREATE TABLE spectra(scan INTEGER PRIMARY KEY, native_id TEXT NOT NULL,
                ordinal INTEGER NOT NULL UNIQUE, precursor_mz REAL NOT NULL, charge INTEGER NOT NULL,
                mz_dtype TEXT NOT NULL, intensity_dtype TEXT NOT NULL,
                peak_mz BLOB NOT NULL, peak_intensity BLOB NOT NULL);
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);""")
        for row in spectra.read_observations(mzml, scans):
            mz = np.ascontiguousarray(row["peak_mz"])
            intensity = np.ascontiguousarray(row["peak_intensity"])
            db.execute(
                "INSERT INTO spectra VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    row["scan"],
                    row["native_id"],
                    row["ordinal"],
                    row["precursor_mz"],
                    row["charge"],
                    mz.dtype.str,
                    intensity.dtype.str,
                    memoryview(mz),
                    memoryview(intensity),
                ),
            )
            count += 1
            peaks += len(mz)
            if count % 512 == 0:
                db.commit()
        _require(count == len(scans), "Raw cache did not cover every requested native scan")
        dda._validate_file_identity(source, "raw cache acquisition after complete traversal")
        for identity in producers:
            dda._validate_file_identity(identity, "raw cache producer after complete traversal")
        metadata = {
            "status": "complete",
            "source": source,
            "producers": producers,
            "scan_digest": digest,
            "observations": count,
            "peaks": peaks,
            "representation": "Original native dtype and byte order, unfiltered peak order; no mass correction",
        }
        db.execute("INSERT INTO metadata VALUES ('completion',?)", (json.dumps(metadata, sort_keys=True),))
        db.commit()
    return metadata


def physical_state(path: Path) -> dict:
    """Portable shared-file identity; device IDs are local to each worker."""
    value = path.stat()
    return {"inode": value.st_ino, "size": value.st_size, "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns}


def validate_cache_binding(cache: Path, expected: dict, *, producer_equivalence: Path | None = None) -> dict:
    """Globally hash cache/source once and bind unchanged extraction semantics.

    An equivalence boundary may preserve an older immutable cache only when its
    actual historical helper identity and unchanged extraction-function ASTs
    match. Consumer code is always bound to its current producer identities.
    Current scientific validation must additionally exercise native-byte parity.
    """
    _require(expected["path"] == str(cache.resolve()), "Raw cache identity belongs to another physical file")
    before = physical_state(cache)
    dda._validate_file_identity(expected, "raw spectrum cache")
    with closing(sqlite3.connect(f"file:{cache.resolve()}?mode=ro&immutable=1", uri=True)) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='completion'").fetchone()
        _require(row is not None, "Raw cache acquisition traversal did not complete")
        metadata = json.loads(row[0])
        count = db.execute("SELECT count(*) FROM spectra").fetchone()[0]
    _require(physical_state(cache) == before, "Raw cache identity changed during global validation")
    required = set(scientific_producer_paths())
    _require(
        metadata["status"] == "complete"
        and metadata["observations"] == count
        and ({item["path"] for item in metadata["producers"]} == required),
        "Raw cache has incompatible producer or acquisition coverage",
    )
    current = [dda._file_identity(Path(path)) for path in scientific_producer_paths()]
    current_by_path = {item["path"]: item for item in current}
    equivalence_identity = None
    for historical in metadata["producers"]:
        if historical == current_by_path[historical["path"]]:
            continue
        _require(
            historical["path"] == str(Path(__file__).resolve()) and producer_equivalence is not None,
            "Raw cache producer identity changed without extraction equivalence",
        )
        boundary = json.loads(producer_equivalence.read_text())
        _require(
            boundary["producer_before"] == historical,
            "Raw cache extraction equivalence names another historical producer",
        )
        nodes = {
            node.name: node
            for node in ast.parse(Path(__file__).read_text()).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for name in ("build_cache", "_scan_digest", "scientific_producer_paths"):
            digest = hashlib.sha256(ast.dump(nodes[name], include_attributes=False).encode()).hexdigest()
            if digest != boundary["functions"][name]:
                raise ValueError(f"Raw cache extraction behavior changed: {name}")
        equivalence_identity = dda._file_identity(producer_equivalence)
    identities = [metadata["source"], *current]
    if equivalence_identity is not None:
        identities.append(equivalence_identity)
    states = [{"identity": expected, "state": before}]
    for identity in identities:
        path = Path(identity["path"])
        state = physical_state(path)
        dda._validate_file_identity(identity, "globally validated raw cache acquisition/producer")
        _require(physical_state(path) == state, "Raw cache input identity changed during global SHA256 validation")
        states.append({"identity": identity, "state": state})
    return {
        "cache": expected,
        "metadata": metadata,
        "physical_states": states,
        "current_producers": current,
        "producer_equivalence": equivalence_identity,
    }


def _validate_binding_states(binding: dict) -> None:
    for item in binding["physical_states"]:
        if physical_state(Path(item["identity"]["path"])) != item["state"]:
            raise ValueError(f"Raw cache input identity changed: {item['identity']['path']}")


def cache_metadata(cache: Path, expected: dict, *, validated_binding: dict | None = None) -> dict:
    """Validate explicit globally hashed evidence with cheap immutable-file guards."""
    key = str(cache.resolve())
    _require(expected["path"] == key, "Raw cache identity belongs to another physical file")
    if key not in _VALIDATED:
        binding = validated_binding if validated_binding is not None else validate_cache_binding(cache, expected)
        _require(binding["cache"] == expected, "Global raw cache binding belongs to another physical file")
        identities = [item["identity"] for item in binding["physical_states"]]
        _require(
            expected in identities
            and binding["metadata"]["source"] in identities
            and ({item["path"] for item in binding["current_producers"]} == set(scientific_producer_paths()))
            and (not any(item not in identities for item in binding["current_producers"])),
            "Global raw cache binding omits an acquisition or scientific producer",
        )
        _validate_binding_states(binding)
        with closing(sqlite3.connect(f"file:{key}?mode=ro&immutable=1", uri=True)) as db:
            row = db.execute("SELECT value FROM metadata WHERE key='completion'").fetchone()
        _require(
            row is not None and json.loads(row[0]) == binding["metadata"],
            "Global raw cache binding disagrees with committed physical metadata",
        )
        _VALIDATED[key] = (binding["metadata"], binding)
    metadata, binding = _VALIDATED[key]
    _require(
        binding["cache"] == expected and (validated_binding is None or validated_binding == binding),
        "Previously validated raw cache identity changed",
    )
    _validate_binding_states(binding)
    return metadata


def read_cached(
    cache: Path, scans: set[int], *, expected: dict, validated_binding: dict | None = None
) -> Iterator[dict]:
    """Yield only requested owners, in acquisition order, using indexed point reads.

    The caller must exhaust this iterator and then validate_cache_unchanged before
    publishing completion. Query membership never comes from the cache population.
    Returned peak arrays are read-only views of the original byte representation.
    """
    _scan_digest(scans)
    cache_metadata(cache, expected, validated_binding=validated_binding)
    with closing(sqlite3.connect(f"file:{cache.resolve()}?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("CREATE TEMP TABLE requested(scan INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO requested VALUES (?)", ((scan,) for scan in scans))
        missing = db.execute(
            "SELECT requested.scan FROM requested LEFT JOIN spectra USING(scan) WHERE spectra.scan IS NULL LIMIT 1"
        ).fetchone()
        if missing is not None:
            raise ValueError(f"Requested native scan {missing[0]} is absent from the completed raw cache")
        count = 0
        for row in db.execute("""SELECT spectra.scan,native_id,ordinal,precursor_mz,charge,mz_dtype,
                                 intensity_dtype,peak_mz,peak_intensity
                                 FROM requested JOIN spectra USING(scan) ORDER BY ordinal"""):
            count += 1
            yield {
                "scan": row[0],
                "native_id": row[1],
                "ordinal": row[2],
                "precursor_mz": row[3],
                "charge": row[4],
                "peak_mz": np.frombuffer(row[7], dtype=np.dtype(row[5])),
                "peak_intensity": np.frombuffer(row[8], dtype=np.dtype(row[6])),
            }
        _require(count == len(scans), "Raw cache query coverage changed during traversal")


def validate_cache_unchanged(cache: Path) -> None:
    """Recheck physical cache, source and producers before accepting query results."""
    key = str(cache.resolve())
    _require(key in _VALIDATED, "Cannot complete a raw cache consumer that never validated its input")
    _validate_binding_states(_VALIDATED[key][1])
