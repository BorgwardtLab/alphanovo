"""Exact, acquisition-bound raw-spectrum storage for independently owned queries."""

import ast
import hashlib
import inspect
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import reinjection_spectra as spectra
from experiments.metaproteomics_explorations.validation import require as _require

_VALIDATED: dict[str, tuple[dict, dict]] = {}
CACHE_SCHEMA = "native_raw_spectrum_files/v1"
INDEX_SCHEMA = pa.schema(
    [
        ("scan", pa.int64()),
        ("native_id", pa.string()),
        ("ordinal", pa.int64()),
        ("precursor_mz", pa.float64()),
        ("charge", pa.int64()),
        ("mz_dtype", pa.string()),
        ("intensity_dtype", pa.string()),
        ("mz_offset", pa.int64()),
        ("mz_bytes", pa.int64()),
        ("intensity_offset", pa.int64()),
        ("intensity_bytes", pa.int64()),
    ]
)


def scientific_producer_paths() -> list[str]:
    """Bind the reused native scan/precursor parser as well as its adapters."""
    return [
        str(Path(path).resolve())
        for path in (spectra.__file__, __file__, files.__file__, inspect.getfile(spectra.MzMLParser))
    ]


def _scan_digest(scans: set[int]) -> str:
    _require(
        not any(type(scan) is not int or scan < 1 for scan in scans),
        "Requested native scan numbers must be positive integers",
    )
    return hashlib.sha256(json.dumps(sorted(scans), separators=(",", ":")).encode()).hexdigest()


def build_cache(mzml: Path, scans: set[int], destination: Path) -> dict:
    """Persist exact native arrays in append-only byte files and a typed scan index.

    Parameters
    ----------
    mzml : pathlib.Path
        Source acquisition, fully traversed before completion is published.
    scans : set of int
        Requested native scans, without changing acquisition or peak order.
    destination : pathlib.Path
        Fresh JSON completion anchor, with private companion files beside it.

    Returns
    -------
    dict
        Completed acquisition coverage and identities for every companion file.
    """
    if destination.exists():
        raise FileExistsError(destination)
    digest = _scan_digest(scans)
    producer_paths = scientific_producer_paths()
    input_states = [(path, physical_state(path)) for path in (mzml, *(Path(path) for path in producer_paths))]
    source = dda._file_identity(mzml)
    producers = [dda._file_identity(Path(path)) for path in producer_paths]
    paths = {
        name: destination.with_name(destination.stem + suffix)
        for name, suffix in (("index", ".parquet"), ("mz", ".mz.bin"), ("intensity", ".intensity.bin"))
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Raw cache companion files already exist")
    scratch = TemporaryDirectory(prefix="native-raw-cache-")
    partials = {name: Path(scratch.name) / path.name for name, path in paths.items()}
    published = []
    count = peaks = 0
    pending = []
    try:
        with (
            partials["mz"].open("xb") as mz_handle,
            partials["intensity"].open("xb") as intensity_handle,
            pq.ParquetWriter(partials["index"], INDEX_SCHEMA, compression="zstd") as index,
        ):
            for row in spectra.read_observations(mzml, scans):
                mz = np.ascontiguousarray(row["peak_mz"])
                intensity = np.ascontiguousarray(row["peak_intensity"])
                pending.append(
                    {
                        **{name: row[name] for name in ("scan", "native_id", "ordinal", "precursor_mz", "charge")},
                        "mz_dtype": mz.dtype.str,
                        "intensity_dtype": intensity.dtype.str,
                        "mz_offset": mz_handle.tell(),
                        "mz_bytes": mz.nbytes,
                        "intensity_offset": intensity_handle.tell(),
                        "intensity_bytes": intensity.nbytes,
                    }
                )
                mz_handle.write(memoryview(mz))
                intensity_handle.write(memoryview(intensity))
                count += 1
                peaks += len(mz)
                if len(pending) == 512:
                    index.write_table(pa.Table.from_pylist(pending, schema=INDEX_SCHEMA))
                    pending.clear()
            if pending:
                index.write_table(pa.Table.from_pylist(pending, schema=INDEX_SCHEMA))
        _require(count == len(scans), "Raw cache did not cover every requested native scan")
        dda._validate_file_identity(source, "raw cache acquisition after complete traversal")
        for identity in producers:
            dda._validate_file_identity(identity, "raw cache producer after complete traversal")
        for name, path in paths.items():
            files._publish(partials[name], path, exclusive=True)
            published.append(path)
        metadata = {
            "schema": CACHE_SCHEMA,
            "status": "complete",
            "source": source,
            "producers": producers,
            "scan_digest": digest,
            "observations": count,
            "peaks": peaks,
            "representation": "Original native dtype and byte order, unfiltered peak order; no mass correction",
            "outputs": {name: dda._file_identity(path) for name, path in paths.items()},
        }
        _validate_physical_states(input_states)
        files.atomic_complete(destination, metadata, exclusive=True)
    except BaseException:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    finally:
        scratch.cleanup()
    return metadata


def _completion(cache: Path) -> dict:
    metadata = json.loads(cache.read_text())
    _require(
        metadata["schema"] == CACHE_SCHEMA and metadata["status"] == "complete",
        "Raw cache acquisition traversal did not complete in the current file format",
    )
    index_path = Path(metadata["outputs"]["index"]["path"])
    with pq.ParquetFile(index_path) as index:
        _require(index.schema_arrow.equals(INDEX_SCHEMA), "Raw cache scan-index schema changed")
        _require(index.metadata.num_rows == metadata["observations"], "Raw cache scan-index coverage changed")
    return metadata


def physical_state(path: Path) -> dict:
    """Portable shared-file identity; device IDs are local to each worker."""
    value = path.stat()
    return {"inode": value.st_ino, "size": value.st_size, "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns}


def _validate_physical_states(states: Iterable[tuple[Path, dict]]) -> None:
    for path, state in states:
        _require(physical_state(path) == state, f"Raw cache input identity changed: {path}")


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
    metadata = _completion(cache)
    count = metadata["observations"]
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
    identities = [metadata["source"], *metadata["outputs"].values(), *current]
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
    _validate_physical_states((Path(item["identity"]["path"]), item["state"]) for item in binding["physical_states"])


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
        _require(
            _completion(cache) == binding["metadata"],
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
    metadata = cache_metadata(cache, expected, validated_binding=validated_binding)
    selected = []
    seen = set()
    with pq.ParquetFile(metadata["outputs"]["index"]["path"]) as index:
        for batch in index.iter_batches(batch_size=65536, use_threads=False):
            for row in batch.to_pylist():
                if row["scan"] not in scans:
                    continue
                _require(row["scan"] not in seen, "Raw cache repeats a requested native scan")
                seen.add(row["scan"])
                selected.append(row)
    missing = scans - seen
    if missing:
        raise ValueError(f"Requested native scan {min(missing)} is absent from the completed raw cache")
    arrays = {}
    for name in ("mz", "intensity"):
        identity = metadata["outputs"][name]
        arrays[name] = np.memmap(identity["path"], dtype=np.uint8, mode="r") if identity["size"] else b""
    for row in sorted(selected, key=lambda item: item["ordinal"]):
        peaks = {}
        for name, output in (("mz", "peak_mz"), ("intensity", "peak_intensity")):
            dtype = np.dtype(row[f"{name}_dtype"])
            size = row[f"{name}_bytes"]
            offset = row[f"{name}_offset"]
            _require(size >= 0 and size % dtype.itemsize == 0, "Invalid raw cache array byte length")
            _require(
                offset >= 0 and offset + size <= metadata["outputs"][name]["size"],
                "Raw cache array exceeds its exact byte sidecar",
            )
            peaks[output] = np.frombuffer(arrays[name], dtype=dtype, count=size // dtype.itemsize, offset=offset)
        yield {
            **{name: row[name] for name in ("scan", "native_id", "ordinal", "precursor_mz", "charge")},
            **peaks,
        }


def validate_cache_unchanged(cache: Path) -> None:
    """Recheck physical cache, source and producers before accepting query results."""
    key = str(cache.resolve())
    _require(key in _VALIDATED, "Cannot complete a raw cache consumer that never validated its input")
    _validate_binding_states(_VALIDATED[key][1])
