"""Read-only query indices inherited from a dedicated, single-threaded forkserver."""

import gc
import json
import os
import resource
import sqlite3
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.prepared_bag_mapping import PreparedBagIndex
from alphanovo.utils.prepared_sequence_mapping import PreparedSequenceIndex

CONFIG_ENV = "ALPHANOVO_SHARED_MAPPING_CONFIG"


@dataclass(frozen=True, slots=True)
class SharedIndices:
    """Hold immutable query storage and the PID that constructed it."""

    sequence: PreparedSequenceIndex
    bag: PreparedBagIndex
    owner_pid: int


_indices: SharedIndices | None = None


def process_memory(pid: int) -> dict[str, int]:
    """Read Linux proportional and private memory for one process, in KiB."""
    fields = {}
    for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
        parts = line.split()
        if parts[0] in {"Rss:", "Pss:", "Private_Clean:", "Private_Dirty:", "Shared_Clean:", "Shared_Dirty:"}:
            fields[parts[0][:-1]] = int(parts[1])
    return {
        "rss_kib": fields["Rss"],
        "pss_kib": fields["Pss"],
        "private_kib": fields["Private_Clean"] + fields["Private_Dirty"],
        "shared_kib": fields["Shared_Clean"] + fields["Shared_Dirty"],
    }


def _queries(connection: sqlite3.Connection, kind: str, interval: float) -> Iterator[tuple[int, str]]:
    started = last = time.monotonic()
    count = 0
    for count, row in enumerate(
        connection.execute(
            "SELECT query_id,value FROM queries WHERE kind=? AND searchable=1 ORDER BY query_id", (kind,)
        ),
        start=1,
    ):
        yield row
        if count % 100_000 == 0 and time.monotonic() - last >= interval:
            last = time.monotonic()
            logger.info("Shared index: {} queries={:,} elapsed={:.1f}s", kind, count, last - started)
    logger.info("Shared index: consumed {:,} {} queries; finalizing native index", count, kind)


def preload() -> None:
    """Build indices in the clean forkserver before it forks any workers."""
    global _indices  # noqa: PLW0603 -- one immutable root owned by the forkserver
    config_path = Path(os.environ[CONFIG_ENV])
    configure_logging(config_path.parent / "index.log")
    config = json.loads(config_path.read_text())
    work = config["work"]
    identity = work["database"]
    path = Path(identity["path"])
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (identity["size"], identity["mtime_ns"]):
        raise ValueError("Prepared query database changed before index construction")
    started = time.monotonic()
    logger.info("Shared index: building once in clean forkserver")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as connection:
        connection.execute("PRAGMA cache_size=-16384")
        sequence = PreparedSequenceIndex.build(_queries(connection, "sequence", work["progress_seconds"]))
        bag = PreparedBagIndex.build(_queries(connection, "bag", work["progress_seconds"]))
    connection.close()
    if sequence.query_count + bag.query_count != work["query_coverage"]["counts"]["searchable"]:
        raise ValueError("Shared indices do not cover exactly the prepared searchable queries")
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (identity["size"], identity["mtime_ns"]):
        raise ValueError("Prepared query database changed during index construction")
    threads = len(list(Path("/proc/self/task").iterdir()))
    if threads != 1:
        raise RuntimeError(f"Refusing to fork an index owner with {threads} native threads")
    _indices = SharedIndices(sequence, bag, os.getpid())
    gc.collect()
    gc.freeze()
    record = {
        "complete": True,
        "work_sha256": work["work_sha256"],
        "owner_pid": _indices.owner_pid,
        "sequence_queries": sequence.query_count,
        "bag_queries": bag.query_count,
        "index_bytes": sequence.memory_bytes + bag.memory_bytes,
        "build_seconds": time.monotonic() - started,
        "native_threads": threads,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "memory_before_workers": process_memory(os.getpid()),
    }
    (config_path.parent / "INDEX.json").write_text(json.dumps(record, indent=2) + "\n")
    logger.info("Shared index ready: {}", record)


def indices() -> SharedIndices:
    """Return inherited storage; never silently build a private worker copy."""
    if _indices is None or _indices.owner_pid == os.getpid():
        raise RuntimeError("Worker did not inherit indices from its dedicated forkserver")
    return _indices
