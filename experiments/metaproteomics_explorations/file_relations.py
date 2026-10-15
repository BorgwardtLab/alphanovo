"""Bounded sorted file relations using the existing Arrow dependency.

Runs and oversized join groups live in private scratch. Completion records are
published after data files, so an interrupted publication is never complete.
"""

import hashlib
import json
import math
import os
import shutil
import stat
import tempfile
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


@dataclass(frozen=True)
class Relation:
    """A typed relation sorted by explicit keys."""

    paths: tuple[Path, ...]
    schema: pa.Schema
    keys: tuple[str, ...]
    rows: int


def _paths(paths: Path | str | Iterable[Path] | Relation) -> tuple[Path, ...]:
    if isinstance(paths, Relation):
        return paths.paths
    if isinstance(paths, (Path, str)):
        return (Path(paths),)
    return tuple(Path(path) for path in paths)


def scan_batches(
    paths: Path | str | Iterable[Path] | Relation,
    *,
    schema: pa.Schema | None = None,
    columns: Iterable[str] | None = None,
    batch_size: int = 65536,
) -> Iterator[pa.RecordBatch]:
    """Read Parquet files sequentially, preserving requested column types."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if schema is None and isinstance(paths, Relation):
        schema = paths.schema
    selected = list(columns) if columns is not None else (schema.names if schema is not None else None)
    for path in _paths(paths):
        with pq.ParquetFile(path) as reader:
            for raw_batch in reader.iter_batches(batch_size=batch_size, columns=selected):
                batch = raw_batch
                if schema is not None:
                    target = pa.schema([schema.field(name) for name in selected])
                    batch = batch.cast(target)
                yield batch


def scan_rows(
    paths: Path | str | Iterable[Path] | Relation,
    *,
    columns: Iterable[str] | None = None,
    schema: pa.Schema | None = None,
) -> Iterator[dict]:
    """Stream Python rows where scalar processing is required."""
    for batch in scan_batches(paths, columns=columns, schema=schema):
        yield from batch.to_pylist()


def _publish(source: Path, output: Path, *, exclusive: bool = False) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    published = None
    try:
        with source.open("rb") as reader:
            os.fsync(reader.fileno())
        if source.stat().st_dev == output.parent.stat().st_dev:
            if exclusive:
                output.hardlink_to(source)
                source.unlink()
            else:
                os.replace(source, output)
            published = output.stat()
        else:
            # Only completed bytes enter this private directory. Same-filesystem
            # publication preserves an existing generation if copying is interrupted.
            with tempfile.TemporaryDirectory(prefix=".metaproteomics-publish-", dir=output.parent) as directory:
                staged = Path(directory) / output.name
                with source.open("rb") as reader, staged.open("xb") as writer:
                    shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)
                    writer.flush()
                    os.fsync(writer.fileno())
                if exclusive:
                    output.hardlink_to(staged)
                else:
                    os.replace(staged, output)
                published = output.stat()
        descriptor = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except BaseException:
        if published is not None and output.exists():
            actual = output.stat()
            if (actual.st_dev, actual.st_ino) == (published.st_dev, published.st_ino):
                output.unlink()
        raise


def _directory_paths(value: object, source: Path) -> set[Path]:
    if isinstance(value, str):
        path = Path(value)
        return {path} if path.is_absolute() and path.is_relative_to(source) else set()
    if isinstance(value, dict):
        return set().union(*(_directory_paths(item, source) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_directory_paths(item, source) for item in value))
    return set()


def _published_identity(path: Path, final_path: Path) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    physical = path.stat()
    return {"path": str(final_path), "sha256": digest, "size": physical.st_size, "mtime_ns": physical.st_mtime_ns}


def _rebind_directory(value: object, source: Path, destination: Path, identities: dict, originals: dict) -> object:
    if isinstance(value, str):
        path = Path(value)
        return str(destination / path.relative_to(source)) if path in _directory_paths(value, source) else value
    if isinstance(value, list):
        return [_rebind_directory(item, source, destination, identities, originals) for item in value]
    if not isinstance(value, dict):
        return value
    rebound = {key: _rebind_directory(item, source, destination, identities, originals) for key, item in value.items()}
    original_path = value.get("path")
    if isinstance(original_path, str) and {"sha256", "size"} <= value.keys():
        path = Path(original_path)
        if path in _directory_paths(original_path, source):
            relative = path.relative_to(source)
            if any(value[key] != originals[path][key] for key in ("sha256", "size")):
                raise ValueError(f"Internal artifact identity changed: {path}")
            identity = identities[relative]
            rebound.update({key: identity[key] for key in identity if key in value})
    return rebound


def _rebind_manifests(source: Path, destination: Path, staging: Path) -> int:
    originals = {path: _published_identity(path, path) for path in source.rglob("*") if path.is_file()}
    identities = {}
    for path, original in originals.items():
        relative = path.relative_to(source)
        copied = _published_identity(staging / relative, destination / relative)
        if any(copied[key] != original[key] for key in ("sha256", "size")):
            raise ValueError(f"Completed artifact changed during copying: {path}")
        identities[relative] = copied
    documents = {path: json.loads(path.read_text()) for path in source.rglob("*.json")}
    dependencies = {path: _directory_paths(value, source) & documents.keys() for path, value in documents.items()}
    remaining, completed = set(documents), set()
    while remaining:
        ready = sorted(path for path in remaining if dependencies[path] <= completed)
        if not ready:
            raise ValueError("Completed directory contains cyclic manifest dependencies")
        for path in ready:
            rebound = _rebind_directory(documents[path], source, destination, identities, originals)
            target = staging / path.relative_to(source)
            if rebound != documents[path]:
                mode = stat.S_IMODE(target.stat().st_mode)
                target.chmod(mode | stat.S_IWUSR)
                target.write_text(json.dumps(rebound, indent=2, sort_keys=True, allow_nan=False) + "\n")
                target.chmod(mode)
            identities[path.relative_to(source)] = _published_identity(target, destination / path.relative_to(source))
            completed.add(path)
            remaining.remove(path)
    return len(documents)


def _validate_publication_reservation(destination: Path, reservation: os.stat_result) -> None:
    actual = destination.stat()
    if (actual.st_dev, actual.st_ino) != (reservation.st_dev, reservation.st_ino) or any(destination.iterdir()):
        raise ValueError("Publication reservation changed")


def publish_completed_directory(source: Path, destination: Path, *, complete_marker: str = "COMPLETE.json") -> dict:
    """Publish a finished private artifact family and rebind its internal manifests.

    Parameters
    ----------
    source, destination : pathlib.Path
        Finished private working directory and unused final artifact directory.
        External input and producer identities are preserved verbatim.
    complete_marker : str, optional
        Relative JSON receipt whose complete status permits publication.

    Returns
    -------
    dict
        Published directory, file count and completion identity.
    """
    source, destination = source.resolve(strict=True), destination.resolve()
    if source == destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("Working and published directories must be disjoint")
    private = any(
        parent.stat().st_uid == os.getuid() and stat.S_IMODE(parent.stat().st_mode) & 0o077 == 0
        for parent in (source, *source.parents)
    )
    if not private or any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("Publication requires a private directory without symlinks")
    marker = (source / complete_marker).resolve(strict=True)
    if not marker.is_relative_to(source):
        raise ValueError("Completion receipt must belong to the finished directory")
    receipt = json.loads(marker.read_text())
    if receipt.get("status") != "complete" and receipt.get("complete") is not True:
        raise ValueError("Artifact family has no successful completion receipt")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(mode=0o700, exist_ok=False)
    reservation = destination.stat()
    try:
        with tempfile.TemporaryDirectory(prefix=".completed-publication-", dir=destination.parent) as directory:
            staging = Path(directory) / "family"
            shutil.copytree(source, staging)
            rebound = _rebind_manifests(source, destination, staging)
            files = [path for path in staging.rglob("*") if path.is_file()]
            for path in files:
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
            _validate_publication_reservation(destination, reservation)
            staging.rename(destination)
        descriptor = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except BaseException:
        if destination.exists() and destination.stat().st_ino == reservation.st_ino:
            destination.rmdir()
        raise
    return {
        "path": str(destination),
        "files": len(files),
        "rebound_manifests": rebound,
        "completion": _published_identity(destination / complete_marker, destination / complete_marker),
    }


def write_batches(
    output: Path, schema: pa.Schema, batches: Iterable[pa.RecordBatch | pa.Table], *, buffer_bytes: int = 8 * 1024**2
) -> int:
    """Publish one typed Parquet file, including a correctly typed empty file."""
    output = Path(output)
    if buffer_bytes < 1:
        raise ValueError("Writer buffer must be positive")
    rows = 0
    with tempfile.TemporaryDirectory(prefix="metaproteomics-write-") as directory:
        temporary = Path(directory) / "data.parquet"
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            pending, pending_rows, pending_bytes = [], 0, 0

            def flush() -> None:
                writer.write_table(pa.concat_tables(pending), row_group_size=65536)
                pending.clear()

            for batch in batches:
                table = batch if isinstance(batch, pa.Table) else pa.Table.from_batches([batch])
                table = table.select(schema.names).cast(schema)
                for piece in table.to_batches(max_chunksize=65536):
                    if pending and (pending_rows + len(piece) > 65536 or pending_bytes + piece.nbytes > buffer_bytes):
                        flush()
                        pending_rows = pending_bytes = 0
                    pending.append(pa.Table.from_batches([piece]))
                    pending_rows += len(piece)
                    pending_bytes += piece.nbytes
                    rows += len(piece)
                    if pending_rows >= 65536 or pending_bytes >= buffer_bytes:
                        flush()
                        pending_rows = pending_bytes = 0
            if pending:
                flush()
        _publish(temporary, output)
    return rows


def write_rows(output: Path, schema: pa.Schema | None, rows: Iterable[dict], batch_size: int = 65536) -> int:
    """Publish scalar rows in bounded batches."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")

    def batches() -> Iterator[pa.RecordBatch]:
        pending = []
        for row in rows:
            pending.append(row)
            if len(pending) == batch_size:
                yield pa.RecordBatch.from_pylist(pending, schema=schema)
                pending.clear()
        if pending:
            yield pa.RecordBatch.from_pylist(pending, schema=schema)

    return write_batches(output, schema, batches())


def _key(table: pa.RecordBatch | pa.Table, keys: tuple[str, ...], index: int) -> tuple:
    values = []
    for name in keys:
        value = table[name][index].as_py()
        if isinstance(value, float) and math.isnan(value):
            raise ValueError("NaN is not a sortable relation key")
        values.append((value is None, value))
    return tuple(values)


def _prefix(table: pa.RecordBatch | pa.Table, keys: tuple[str, ...], pivot: tuple, *, inclusive: bool) -> int:
    low, high = 0, len(table)
    while low < high:
        middle = (low + high) // 2
        key = _key(table, keys, middle)
        if key < pivot or (inclusive and key == pivot):
            low = middle + 1
        else:
            high = middle
    return low


def _deduplicate(
    table: pa.RecordBatch | pa.Table, keys: tuple[str, ...], previous: tuple | None
) -> tuple[pa.Table, tuple | None]:
    if not len(table):
        return table, previous
    same = pa.array(np.ones(max(0, len(table) - 1), dtype=bool))
    for name in keys:
        column = table[name].combine_chunks()
        left, right = column.slice(0, len(table) - 1), column.slice(1)
        equal = pc.or_(
            pc.fill_null(pc.equal(left, right), pa.scalar(False)),  # noqa: FBT003 -- NULL equality mask value
            pc.and_(pc.is_null(left), pc.is_null(right)),
        )
        same = pc.and_(same, equal)
    first = _key(table, keys, 0) != previous
    keep = pa.concat_arrays([pa.array([first]), pc.invert(same)])
    final = _key(table, keys, len(table) - 1)
    return table.filter(keep), final


def _sort_indices(table: pa.Table, keys: tuple[str, ...]) -> pa.Array:
    if len(keys) == 2 and all(
        table[name].type in (pa.int64(), pa.uint64()) and not table[name].null_count for name in keys
    ):
        columns = [table[name].combine_chunks().to_numpy() for name in keys]
        if all(not len(values) or (values.min() >= 0 and values.max() <= 2**32 - 1) for values in columns):
            packed = columns[0].astype(np.uint64) << np.uint64(32)
            packed |= columns[1].astype(np.uint64)
            return pc.sort_indices(pa.array(packed, type=pa.uint64()))
    return pc.sort_indices(table, sort_keys=[(key, "ascending") for key in keys])


def _merge_runs(
    paths: list[Path],
    schema: pa.Schema | None,
    keys: tuple[str, ...],
    batch_size: int,
    *,
    unique: bool,
) -> Iterator[pa.RecordBatch]:
    if len(paths) == 1:
        yield from scan_batches(paths[0], schema=schema, batch_size=batch_size)
        return
    streams = [iter(scan_batches(path, schema=schema, batch_size=batch_size)) for path in paths]
    heads = [next(stream, None) for stream in streams]
    previous = None
    while any(head is not None for head in heads):
        pivot = min(_key(head, keys, len(head) - 1) for head in heads if head is not None)
        pieces = []
        for index, head in enumerate(heads):
            if head is None:
                continue
            count = _prefix(head, keys, pivot, inclusive=True)
            if count:
                pieces.append(pa.Table.from_batches([head.slice(0, count)]))
                heads[index] = head.slice(count) if count < len(head) else next(streams[index], None)
        merged = pa.concat_tables(pieces)
        merged = merged.take(_sort_indices(merged, keys))
        if unique:
            merged, previous = _deduplicate(merged, keys, previous)
        yield from merged.to_batches(max_chunksize=batch_size)


def _bounded_batches(batches: Iterable[pa.RecordBatch | pa.Table], budget: int) -> Iterator[pa.Table]:
    for batch in batches:
        table = batch if isinstance(batch, pa.Table) else pa.Table.from_batches([batch])
        if not len(table):
            continue
        count = max(1, min(len(table), budget * len(table) // max(1, _sort_payload_size(table))))
        for start in range(0, len(table), count):
            piece = table.slice(start, count)
            if _sort_payload_size(piece) > budget:
                if len(piece) == 1:
                    raise MemoryError("A relation row exceeds the configured sort memory budget")
                yield from _bounded_batches(piece.to_batches(max_chunksize=max(1, len(piece) // 2)), budget)
            else:
                yield piece


def _sort_payload_size(table: pa.RecordBatch | pa.Table) -> int:
    # Sort permutations use int64 indices even for bit-packed Boolean columns.
    return max(table.nbytes, len(table) * 8)


def _row_width(table: pa.RecordBatch | pa.Table) -> int:
    width = 0
    for field in table.schema:
        column = table[field.name]
        if (
            pa.types.is_string(field.type)
            or pa.types.is_large_string(field.type)
            or pa.types.is_binary(field.type)
            or pa.types.is_large_binary(field.type)
        ):
            width += (pc.max(pc.binary_length(column)).as_py() or 0) + 9
        elif pa.types.is_boolean(field.type):
            width += 2
        elif pa.types.is_primitive(field.type):
            width += field.type.bit_width // 8 + 1
        else:
            width += column.nbytes + 1
    return max(1, width)


def sort_relation(  # noqa: C901, PLR0913, PLR0915 -- explicit run budgets, futures and merge controls
    batches: Iterable[pa.RecordBatch | pa.Table],
    schema: pa.Schema | None,
    keys: tuple[str, ...],
    output: Path,
    *,
    memory_bytes: int,
    scratch_root: Path | None = None,
    fan_in: int = 16,
    unique: bool = False,
    threads: int = 1,
) -> Relation:
    """Sort exhaustive batches with bounded runs and bounded merge fan-in."""
    keys = tuple(keys)
    if memory_bytes < 1024 or fan_in < 2 or threads < 1 or not keys or any(key not in schema.names for key in keys):
        raise ValueError("Invalid sort memory, fan-in, threads or keys")
    budget = memory_bytes // (8 * threads)
    if budget < 1:
        raise ValueError("Sort memory cannot accommodate the configured threads")
    with tempfile.TemporaryDirectory(prefix="metaproteomics-sort-", dir=scratch_root) as directory:
        root = Path(directory)
        runs, pending, size = [], [], 0
        maximum_width = 1
        futures: dict[Future, int] = {}
        run_number = 0

        def write_run(table: pa.Table, path: Path) -> Path:
            for key in keys:
                if pa.types.is_floating(table[key].type) and pc.any(pc.is_nan(table[key])).as_py():
                    raise ValueError("NaN is not a sortable relation key")
            table = table.take(_sort_indices(table, keys))
            if unique:
                table, _ = _deduplicate(table, keys, None)
            pq.write_table(table, path, compression="zstd", row_group_size=65536)
            return path

        def collect() -> None:
            completed, _ = wait(tuple(futures), return_when=FIRST_COMPLETED)
            for future in completed:
                number = futures.pop(future)
                runs.append((number, future.result()))

        def flush(pool: ThreadPoolExecutor | None) -> None:
            nonlocal run_number
            if len(futures) >= threads:
                collect()
            table = pa.concat_tables(pending)
            pending.clear()
            path = root / f"run-{run_number}.parquet"
            if pool is None:
                runs.append((run_number, write_run(table, path)))
            else:
                futures[pool.submit(write_run, table, path)] = run_number
            run_number += 1

        # Each in-flight run gets its own payload budget. Sort, gather, decoding
        # and the producer's next run share the remaining memory reserve.
        pool = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
        try:
            for raw_table in _bounded_batches(batches, budget):
                table = raw_table.select(schema.names).cast(schema)
                maximum_width = max(maximum_width, _row_width(table))
                payload = _sort_payload_size(table)
                if pending and size + payload > budget:
                    flush(pool)
                    size = 0
                pending.append(table)
                size += payload
            if pending:
                flush(pool)
            while futures:
                collect()
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        runs = [path for _, path in sorted(runs)]
        # Parquet decoding and sort/gather reserve the remaining budget. Large
        # variable-width rows fail explicitly rather than disappearing.
        batch_size = max(1, min(65536, memory_bytes // (fan_in * 8 * maximum_width)))
        level = 0
        while len(runs) > fan_in:
            next_runs = []
            for offset in range(0, len(runs), fan_in):
                group = runs[offset : offset + fan_in]
                path = root / f"merge-{level}-{offset}.parquet"
                write_batches(
                    path, schema, _merge_runs(group, schema, keys, batch_size, unique=unique), buffer_bytes=budget
                )
                next_runs.append(path)
                for previous in group:
                    previous.unlink()
            runs = next_runs
            level += 1
        rows = (
            write_batches(
                output,
                schema,
                _merge_runs(
                    runs,
                    schema,
                    keys,
                    max(1, min(65536, memory_bytes // (max(1, len(runs)) * 8 * maximum_width))),
                    unique=unique,
                ),
                buffer_bytes=budget,
            )
            if runs
            else write_batches(output, schema, ())
        )
    return Relation((Path(output),), schema, keys, rows)


def external_sort(  # noqa: PLR0913 -- explicit file sorting controls
    paths: Path | str | Iterable[Path] | Relation,
    output: Path,
    keys: tuple[str, ...],
    *,
    schema: pa.Schema | None = None,
    memory_bytes: int,
    scratch_root: Path | None = None,
    fan_in: int = 16,
    unique: bool = False,
    threads: int = 1,
) -> Relation:
    """Sort existing Parquet files, projecting the supplied schema."""
    paths = _paths(paths)
    if schema is None:
        if not paths:
            raise ValueError("An empty input needs an explicit schema")
        schema = pq.read_schema(paths[0])
    return sort_relation(
        scan_batches(paths, schema=schema),
        schema,
        keys,
        output,
        memory_bytes=memory_bytes,
        scratch_root=scratch_root,
        fan_in=fan_in,
        unique=unique,
        threads=threads,
    )


class _Cursor:
    def __init__(self, relation: Relation, batch_size: int) -> None:
        self.stream = iter(scan_batches(relation, batch_size=batch_size))
        self.head = next(self.stream, None)

    def pop(self, count: int) -> pa.RecordBatch:
        result = self.head.slice(0, count)
        self.head = self.head.slice(count) if count < len(self.head) else next(self.stream, None)
        return result

    def group(self, keys: tuple[str, ...], key: tuple) -> Iterator[pa.RecordBatch]:
        while self.head is not None and _key(self.head, keys, 0) == key:
            yield self.pop(_prefix(self.head, keys, key, inclusive=True))


def _output_batch(
    left: pa.RecordBatch | pa.Table, right: pa.RecordBatch | pa.Table, schema: pa.Schema | None, common: set[str]
) -> pa.RecordBatch:
    columns = []
    count = len(left) if left is not None else len(right)
    for field in schema:
        if left is not None and field.name in left.schema.names:
            value = left.column(left.schema.get_field_index(field.name))
            if field.name in common and right is not None:
                value = pc.coalesce(value, right.column(right.schema.get_field_index(field.name)))
        elif right is not None and field.name in right.schema.names:
            value = right.column(right.schema.get_field_index(field.name))
        else:
            value = pa.nulls(count, field.type)
        columns.append(value.cast(field.type))
    return pa.RecordBatch.from_arrays(columns, schema=schema)


def _null_safe_keys(table: pa.Table, keys: tuple[str, ...], prefix: str) -> tuple[pa.Table, list[str]]:
    joined_keys = []
    for index, key in enumerate(keys):
        name = f"{prefix}_{index}"
        mask = f"{name}_null"
        if name in table.column_names or mask in table.column_names:
            raise ValueError("Relation collides with reserved join key columns")
        column = table[key]
        kind = column.type
        default = (
            False
            if pa.types.is_boolean(kind)
            else ""
            if pa.types.is_string(kind) or pa.types.is_large_string(kind)
            else b""
            if pa.types.is_binary(kind) or pa.types.is_large_binary(kind)
            else 0
        )
        table = table.append_column(name, pc.fill_null(column, pa.scalar(default, type=kind)))
        table = table.append_column(mask, pc.is_null(column))
        joined_keys.extend((name, mask))
    return table, joined_keys


def _native_block(  # noqa: PLR0913 -- explicit typed inputs and output budget
    left: pa.RecordBatch | pa.Table,
    right: pa.RecordBatch | pa.Table,
    left_on: tuple[str, ...],
    right_on: tuple[str, ...],
    schema: pa.Schema | None,
    how: str,
    budget: int,
    *,
    nulls_equal: bool,
) -> pa.Table | None:
    ltable, rtable = pa.Table.from_batches([left]), pa.Table.from_batches([right])
    lkeys, rkeys = list(left_on), list(right_on)
    if nulls_equal:
        ltable, lkeys = _null_safe_keys(ltable, left_on, "__left_join")
        rtable, rkeys = _null_safe_keys(rtable, right_on, "__right_join")
    lcounts = ltable.select(lkeys).append_column("_left_count", pa.array(np.ones(len(left), dtype=np.int64)))
    rcounts = rtable.select(rkeys).append_column("_right_count", pa.array(np.ones(len(right), dtype=np.int64)))
    lcounts = lcounts.group_by(lkeys, use_threads=False).aggregate([("_left_count", "sum")])
    rcounts = rcounts.group_by(rkeys, use_threads=False).aggregate([("_right_count", "sum")])
    counts = lcounts.join(rcounts, keys=lkeys, right_keys=rkeys, join_type="inner", use_threads=False)
    pairs = pc.sum(pc.multiply(counts["_left_count_sum"], counts["_right_count_sum"])).as_py() or 0
    width = _row_width(pa.Table.from_batches([left])) + _row_width(pa.Table.from_batches([right])) + 16
    if (pairs + len(left) + len(right)) * width > budget:
        return None
    modes = {
        "inner": "inner",
        "left": "left outer",
        "right": "right outer",
        "outer": "full outer",
        "left_semi": "left semi",
        "left_anti": "left anti",
    }
    try:
        result = ltable.join(
            rtable,
            keys=lkeys,
            right_keys=rkeys,
            join_type=modes[how],
            use_threads=False,
            coalesce_keys=False,
        )
    except pa.ArrowNotImplementedError:
        return None
    # Distinct key names remain available to an explicit output projection.
    # Common keys have equal values except on an unmatched outer row.
    names = result.column_names
    arrays = []
    for field in schema:
        indexes = [i for i, name in enumerate(names) if name == field.name]
        if not indexes:
            arrays.append(pa.nulls(len(result), field.type))
        else:
            value = result.column(indexes[0])
            for index in indexes[1:]:
                value = pc.coalesce(value, result.column(index))
            arrays.append(value.cast(field.type))
    projected = pa.Table.from_arrays(arrays, schema=schema)
    available = [key for key in left_on if key in schema.names]
    if available:
        projected = projected.take(pc.sort_indices(projected, sort_keys=[(key, "ascending") for key in available]))
    return projected


def _save_group(
    batches: Iterable[pa.RecordBatch | pa.Table], schema: pa.Schema | None, path: Path, budget: int
) -> list[pa.RecordBatch] | Path:
    pending, size, writer = [], 0, None
    try:
        for batch in batches:
            if writer is None and size + batch.nbytes <= budget:
                pending.append(batch)
                size += batch.nbytes
            else:
                if writer is None:
                    writer = pq.ParquetWriter(path, schema, compression="zstd")
                    for item in pending:
                        writer.write_batch(item)
                    pending.clear()
                writer.write_batch(batch)
    finally:
        if writer is not None:
            writer.close()
    return path if writer is not None else pending


def _group_batches(group: list[pa.RecordBatch] | Path, batch_size: int) -> Iterator[pa.RecordBatch]:
    if isinstance(group, Path):
        yield from scan_batches(group, batch_size=batch_size)
    else:
        yield from group


def merge_join(  # noqa: C901, PLR0912, PLR0913, PLR0915 -- explicit join modes, spill handling and resource bounds
    left: Relation,
    right: Relation,
    left_on: tuple[str, ...],
    right_on: tuple[str, ...],
    output_schema: pa.Schema,
    *,
    how: str = "inner",
    memory_bytes: int,
    scratch_root: Path | None = None,
    nulls_equal: bool = False,
) -> Iterator[pa.RecordBatch]:
    """Merge sorted relations, spilling large equal-key groups for full joins."""
    left_on, right_on = tuple(left_on), tuple(right_on)
    modes = {"inner", "left", "right", "outer", "left_semi", "left_anti"}
    if how not in modes or memory_bytes < 1024 or len(left_on) != len(right_on):
        raise ValueError("Invalid join mode, memory or keys")
    if left.keys[: len(left_on)] != left_on or right.keys[: len(right_on)] != right_on:
        raise ValueError("Merge join inputs must be sorted by their join keys")
    shared = set(left.schema.names) & set(right.schema.names)
    common = {a for a, b in zip(left_on, right_on, strict=True) if a == b}
    if how not in {"left_semi", "left_anti"} and shared - common:
        raise ValueError(f"Ambiguous non-key columns: {sorted(shared - common)}")
    batch_size = max(1, min(65536, memory_bytes // 1024))
    lcur, rcur = _Cursor(left, batch_size), _Cursor(right, batch_size)
    with tempfile.TemporaryDirectory(prefix="metaproteomics-join-", dir=scratch_root) as directory:
        root = Path(directory)
        while lcur.head is not None and rcur.head is not None:
            pivot = min(_key(lcur.head, left_on, len(lcur.head) - 1), _key(rcur.head, right_on, len(rcur.head) - 1))
            ln = _prefix(lcur.head, left_on, pivot, inclusive=False)
            rn = _prefix(rcur.head, right_on, pivot, inclusive=False)
            if ln and rn:
                block = _native_block(
                    lcur.head.slice(0, ln),
                    rcur.head.slice(0, rn),
                    left_on,
                    right_on,
                    output_schema,
                    how,
                    memory_bytes // 4,
                    nulls_equal=nulls_equal,
                )
                if block is not None:
                    lcur.pop(ln)
                    rcur.pop(rn)
                    yield from block.to_batches(max_chunksize=batch_size)
                    continue
            lkey, rkey = _key(lcur.head, left_on, 0), _key(rcur.head, right_on, 0)
            if lkey < rkey:
                batch = lcur.pop(_prefix(lcur.head, left_on, rkey, inclusive=False))
                if how in {"left", "outer", "left_anti"}:
                    yield _output_batch(batch, None, output_schema, common)
            elif rkey < lkey:
                batch = rcur.pop(_prefix(rcur.head, right_on, lkey, inclusive=False))
                if how in {"right", "outer"}:
                    yield _output_batch(None, batch, output_schema, common)
            else:
                if not nulls_equal and any(null for null, _ in lkey):
                    for batch in lcur.group(left_on, lkey):
                        if how in {"left", "outer", "left_anti"}:
                            yield _output_batch(batch, None, output_schema, common)
                    for batch in rcur.group(right_on, rkey):
                        if how in {"right", "outer"}:
                            yield _output_batch(None, batch, output_schema, common)
                    continue
                if how in {"left_semi", "left_anti"}:
                    for batch in lcur.group(left_on, lkey):
                        if how == "left_semi":
                            yield _output_batch(batch, None, output_schema, common)
                    for _ in rcur.group(right_on, rkey):
                        pass
                    continue
                lpath, rpath = root / "left.parquet", root / "right.parquet"
                lgroup = _save_group(lcur.group(left_on, lkey), left.schema, lpath, memory_bytes // 8)
                rgroup = _save_group(rcur.group(right_on, rkey), right.schema, rpath, memory_bytes // 8)
                for lb in _group_batches(lgroup, batch_size):
                    for rb in _group_batches(rgroup, batch_size):
                        width = max(1, lb.nbytes // len(lb) + rb.nbytes // len(rb) + 16)
                        capacity = max(1, memory_bytes // (8 * width))
                        right_count = min(len(rb), capacity)
                        for rstart in range(0, len(rb), right_count):
                            rpiece = rb.slice(rstart, right_count)
                            left_count = max(1, capacity // len(rpiece))
                            for lstart in range(0, len(lb), left_count):
                                lpiece = lb.slice(lstart, left_count)
                                li = pa.array(np.repeat(np.arange(len(lpiece)), len(rpiece)))
                                ri = pa.array(np.tile(np.arange(len(rpiece)), len(lpiece)))
                                yield _output_batch(lpiece.take(li), rpiece.take(ri), output_schema, common)
                lpath.unlink(missing_ok=True)
                rpath.unlink(missing_ok=True)
        while lcur.head is not None:
            batch = lcur.pop(len(lcur.head))
            if how in {"left", "outer", "left_anti"}:
                yield _output_batch(batch, None, output_schema, common)
        while rcur.head is not None:
            batch = rcur.pop(len(rcur.head))
            if how in {"right", "outer"}:
                yield _output_batch(None, batch, output_schema, common)


def atomic_complete(root: Path, manifest: dict, *, exclusive: bool = False) -> None:
    """Publish a JSON completion record after all data artifacts are complete."""
    output = Path(root) / "manifest.json" if Path(root).suffix != ".json" else Path(root)
    with tempfile.TemporaryDirectory(prefix="metaproteomics-complete-") as directory:
        temporary = Path(directory) / "complete.json"
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        _publish(temporary, output, exclusive=exclusive)


def build_lookup(path: Path, key: str, index_root: Path) -> dict:
    """Build mmap numeric keys and row-group offsets for a sorted Parquet file."""
    path, index_root = Path(path), Path(index_root)
    index_root.mkdir(parents=True, exist_ok=True)
    with pq.ParquetFile(path) as reader:
        field = reader.schema_arrow.field(key)
        if not (pa.types.is_integer(field.type) or pa.types.is_floating(field.type)):
            raise ValueError("File lookup requires a numeric key")
        count = reader.metadata.num_rows
        dtype = field.type.to_pandas_dtype()
        with tempfile.TemporaryDirectory(prefix="metaproteomics-lookup-") as directory:
            temporary = Path(directory) / "keys.npy"
            keys = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype, shape=(count,))
            offset, previous = 0, None
            for batch in reader.iter_batches(columns=[key], batch_size=65536):
                array = batch.column(0)
                if array.null_count:
                    raise ValueError("File lookup keys cannot be NULL")
                values = array.to_numpy(zero_copy_only=False)
                if np.issubdtype(values.dtype, np.floating) and np.isnan(values).any():
                    raise ValueError("File lookup keys cannot be NaN")
                if len(values) and (
                    (previous is not None and values[0] < previous) or np.any(values[1:] < values[:-1])
                ):
                    raise ValueError("File lookup input is not sorted by key")
                keys[offset : offset + len(values)] = values
                offset += len(values)
                if len(values):
                    previous = values[-1]
            keys.flush()
            del keys
            output = index_root / f"{key}.npy"
            _publish(temporary, output)
        offsets = np.zeros(reader.num_row_groups + 1, dtype=np.int64)
        for group in range(reader.num_row_groups):
            offsets[group + 1] = offsets[group] + reader.metadata.row_group(group).num_rows
    descriptor = {
        "path": str(path.resolve()),
        "key": key,
        "keys": str(output.resolve()),
        "row_group_offsets": offsets.tolist(),
        "rows": count,
    }
    atomic_complete(index_root / "lookup.json", descriptor)
    return descriptor


def lookup_rows(
    path: Path, key: str, requested: Iterable[int | float], *, index: dict, batch_size: int = 65536
) -> Iterator[pa.RecordBatch]:
    """Read exact numeric-key matches with one read per selected row group."""
    path = Path(path)
    if str(path.resolve()) != index["path"] or key != index["key"] or batch_size < 1:
        raise ValueError("Lookup descriptor differs from requested file/key")
    keys = np.load(index["keys"], mmap_mode="r")
    offsets = np.asarray(index["row_group_offsets"], dtype=np.int64)
    values = np.unique(np.asarray(list(requested), dtype=keys.dtype))
    if not len(values):
        return
    starts = np.searchsorted(keys, values, side="left")
    stops = np.searchsorted(keys, values, side="right")
    groups = {}
    for start, stop in zip(starts, stops, strict=True):
        if start == stop:
            continue
        first = int(np.searchsorted(offsets, start, side="right") - 1)
        last = int(np.searchsorted(offsets, stop - 1, side="right") - 1)
        for group in range(first, last + 1):
            groups.setdefault(group, []).append(
                (int(max(start, offsets[group]) - offsets[group]), int(min(stop, offsets[group + 1]) - offsets[group]))
            )
    with pq.ParquetFile(path) as reader:
        if reader.metadata.num_rows != index["rows"] or reader.num_row_groups + 1 != len(offsets):
            raise ValueError("Indexed Parquet layout changed")
        for group, spans in sorted(groups.items()):
            table = reader.read_row_group(group)
            for start, stop in spans:
                yield from table.slice(start, stop - start).to_batches(max_chunksize=batch_size)
