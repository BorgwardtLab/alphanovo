"""Private typed, exact ownership indexes with finite lookup lifetimes."""

import base64
import hashlib
import json
import shutil
import sys
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import file_relations as relations

MEMORY_BYTES = 2 * 1024**3
IPC_BATCH_BYTES = 4 * 1024**2
CACHE_BYTES = 1024**3
KEY = "ownership_lookup_key"
GROUP_SCHEMA = pa.schema([("digest", pa.uint64()), ("start", pa.int64()), ("stop", pa.int64())])
INDEX_FILES = ("path", "offsets", "keys", "payload", "payload_offsets", "digest", "start", "stop")
METADATA_FIELDS = ("previous", "following", "ntt", "nmc")


def encode_key(values: tuple) -> bytes:
    """Encode exact strings in the same lexicographic order as their tuple."""
    if not isinstance(values, tuple) or any(type(value) is not str for value in values):
        raise ValueError("Native ownership identity fields must be non-NULL strings")
    return b"".join(value.encode("utf-8").replace(b"\x00", b"\x00\xff") + b"\x00\x00" for value in values)


def _encoded_keys(batch: pa.RecordBatch, keys: tuple[str, ...]) -> pa.Array:
    if any(batch.column(name).type != pa.string() or batch.column(name).null_count for name in keys):
        raise ValueError("Native ownership identity fields must be non-NULL strings")
    escaped = [
        pc.replace_substring(batch.column(name).cast(pa.binary()), pattern=b"\x00", replacement=b"\x00\xff")
        for name in keys
    ]
    return pc.binary_join_element_wise(
        *escaped, pa.scalar(b"", type=pa.binary()), pa.scalar(b"\x00\x00", type=pa.binary())
    )


def _validate_schema(schema: pa.Schema, keys: tuple[str, ...]) -> None:
    if KEY in schema.names or len(set(schema.names)) != len(schema.names):
        raise ValueError("Ownership relation collides with its lookup key")
    if any(field.type not in (pa.string(), pa.int64()) for field in schema):
        raise ValueError("Native ownership payload fields must be string or int64")
    if not keys or len(set(keys)) != len(keys) or any(schema.field(name).type != pa.string() for name in keys):
        raise ValueError("Native ownership lookup fields must be distinct strings")


def _ordered_payload(path: Path, schema: pa.Schema, keys: tuple[str, ...], root: Path) -> relations.Relation:
    indexed_schema = pa.schema([*schema, (KEY, pa.binary())], metadata=schema.metadata)
    previous, ordered = None, True

    def batches() -> Iterator[pa.RecordBatch]:
        nonlocal previous, ordered
        for batch in relations.scan_batches(path, batch_size=8192):
            encoded = _encoded_keys(batch, keys)
            if len(encoded):
                first, last = encoded[0].as_py(), encoded[-1].as_py()
                if previous is not None and first < previous:
                    ordered = False
                if len(encoded) > 1 and pc.any(pc.less(encoded.slice(1), encoded.slice(0, len(encoded) - 1))).as_py():
                    ordered = False
                previous = last
            yield pa.RecordBatch.from_arrays([*batch.columns, encoded], schema=indexed_schema)

    keyed, output = root / "keyed.parquet", root / "rows.parquet"
    count = relations.write_batches(keyed, indexed_schema, batches())
    if ordered:
        relations._publish(keyed, output)
        return relations.Relation((output,), indexed_schema, (KEY,), count)
    result = relations.external_sort(keyed, output, (KEY,), schema=indexed_schema, memory_bytes=MEMORY_BYTES)
    keyed.unlink()
    return result


def _key_digest(value: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), "little")


def _group_spans(ordered: relations.Relation) -> Iterator[dict]:
    previous, start, position = None, 0, 0
    for batch in relations.scan_batches(ordered, columns=[KEY], batch_size=65536):
        encoded = pc.run_end_encode(batch.column(KEY))
        offset = 0
        for value, end in zip(encoded.values.to_pylist(), encoded.run_ends.to_pylist(), strict=True):
            if previous is not None and value != previous:
                yield {"digest": _key_digest(previous), "start": start, "stop": position + offset}
                start = position + offset
            previous = value
            offset = end
        position += len(batch)
    if previous is not None:
        yield {"digest": _key_digest(previous), "start": start, "stop": position}


def _write_groups(ordered: relations.Relation, root: Path) -> int:
    unsorted = root / "groups.parquet"
    relations.write_rows(unsorted, GROUP_SCHEMA, _group_spans(ordered))
    groups = relations.external_sort(
        unsorted, root / "groups.sorted.parquet", ("digest", "start"), memory_bytes=MEMORY_BYTES
    )
    with ExitStack() as resources:
        arrays = {}
        for name in GROUP_SCHEMA.names:
            array = np.lib.format.open_memmap(
                root / (name + ".npy"),
                mode="w+",
                dtype=np.uint64 if name == "digest" else np.int64,
                shape=(groups.rows,),
            )
            resources.callback(array._mmap.close)
            arrays[name] = array
        position = 0
        for batch in relations.scan_batches(groups):
            for name, array in arrays.items():
                array[position : position + len(batch)] = batch.column(name).to_numpy(zero_copy_only=True)
            position += len(batch)
        for array in arrays.values():
            array.flush()
    unsorted.unlink()
    groups.paths[0].unlink()
    return groups.rows


def _unique_last(array: pa.Array, previous: bytes | None) -> bytes | None:
    if not len(array):
        return previous
    if previous == array[0].as_py() or (
        len(array) > 1 and pc.any(pc.equal(array.slice(1), array.slice(0, len(array) - 1))).as_py()
    ):
        raise ValueError("Native pepXML repeats an exact hit identity")
    return array[-1].as_py()


def _write_sidecars(ordered: relations.Relation, payload_fields: list[str], root: Path, *, unique: bool) -> dict:
    key_digest, boundaries = hashlib.sha256(), [0]
    payload_schema = pa.schema(
        [ordered.schema.field(name) for name in payload_fields], metadata=ordered.schema.metadata
    )
    with ExitStack() as resources:
        offsets = np.lib.format.open_memmap(root / "offsets.npy", mode="w+", dtype=np.int64, shape=(ordered.rows + 1,))
        resources.callback(offsets._mmap.close)
        handle = resources.enter_context((root / "keys.bin").open("xb"))
        sink = resources.enter_context(pa.OSFile(str(root / "payload.arrow"), "wb"))
        writer = resources.enter_context(pa.ipc.new_file(sink, payload_schema))
        position, total_bytes, previous = 0, 0, None
        offsets[0] = 0
        for batch in relations.scan_batches(ordered, columns=[KEY, *payload_fields], batch_size=8192):
            array = batch.column(KEY)
            if array.null_count:
                raise ValueError("Ownership lookup keys cannot be NULL")
            buffers = array.buffers()
            raw = np.frombuffer(buffers[1], dtype=np.int32)[array.offset : array.offset + len(array) + 1]
            base, stop = int(raw[0]), int(raw[-1])
            offsets[position : position + len(array) + 1] = total_bytes + raw.astype(np.int64) - base
            key_bytes = memoryview(buffers[2])[base:stop]
            handle.write(key_bytes)
            key_digest.update(key_bytes)
            if unique:
                previous = _unique_last(array, previous)
            for piece in relations._bounded_batches([batch.select(payload_fields)], IPC_BATCH_BYTES):
                for record_batch in piece.to_batches():
                    writer.write_batch(record_batch)
                    boundaries.append(boundaries[-1] + len(record_batch))
            position += len(array)
            total_bytes += stop - base
        if position != ordered.rows or boundaries[-1] != ordered.rows:
            raise ValueError("Ownership typed payload row coverage changed")
        offsets.flush()
    np.save(root / "payload_offsets.npy", np.asarray(boundaries, dtype=np.int64), allow_pickle=False)
    return {"keys": key_digest.hexdigest(), "payload": _content_sha(root / "payload.arrow")}


def build_index(path: Path, keys: tuple[str, ...], root: Path, *, unique: bool = False) -> dict:
    """Build sorted, typed ownership payloads and an exact collision-checked index."""
    root.mkdir(parents=True, exist_ok=True)
    source_state, source_digest = _physical_state(path), _content_sha(path)
    schema = pq.read_schema(path)
    _validate_schema(schema, keys)
    ordered = _ordered_payload(path, schema, keys, root)
    payload_fields = [name for name in schema.names if name not in keys]
    written = _write_sidecars(ordered, payload_fields, root, unique=unique)
    group_rows = _write_groups(ordered, root)
    with pq.ParquetFile(ordered.paths[0]) as reader:
        groups = [0]
        for number in range(reader.num_row_groups):
            groups.append(groups[-1] + reader.metadata.row_group(number).num_rows)
    descriptor: dict = {
        "path": str(ordered.paths[0]),
        "offsets": str(root / "offsets.npy"),
        "keys": str(root / "keys.bin"),
        "payload": str(root / "payload.arrow"),
        "payload_offsets": str(root / "payload_offsets.npy"),
        "key_fields": list(keys),
        "schema": base64.b64encode(schema.serialize().to_pybytes()).decode("ascii"),
        "row_groups": groups,
        "rows": ordered.rows,
        "group_rows": group_rows,
    }
    descriptor.update({name: str(root / (name + ".npy")) for name in GROUP_SCHEMA.names})
    if _physical_state(path) != source_state or _content_sha(path) != source_digest:
        raise ValueError("Ownership index source changed during construction")
    descriptor["physical_states"] = {
        name: {"path": str(Path(descriptor[name]).resolve()), "state": _physical_state(Path(descriptor[name]))}
        for name in INDEX_FILES
    } | {"source": {"path": str(path.resolve()), "state": source_state}}
    descriptor["content_sha256"] = {
        name: written[name] if name in written else _content_sha(Path(identity["path"]))
        for name, identity in descriptor["physical_states"].items()
    }
    return descriptor


def _physical_state(path: Path) -> list[int]:
    value = path.stat()
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns]


def _content_sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_index_state(descriptor: dict, *, content: bool = True) -> None:
    """Check every private index file and source at finite phase boundaries."""
    states = descriptor["physical_states"]
    if set(states) != {"source", *INDEX_FILES} or set(descriptor["content_sha256"]) != set(states):
        raise ValueError("Ownership index source closure changed")
    for name, identity in states.items():
        if name != "source" and str(Path(descriptor[name]).resolve()) != identity["path"]:
            raise ValueError("Ownership index file binding changed")
        path = Path(identity["path"])
        if (
            _physical_state(path) != identity["state"]
            or (content and _content_sha(path) != descriptor["content_sha256"][name])
            or _physical_state(path) != identity["state"]
        ):
            raise ValueError("Ownership index source or sidecar changed")


def _validate_offsets(offsets: np.ndarray, rows: int, size: int) -> None:
    if offsets.ndim != 1 or offsets.dtype != np.dtype(np.int64) or len(offsets) != rows + 1:
        raise ValueError("Ownership lookup offset type or coverage changed")
    if offsets[0] != 0 or offsets[-1] != size:
        raise ValueError("Ownership lookup byte coverage changed")
    previous = -1
    for start in range(0, len(offsets), 65536):
        values = offsets[start : start + 65536]
        if values[0] <= previous or np.any(values < 0) or np.any(values > size) or np.any(values[1:] <= values[:-1]):
            raise ValueError("Ownership lookup byte spans changed")
        if (start and values[0] - previous > IPC_BATCH_BYTES) or np.any(values[1:] - values[:-1] > IPC_BATCH_BYTES):
            raise MemoryError("Ownership lookup byte span exceeds the private memory budget")
        previous = int(values[-1])


class _CacheBudget:
    def __init__(self, limit: int) -> None:
        if type(limit) is not int or limit < 0:
            raise ValueError("Ownership cache budget must be a nonnegative integer")
        self.limit, self.used, self.peak = limit, 0, 0
        self.lock = Lock()

    def claim(self, amount: int) -> bool:
        with self.lock:
            if self.used + amount > self.limit:
                return False
            self.used += amount
            self.peak = max(self.peak, self.used)
            return True

    def release(self, amount: int) -> None:
        with self.lock:
            self.used -= amount
            if self.used < 0:
                raise ValueError("Ownership cache lifetime accounting changed")


def _normalization_metadata(info: str) -> dict:
    value = json.loads(info)
    if (
        not isinstance(value, dict)
        or any(name not in value for name in METADATA_FIELDS)
        or any(type(value[name]) is not str for name in METADATA_FIELDS[:2])
        or any(type(value[name]) is not int for name in METADATA_FIELDS[2:])
    ):
        raise ValueError("Native ownership occurrence metadata changed")
    return {name: value[name] for name in METADATA_FIELDS}


class FileKeyLookup:
    """Read every exact ownership span from mapped Arrow payloads."""

    def __init__(
        self, descriptor: dict, *, cache_budget: _CacheBudget | None = None, normalization_metadata: bool = False
    ) -> None:
        self.descriptor, self.closed, self.validated = descriptor, False, False
        self.resources = ExitStack()
        self._mapped_arrays, self.group_arrays = [], {}
        self.offsets, self.payload_offsets, self.keys, self.ipc_reader = None, None, None, None
        self.batches = OrderedDict()
        self.cache_budget, self.cached, self.cached_bytes = cache_budget, None, 0
        self.normalization_metadata = normalization_metadata
        self.last_key, self.last_span = None, (0, 0)
        try:
            validate_index_state(descriptor)
            self._open(descriptor)
            self._validate_layout()
            self._validate_key_rows()
            self._validate_group_spans()
            self._load_columns()
            validate_index_state(descriptor)
            self.validated = True
        except BaseException:
            self.close()
            raise

    def _open_array(self, path: str) -> np.ndarray:
        owner = np.load(path, mmap_mode="r", allow_pickle=False)
        self._mapped_arrays.append(owner)
        self.resources.callback(owner._mmap.close)
        return np.asarray(owner)

    def _open(self, descriptor: dict) -> None:
        self.offsets = self._open_array(descriptor["offsets"])
        key_size = Path(descriptor["keys"]).stat().st_size
        if key_size:
            self.keys = np.memmap(descriptor["keys"], dtype=np.uint8, mode="r")
            self._mapped_arrays.append(self.keys)
            self.resources.callback(self.keys._mmap.close)
        self.payload_offsets = self._open_array(descriptor["payload_offsets"])
        self.schema = pa.ipc.read_schema(pa.BufferReader(base64.b64decode(descriptor["schema"], validate=True)))
        self.key_fields = tuple(descriptor["key_fields"])
        self.field_names = tuple(self.schema.names)
        self.payload_fields = tuple(name for name in self.field_names if name not in self.key_fields)
        self.reader = pq.ParquetFile(descriptor["path"])
        self.resources.callback(self.reader.close)
        self.ipc_input = pa.memory_map(descriptor["payload"], "r")
        self.resources.callback(self.ipc_input.close)
        self.ipc_reader = pa.ipc.open_file(self.ipc_input)
        self.group_arrays = {name: self._open_array(descriptor[name]) for name in GROUP_SCHEMA.names}

    def _validate_layout(self) -> None:
        rows = self.descriptor["rows"]
        if type(rows) is not int or rows < 0 or self.reader.metadata.num_rows != rows:
            raise ValueError("Ownership lookup row coverage changed")
        _validate_schema(self.schema, self.key_fields)
        indexed = pa.schema([*self.schema, (KEY, pa.binary())], metadata=self.schema.metadata)
        payload = pa.schema([self.schema.field(name) for name in self.payload_fields], metadata=self.schema.metadata)
        if not self.reader.schema_arrow.equals(indexed, check_metadata=True) or not self.ipc_reader.schema.equals(
            payload, check_metadata=True
        ):
            raise ValueError("Ownership lookup typed payload schema changed")
        _validate_offsets(self.offsets, rows, Path(self.descriptor["keys"]).stat().st_size)
        groups = [0]
        for number in range(self.reader.num_row_groups):
            groups.append(groups[-1] + self.reader.metadata.row_group(number).num_rows)
        if self.descriptor["row_groups"] != groups or any(
            type(value) is not int for value in self.descriptor["row_groups"]
        ):
            raise ValueError("Ownership lookup Parquet boundaries changed")
        count = self.descriptor["group_rows"]
        if type(count) is not int or count < 0:
            raise ValueError("Ownership exact group coverage changed")
        for name, array in self.group_arrays.items():
            dtype = np.dtype(np.uint64 if name == "digest" else np.int64)
            if array.ndim != 1 or array.dtype != dtype or len(array) != count:
                raise ValueError("Ownership exact group array type or coverage changed")
        self._validate_payload_batches(rows)

    def _validate_payload_batches(self, rows: int) -> None:
        boundaries = self.payload_offsets
        assert boundaries is not None
        if (
            boundaries.ndim != 1
            or boundaries.dtype != np.dtype(np.int64)
            or len(boundaries) != self.ipc_reader.num_record_batches + 1
            or boundaries[0] != 0
            or boundaries[-1] != rows
        ):
            raise ValueError("Ownership payload offset type or byte spans changed")
        for number in range(self.ipc_reader.num_record_batches):
            batch = self.ipc_reader.get_batch(number)
            if len(batch) != int(boundaries[number + 1] - boundaries[number]) or not len(batch):
                raise ValueError("Ownership payload byte spans changed")
            if batch.nbytes > IPC_BATCH_BYTES:
                raise MemoryError("Ownership payload batch exceeds the private memory budget")

    def _validate_key_rows(self) -> None:
        position, total_bytes, previous = 0, 0, None
        digest = hashlib.sha256()
        assert self.offsets is not None
        for batch in self.reader.iter_batches(columns=[KEY, *self.key_fields], batch_size=8192, use_threads=False):
            array = batch.column(KEY)
            if array.null_count:
                raise ValueError("Ownership key rows cannot be NULL")
            if not pc.all(pc.equal(array, _encoded_keys(batch, self.key_fields))).as_py():
                raise ValueError("Ownership key fields and literal bytes changed")
            if len(array):
                if (previous is not None and array[0].as_py() < previous) or (
                    len(array) > 1 and pc.any(pc.less(array.slice(1), array.slice(0, len(array) - 1))).as_py()
                ):
                    raise ValueError("Ownership key rows are unordered")
                previous = array[-1].as_py()
            buffers = array.buffers()
            raw = np.frombuffer(buffers[1], dtype=np.int32)[array.offset : array.offset + len(array) + 1]
            first, last = int(raw[0]), int(raw[-1])
            expected = total_bytes + raw.astype(np.int64) - first
            if not np.array_equal(self.offsets[position : position + len(array) + 1], expected):
                raise ValueError("Ownership key row boundaries changed")
            digest.update(memoryview(buffers[2])[first:last])
            position += len(array)
            total_bytes += last - first
        if position != self.descriptor["rows"] or digest.hexdigest() != self.descriptor["content_sha256"]["keys"]:
            raise ValueError("Ownership key rows and literal bytes changed")

    def _groups_in_position_order(self) -> Iterator[dict]:
        count = self.descriptor["group_rows"]
        if count * 8 <= IPC_BATCH_BYTES:
            order = np.argsort(self.group_arrays["start"], kind="stable")
            for number in order:
                yield {name: int(array[number]) for name, array in self.group_arrays.items()}
            return
        with TemporaryDirectory(prefix="ownership-groups-") as temporary:
            root = Path(temporary)
            batches = (
                pa.RecordBatch.from_arrays(
                    [pa.array(array[start : start + 65536]) for array in self.group_arrays.values()],
                    schema=GROUP_SCHEMA,
                )
                for start in range(0, count, 65536)
            )
            ordered = relations.sort_relation(
                batches, GROUP_SCHEMA, ("start",), root / "groups.parquet", memory_bytes=IPC_BATCH_BYTES * 8
            )
            yield from relations.scan_rows(ordered)

    def _validate_group_spans(self) -> None:
        end, previous, last_digest, last_start = 0, None, -1, -1
        for begin in range(0, self.descriptor["group_rows"], 65536):
            digest = self.group_arrays["digest"][begin : begin + 65536]
            start = self.group_arrays["start"][begin : begin + 65536]
            if len(digest) and (
                int(digest[0]) < last_digest or (int(digest[0]) == last_digest and int(start[0]) <= last_start)
            ):
                raise ValueError("Ownership group digest ordering changed")
            if np.any(digest[1:] < digest[:-1]) or np.any((digest[1:] == digest[:-1]) & (start[1:] <= start[:-1])):
                raise ValueError("Ownership group digest ordering changed")
            if len(digest):
                last_digest, last_start = int(digest[-1]), int(start[-1])
        for span in self._groups_in_position_order():
            start, stop = span["start"], span["stop"]
            if start != end or stop <= start or stop > self.descriptor["rows"]:
                raise ValueError("Ownership exact groups have gaps or overlaps")
            value = self._key(start)
            if value != self._key(stop - 1) or previous == value or span["digest"] != _key_digest(value):
                raise ValueError("Ownership exact group literal span changed")
            previous, end = value, stop
        if end != self.descriptor["rows"]:
            raise ValueError("Ownership exact groups changed complete row coverage")

    def _key(self, position: int) -> bytes:
        if self.keys is None:
            raise ValueError("Ownership key bytes are empty")
        assert self.offsets is not None
        return self.keys._mmap[int(self.offsets[position]) : int(self.offsets[position + 1])]

    def _check_open(self) -> None:
        if self.closed:
            raise ValueError("Ownership lookup is closed")

    def span(self, values: tuple) -> tuple[int, int]:
        self._check_open()
        if not isinstance(values, tuple):
            raise TypeError("Ownership lookup keys must be tuples")
        if len(values) != len(self.key_fields):
            raise ValueError("Ownership lookup key shape changed")
        key = encode_key(values)
        if key == self.last_key:
            return self.last_span
        value = np.uint64(_key_digest(key))
        low = int(np.searchsorted(self.group_arrays["digest"], value, side="left"))
        high = int(np.searchsorted(self.group_arrays["digest"], value, side="right"))
        result = (0, 0)
        for number in range(low, high):
            start = int(self.group_arrays["start"][number])
            if self._key(start) == key:
                result = start, int(self.group_arrays["stop"][number])
                break
        self.last_key, self.last_span = key, result
        return result

    def _matching_batches(self, values: tuple, fields: tuple[str, ...]) -> Iterator[tuple[int, pa.RecordBatch]]:
        if any(field not in self.payload_fields for field in fields):
            raise ValueError("Projection requests an absent payload field")
        start, stop = self.span(values)
        if start == stop:
            return
        first = int(np.searchsorted(self.payload_offsets, start, side="right") - 1)
        last = int(np.searchsorted(self.payload_offsets, stop - 1, side="right") - 1)
        for number in range(first, last + 1):
            self._check_open()
            assert self.payload_offsets is not None
            if number not in self.batches:
                self.batches[number] = self.ipc_reader.get_batch(number)
                while len(self.batches) > 2:
                    self.batches.popitem(last=False)
            self.batches.move_to_end(number)
            begin, end = max(start, int(self.payload_offsets[number])), min(stop, int(self.payload_offsets[number + 1]))
            yield (
                begin,
                self.batches[number].slice(begin - int(self.payload_offsets[number]), end - begin).select(fields),
            )

    def rows(self, values: tuple) -> Iterator[tuple[int, dict]]:
        """Return every original typed row, including all duplicate positions."""
        keys = (
            dict(zip(self.key_fields, values, strict=True))
            if isinstance(values, tuple) and len(values) == len(self.key_fields)
            else {}
        )
        for begin, batch in self._matching_batches(values, self.payload_fields):
            for position, payload in enumerate(batch.to_pylist(), begin):
                self._check_open()
                row = keys | payload
                yield position, {name: row[name] for name in self.field_names}

    def column_values(self, values: tuple, field: str) -> Iterator:
        """Return an exact source payload column for every matching occurrence."""
        if field not in self.payload_fields:
            raise ValueError("Projection requests an absent payload field")
        if self.cached is not None and field in self.cached:
            start, stop = self.span(values)
            for position in range(start, stop):
                self._check_open()
                yield self.cached[field][position]
            return
        for _, batch in self._matching_batches(values, (field,)):
            for value in batch.column(field).to_pylist():
                self._check_open()
                yield value

    def payload_tuples(self, values: tuple, fields: tuple[str, ...]) -> Iterator[tuple[int, tuple]]:
        """Return exact source payload projections with stable row positions."""
        if any(field not in self.payload_fields for field in fields):
            raise ValueError("Projection requests an absent payload field")
        if self.cached is not None and all(field in self.cached for field in fields):
            start, stop = self.span(values)
            for position in range(start, stop):
                self._check_open()
                yield position, tuple(self.cached[field][position] for field in fields)
            return
        for begin, batch in self._matching_batches(values, fields):
            columns = [batch.column(field).to_pylist() for field in fields]
            rows = zip(*columns, strict=True) if columns else (() for _ in range(len(batch)))
            for position, row in enumerate(rows, begin):
                self._check_open()
                yield position, row

    def _load_columns(self) -> None:
        if self.cache_budget is None:
            return
        names = self.payload_fields
        if self.normalization_metadata:
            if names != ("protein", "start", "info"):
                raise ValueError("Occurrence cache source projection changed")
            names = ("protein", "start", "metadata")
        rows = self.descriptor["rows"]
        base = sys.getsizeof(dict.fromkeys(names)) + sum(
            sys.getsizeof(name) + sys.getsizeof([None] * 0) + rows * 8 for name in names
        )
        if self.normalization_metadata:
            base += sum(sys.getsizeof(name) for name in METADATA_FIELDS)
        if not self.cache_budget.claim(base):
            return
        self.cached_bytes = base
        columns = {name: [None] * rows for name in names}
        try:
            if self._fill_columns(columns):
                self.cached = columns
            else:
                columns.clear()
                self.cache_budget.release(self.cached_bytes)
                self.cached_bytes = 0
        except BaseException:
            columns.clear()
            self.cache_budget.release(self.cached_bytes)
            self.cached_bytes = 0
            raise

    def _fill_columns(self, columns: dict) -> bool:
        position = 0
        for number in range(self.ipc_reader.num_record_batches):
            batch = self.ipc_reader.get_batch(number)
            reservation = (64 if self.normalization_metadata else 4) * batch.nbytes + 1024 * len(batch)
            if not self.cache_budget.claim(reservation):
                return False
            retained = 0
            try:
                values, claimed = self._decoded_columns(batch)
                if claimed > reservation:
                    raise MemoryError("Ownership decoded batch exceeds its reserved memory budget")
                for name, chunk in values.items():
                    columns[name][position : position + len(batch)] = chunk
                if values:
                    del chunk
                values.clear()
                self.cached_bytes += claimed
                retained = claimed
            finally:
                self.cache_budget.release(reservation - retained)
            position += len(batch)
        if position != self.descriptor["rows"]:
            raise ValueError("Ownership resident cache changed row coverage")
        return True

    def _decoded_columns(self, batch: pa.RecordBatch) -> tuple[dict, int]:
        values = {name: batch.column(name).to_pylist() for name in self.payload_fields}
        if self.normalization_metadata:
            values["metadata"] = [_normalization_metadata(info) for info in values.pop("info")]
        size = sum(sys.getsizeof(value) for column in values.values() for value in column)
        if self.normalization_metadata:
            size += sum(sys.getsizeof(value) for row in values["metadata"] for value in row.values())
        return values, size

    def close(self) -> None:
        """Release cache, mmap views and readers even after a failed phase guard."""
        if self.closed:
            return
        self.closed = True
        try:
            if self.validated:
                validate_index_state(self.descriptor)
        finally:
            if self.cached_bytes:
                self.cache_budget.release(self.cached_bytes)
                self.cached_bytes = 0
            self.cached = None
            self.batches.clear()
            self.group_arrays.clear()
            self.offsets, self.payload_offsets, self.ipc_reader, self.keys = None, None, None, None
            self.last_key, self.last_span = None, (0, 0)
            self.resources.close()


REQUEST_SCHEMA = pa.schema([("form", pa.string()), ("protein", pa.string())])
ROW_OWNER_SCHEMA = pa.schema([(name, pa.string()) for name in ("run", "scan", "rank", "charge", "form", "protein")])
OFFERED_SCHEMA = pa.schema(
    [("form", pa.string()), ("protein", pa.string()), ("start", pa.int64()), ("info", pa.string())]
)
PRIMARY_SCHEMA = pa.schema(
    [(name, pa.string()) for name in ("run", "scan", "rank", "charge", "form", "protein", "owners")]
)
QUERY_FIELDS = ("run", "scan", "rank", "charge", "form")


class AssignmentFiles:
    """Own finite native-request and independent acquisition join stages."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.requested = root / "requested.parquet"
        self.row_owners = root / "row_owners.parquet"
        self.offered = root / "offered.parquet"
        self.owner_lookup = None
        self.offered_lookup = None
        self.primary_lookup = None
        self.pin_counts = None
        self.primary_writer = None
        self.primary_generation = 0
        self.cache_budget = _CacheBudget(CACHE_BYTES)

    def prepare_row_owners(self) -> None:
        self.owner_lookup = FileKeyLookup(
            build_index(self.row_owners, QUERY_FIELDS, self.root / "row_owner_index"), cache_budget=self.cache_budget
        )

    def prepare_lookups(self, offered: dict | None = None) -> None:
        self.prepare_row_owners()
        descriptor = (
            offered if offered is not None else build_index(self.offered, ("form",), self.root / "offered_index")
        )
        self.offered_lookup = FileKeyLookup(descriptor, cache_budget=self.cache_budget, normalization_metadata=True)

    def validate_lookups(self) -> None:
        """Check every scientific lookup before outputs can be published."""
        for lookup in (self.owner_lookup, self.offered_lookup, self.primary_lookup):
            if lookup is not None:
                validate_index_state(lookup.descriptor)

    def row_proteins(self, query: tuple) -> list[str]:
        return sorted(self.owner_lookup.column_values(query, "protein"))

    def offered_owners(self, form: str) -> dict:
        result, starts = {}, {}
        lookup = self.offered_lookup
        if lookup.cached is not None:
            start, stop = lookup.span((form,))
            for position in range(start, stop):
                protein, begin = lookup.cached["protein"][position], lookup.cached["start"][position]
                if protein not in starts or begin < starts[protein]:
                    starts[protein] = begin
                    result[protein] = lookup.cached["metadata"][position]
            return result
        for _, (protein, start, info) in lookup.payload_tuples((form,), ("protein", "start", "info")):
            if protein not in starts or start < starts[protein]:
                starts[protein] = start
                result[protein] = _normalization_metadata(info)
        return result

    def begin_xml(self) -> None:
        if self.primary_lookup is not None:
            self.primary_lookup.close()
            self.primary_lookup = None
            self.pin_counts._mmap.close()
            self.pin_counts = None
            shutil.rmtree(self.root / f"primary_index-{self.primary_generation}")
        self.primary_generation += 1
        self.primary_path = self.root / "primary.parquet"
        self.primary_writer = pq.ParquetWriter(self.primary_path, PRIMARY_SCHEMA, compression="zstd")
        self.primary_pending = []

    def record_primary(self, query: tuple, protein: str, owners: list[str]) -> None:
        encode_key(query)
        self.primary_pending.append(
            dict(zip(QUERY_FIELDS, query, strict=True))
            | {"protein": protein, "owners": json.dumps(owners, separators=(",", ":"))}
        )
        if len(self.primary_pending) >= 16384:
            self.primary_writer.write_table(pa.Table.from_pylist(self.primary_pending, schema=PRIMARY_SCHEMA))
            self.primary_pending.clear()

    def finish_xml(self) -> None:
        if self.primary_pending:
            self.primary_writer.write_table(pa.Table.from_pylist(self.primary_pending, schema=PRIMARY_SCHEMA))
        self.primary_writer.close()
        self.primary_writer = None
        descriptor = build_index(
            self.primary_path, QUERY_FIELDS, self.root / f"primary_index-{self.primary_generation}", unique=True
        )
        self.primary_lookup = FileKeyLookup(descriptor, cache_budget=self.cache_budget)
        self.pin_counts = np.lib.format.open_memmap(
            self.root / "pin_counts.npy", mode="w+", dtype=np.int64, shape=(descriptor["rows"],)
        )
        self.pin_counts[:] = 0

    def primary(self, query: tuple) -> tuple[int, dict] | None:
        result = next(self.primary_lookup.payload_tuples(query, ("protein", "owners")), None)
        if result is None:
            return None
        position, (protein, owners) = result
        return position, {"protein": protein, "owners": owners}

    def join_counts(self) -> tuple[int, int, int]:
        assert self.pin_counts is not None
        joined_hits = joined_rows = 0
        for start in range(0, len(self.pin_counts), 65536):
            values = self.pin_counts[start : start + 65536]
            joined_hits += int(np.count_nonzero(values))
            joined_rows += int(values.sum())
        return len(self.pin_counts), joined_hits, joined_rows

    def close(self) -> None:
        """Release all stage readers even when a final provenance check fails."""
        with ExitStack() as resources:
            for lookup in (self.owner_lookup, self.offered_lookup, self.primary_lookup):
                if lookup is not None:
                    resources.callback(lookup.close)
            if self.pin_counts is not None:
                resources.callback(self.pin_counts._mmap.close)
                self.pin_counts = None
            if self.primary_writer is not None:
                resources.callback(self.primary_writer.close)
                self.primary_writer = None
