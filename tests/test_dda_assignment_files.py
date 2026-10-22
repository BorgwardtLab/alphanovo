"""Exact file-backed native ownership keys and independent shared-hit counts."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pyarrow as pa
import pytest

from scripts.dda_search import assignment_files, protein_assignments

INDEX_SCHEMA = pa.schema([("form", pa.string()), ("protein", pa.string())])


def _index(root, rows, *, schema=INDEX_SCHEMA, keys=("form",)):
    path = root / "rows.parquet"
    assignment_files.relations.write_rows(path, schema, rows)
    return assignment_files.build_index(path, keys, root / "index")


def test_variable_length_keys_preserve_all_cross_row_group_occurrences(tmp_path):
    schema = pa.schema([("form", pa.string()), ("protein", pa.string()), ("start", pa.int64())])
    rows = [{"form": "shared", "protein": f"protein-{index}", "start": index} for index in range(65540)]
    rows.extend(
        [{"form": value, "protein": "literal", "start": 0} for value in ('a"b', "a\\b", "\u03b1", "", "shared!")]
    )
    descriptor = _index(tmp_path, reversed(rows), schema=schema)
    with closing(assignment_files.FileKeyLookup(descriptor)) as lookup:
        actual = list(lookup.payload_tuples(("shared",), ("protein", "start")))
        assert len(actual) == 65540
        assert {start for _, (_, start) in actual} == set(range(65540))
        for value in ('a"b', "a\\b", "\u03b1", "", "shared!"):
            assert [payload for _, payload in lookup.payload_tuples((value,), ("protein", "start"))] == [("literal", 0)]
        assert list(lookup.column_values(("absent",), "protein")) == []


def test_compound_hit_identity_preserves_exact_fields_and_repeated_pin_counts(tmp_path):
    with closing(assignment_files.AssignmentFiles(tmp_path)) as population:
        population.begin_xml()
        query = ("run", "7", "1", "2", '["PEPTLDEK",false,[]]')
        other = ("run", "7", "2", "2", '["PEPTLDEK",false,[]]')
        population.record_primary(query, "target", ["target", "rev_decoy"])
        population.record_primary(other, "unmatched", ["unmatched"])
        population.finish_xml()
        position, annotation = population.primary(query)
        assert annotation["protein"] == "target"
        population.pin_counts[position] += 2
        assert population.primary(("run", "7", "1", "3", query[-1])) is None
        assert population.join_counts() == (2, 1, 2)
        population.begin_xml()
        assert not (tmp_path / "primary_index-1").exists()
        population.finish_xml()
        assert population.primary(query) is None
        assert population.join_counts() == (0, 0, 0)


def test_duplicate_xml_hit_cannot_become_a_complete_join(tmp_path):
    with closing(assignment_files.AssignmentFiles(tmp_path)) as population:
        population.begin_xml()
        query = ("run", "7", "1", "2", "form")
        population.record_primary(query, "target", ["target"])
        population.record_primary(query, "target", ["target"])
        with pytest.raises(ValueError, match="repeats an exact hit"):
            population.finish_xml()


def test_closed_empty_lookup_cannot_claim_absence(tmp_path):
    descriptor = _index(tmp_path, [], schema=pa.schema([("form", pa.string())]))
    lookup = assignment_files.FileKeyLookup(descriptor)
    lookup.close()
    lookup.close()
    with pytest.raises(ValueError, match="closed"):
        list(lookup.payload_tuples(("missing",), ()))


def test_failed_lookup_constructor_releases_every_opened_mmap(tmp_path, monkeypatch):
    descriptor = _index(tmp_path, [{"form": "present"}], schema=pa.schema([("form", pa.string())]))
    opened = []
    original_load, original_memmap = assignment_files.np.load, assignment_files.np.memmap

    def load(*args, **kwargs):
        array = original_load(*args, **kwargs)
        opened.append(array)
        return array

    def memmap(*args, **kwargs):
        array = original_memmap(*args, **kwargs)
        opened.append(array)
        return array

    monkeypatch.setattr(assignment_files.np, "load", load)
    monkeypatch.setattr(assignment_files.np, "memmap", memmap)

    # A damaged payload fails after both key sidecars have been opened.
    def damaged_file(*args, **kwargs):
        raise pa.ArrowInvalid("damaged Parquet header")

    monkeypatch.setattr(assignment_files.pq, "ParquetFile", damaged_file)
    with pytest.raises(pa.ArrowInvalid):
        assignment_files.FileKeyLookup(descriptor)
    assert opened
    assert all(array._mmap.closed for array in opened)


def test_duplicate_validation_failure_closes_its_writable_offset_mmap(tmp_path, monkeypatch):
    source = tmp_path / "duplicate.parquet"
    schema = pa.schema([("form", pa.string())])
    assignment_files.relations.write_rows(source, schema, [{"form": "same"}, {"form": "same"}])
    opened = []
    original = assignment_files.np.lib.format.open_memmap

    def open_memmap(*args, **kwargs):
        array = original(*args, **kwargs)
        opened.append(array)
        return array

    monkeypatch.setattr(assignment_files.np.lib.format, "open_memmap", open_memmap)
    with pytest.raises(ValueError, match="repeats an exact hit"):
        assignment_files.build_index(source, ("form",), tmp_path / "index", unique=True)
    assert len(opened) == 1
    assert all(array._mmap.closed for array in opened)


def test_projected_payload_reconstructs_exact_unicode_null_and_int64_fields(tmp_path):
    schema = pa.schema(
        [("start", pa.int64()), ("first", pa.string()), ("detail", pa.string()), ("second", pa.string())]
    )
    rows = [
        {"start": -(2**63), "first": '\u03b1\u0000\\"', "detail": None, "second": ""},
        {"start": 2**63 - 1, "first": '\u03b1\u0000\\"', "detail": '\u03b2\\"', "second": ""},
    ]
    descriptor = _index(tmp_path, rows, schema=schema, keys=("second", "first"))
    with closing(assignment_files.FileKeyLookup(descriptor)) as lookup:
        actual = list(lookup.payload_tuples(("", '\u03b1\u0000\\"'), ("start", "detail")))
        assert actual == [(index, (row["start"], row["detail"])) for index, row in enumerate(rows)]
        assert lookup.schema == schema
        assert lookup.payload_fields == ("start", "detail")


@pytest.mark.parametrize("sidecar", ["offsets", "payload_offsets"])
@pytest.mark.parametrize("damage", ["dtype", "repeated", "bounds"])
def test_damaged_byte_spans_fail_before_lookup_can_claim_absence(tmp_path, sidecar, damage):
    descriptor = _index(tmp_path, [{"form": "a", "protein": "p"}, {"form": "b", "protein": "q"}])
    offsets = assignment_files.np.load(descriptor[sidecar], allow_pickle=False)
    if damage == "dtype":
        offsets = offsets.astype(assignment_files.np.float64)
    elif damage == "repeated":
        offsets[1] = offsets[0]
    else:
        offsets[1] = offsets[-1] + 1
    assignment_files.np.save(descriptor[sidecar], offsets, allow_pickle=False)
    with pytest.raises(ValueError, match=r"offset type|byte spans"):
        assignment_files.FileKeyLookup(descriptor)


def test_ownership_payload_rejects_unoffered_numeric_types(tmp_path):
    source = tmp_path / "rows.parquet"
    schema = pa.schema([("form", pa.string()), ("score", pa.float64())])
    assignment_files.relations.write_rows(source, schema, [{"form": "a", "score": 1.25}])
    with pytest.raises(ValueError, match="string or int64"):
        assignment_files.build_index(source, ("form",), tmp_path / "index")


def test_oversized_payload_fails_with_its_writable_mmap_closed(tmp_path, monkeypatch):
    source = tmp_path / "rows.parquet"
    schema = pa.schema([("form", pa.string()), ("protein", pa.string()), (assignment_files.KEY, pa.binary())])
    assignment_files.relations.write_rows(
        source,
        schema,
        [{"form": "a", "protein": "p" * 4096, assignment_files.KEY: assignment_files.encode_key(("a",))}],
    )
    ordered = assignment_files.relations.Relation((source,), schema, (assignment_files.KEY,), 1)
    opened = []
    original = assignment_files.np.lib.format.open_memmap

    def open_memmap(*args, **kwargs):
        array = original(*args, **kwargs)
        opened.append(array)
        return array

    monkeypatch.setattr(assignment_files, "IPC_BATCH_BYTES", 1024)
    monkeypatch.setattr(assignment_files.np.lib.format, "open_memmap", open_memmap)
    directory = tmp_path / "index"
    directory.mkdir()
    with pytest.raises(MemoryError, match="memory budget"):
        assignment_files._write_sidecars(ordered, ["protein"], directory, unique=False)
    assert len(opened) == 1
    assert all(array._mmap.closed for array in opened)


def test_malformed_lookup_tuple_cannot_claim_absence(tmp_path):
    descriptor = _index(tmp_path, [{"form": "a", "protein": "p"}])
    with (
        closing(assignment_files.FileKeyLookup(descriptor)) as lookup,
        pytest.raises(ValueError, match="key shape"),
    ):
        list(lookup.column_values(("a", "extra"), "protein"))
    with (
        closing(assignment_files.FileKeyLookup(descriptor)) as lookup,
        pytest.raises(TypeError, match="must be tuples"),
    ):
        list(lookup.column_values("a", "protein"))


def test_native_framing_matches_exact_scalar_unicode_nul_and_tuple_order():
    values = [
        ("a", ""),
        ("a", "\x00"),
        ("a\x00", "b"),
        ("a\x01", "c"),
        ("a", "bc"),
        ("ab", "c"),
        ("\u03b1", "β\x00"),
        ("💻", '\\"'),
    ]
    batch = pa.RecordBatch.from_arrays(
        [pa.array([row[number] for row in values]) for number in range(2)], names=["first", "second"]
    )
    encoded = assignment_files._encoded_keys(batch, ("first", "second")).to_pylist()
    assert encoded == [assignment_files.encode_key(row) for row in values]
    assert len(set(encoded)) == len(values)
    assert sorted(zip(values, encoded, strict=True)) == sorted(
        zip(values, encoded, strict=True), key=lambda row: row[1]
    )
    invalid = pa.RecordBatch.from_arrays([pa.array([None], type=pa.string())], names=["first"])
    with pytest.raises(ValueError, match="non-NULL strings"):
        assignment_files._encoded_keys(invalid, ("first",))


def test_compound_key_field_order_is_bound_to_actual_key_rows(tmp_path):
    schema = pa.schema([("first", pa.string()), ("second", pa.string()), ("protein", pa.string())])
    descriptor = _index(
        tmp_path, [{"first": "a", "second": "z", "protein": "p"}], schema=schema, keys=("first", "second")
    )
    descriptor["key_fields"] = ["second", "first"]
    with pytest.raises(ValueError, match="key fields and literal"):
        assignment_files.FileKeyLookup(descriptor)


@pytest.mark.parametrize("damage", ["overlap", "digest", "merged"])
def test_grouped_lookup_requires_complete_exact_homogeneous_spans(tmp_path, damage):
    descriptor = _index(
        tmp_path, [{"form": form, "protein": str(index)} for form in ("a", "b", "c") for index in range(2)]
    )
    arrays = {
        name: assignment_files.np.load(descriptor[name], allow_pickle=False)
        for name in assignment_files.GROUP_SCHEMA.names
    }
    second = int(assignment_files.np.flatnonzero(arrays["start"] == 2)[0])
    if damage == "overlap":
        arrays["start"][second], arrays["stop"][second] = 1, 3
        assert int((arrays["stop"] - arrays["start"]).sum()) == descriptor["rows"]
    elif damage == "digest":
        arrays["digest"][:] = 0
        order = assignment_files.np.argsort(arrays["start"])
        arrays = {name: value[order] for name, value in arrays.items()}
    else:
        arrays = {
            "digest": assignment_files.np.asarray(
                [assignment_files._key_digest(assignment_files.encode_key(("a",)))], dtype=assignment_files.np.uint64
            ),
            "start": assignment_files.np.asarray([0], dtype=assignment_files.np.int64),
            "stop": assignment_files.np.asarray([6], dtype=assignment_files.np.int64),
        }
        descriptor["group_rows"] = 1
    for name, array in arrays.items():
        assignment_files.np.save(descriptor[name], array, allow_pickle=False)

    with pytest.raises(ValueError, match="exact group"):
        assignment_files.FileKeyLookup(descriptor)


def test_rebound_monotone_offsets_must_match_actual_row_boundaries(tmp_path):
    descriptor = _index(tmp_path, [{"form": "a", "protein": "p"}, {"form": "bb", "protein": "q"}])
    offsets = assignment_files.np.load(descriptor["offsets"], allow_pickle=False)
    offsets[1] += 1
    assignment_files.np.save(descriptor["offsets"], offsets, allow_pickle=False)

    with pytest.raises(ValueError, match="row boundaries"):
        assignment_files.FileKeyLookup(descriptor)


def test_forced_max_uint64_collision_preserves_present_absent_and_duplicate_spans(tmp_path, monkeypatch):
    monkeypatch.setattr(assignment_files, "_key_digest", lambda value: 2**64 - 1)
    rows = [
        {"form": "\u03b1\x00", "protein": "p"},
        {"form": "a", "protein": "q"},
        {"form": "\u03b1\x00", "protein": "r"},
    ]
    descriptor = _index(tmp_path, rows)
    with closing(assignment_files.FileKeyLookup(descriptor)) as lookup:
        assert list(lookup.column_values(("\u03b1\x00",), "protein")) == ["p", "r"]
        assert list(lookup.column_values(("a",), "protein")) == ["q"]
        assert list(lookup.column_values(("absent in the same hash bucket",), "protein")) == []


@pytest.mark.parametrize("projection", ["column", "tuple"])
def test_paused_resident_iterator_releases_cache_and_fails_closed(tmp_path, projection):
    descriptor = _index(tmp_path, [{"form": "a", "protein": "p"}, {"form": "a", "protein": "q"}])
    budget = assignment_files._CacheBudget(1024**2)
    lookup = assignment_files.FileKeyLookup(descriptor, cache_budget=budget)
    column = lookup.cached["protein"]
    references = sys.getrefcount(column)
    iterator = (
        lookup.column_values(("a",), "protein")
        if projection == "column"
        else lookup.payload_tuples(("a",), ("protein",))
    )
    next(iterator)
    assert sys.getrefcount(column) == references
    lookup.close()
    assert budget.used == 0
    assert sys.getrefcount(column) == references - 1
    with pytest.raises(ValueError, match="closed"):
        next(iterator)
    with closing(assignment_files.FileKeyLookup(descriptor, cache_budget=budget)) as replacement:
        assert list(replacement.column_values(("a",), "protein")) == ["p", "q"]
    assert budget.used == 0


@pytest.mark.parametrize("failure", ["oversize", "assignment"])
def test_cache_build_failure_releases_every_reservation(tmp_path, monkeypatch, failure):
    descriptor = _index(tmp_path, [{"form": "a", "protein": "p"}])
    budget = assignment_files._CacheBudget(1024**2)
    if failure == "oversize":
        monkeypatch.setattr(
            assignment_files.FileKeyLookup, "_decoded_columns", lambda self, batch: ({"protein": ["p"]}, 1024**2)
        )
        error = MemoryError
    else:
        monkeypatch.setattr(
            assignment_files.FileKeyLookup,
            "_decoded_columns",
            lambda self, batch: ({"protein": ["p"], "foreign": ["q"]}, 1),
        )
        error = KeyError
    with pytest.raises(error):
        assignment_files.FileKeyLookup(descriptor, cache_budget=budget)
    assert budget.used == 0


@pytest.mark.parametrize("cache_limit", [0, 1, 1024**2])
def test_key_only_and_empty_payloads_preserve_all_rows_and_finite_cache(tmp_path, cache_limit):
    schema = pa.schema([("form", pa.string())])
    budget = assignment_files._CacheBudget(cache_limit)
    for name, rows in (("keys", [{"form": "a"}, {"form": "a"}]), ("empty", [])):
        path = tmp_path / (name + ".parquet")
        assignment_files.relations.write_rows(path, schema, rows)
        descriptor = assignment_files.build_index(path, ("form",), tmp_path / name)
        with closing(assignment_files.FileKeyLookup(descriptor, cache_budget=budget)) as lookup:
            for _ in range(2):
                assert list(lookup.payload_tuples(("a",), ())) == list(enumerate([()] * len(rows)))
            with pytest.raises(ValueError, match="absent payload field"):
                list(lookup.column_values(("a",), "metadata"))
        assert budget.used == 0
        assert budget.peak <= cache_limit


def test_inventory_readers_reuse_independent_thread_lifetimes(tmp_path):
    descriptor = _index(tmp_path, [{"form": "f", "protein": "p"}], keys=("protein",))
    readers = protein_assignments._InventoryReaders(descriptor, 2)
    barrier = Barrier(2)

    def consume():
        first = readers.get()
        barrier.wait(timeout=5)
        assert readers.get() is first
        return id(first), list(first.column_values(("p",), "form"))

    with closing(readers), ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda value: consume(), range(2)))
        assert len({record[0] for record in results}) == 2
        assert [record[1] for record in results] == [["f"], ["f"]]
        assert len(readers.readers) == 2
        assert all(reader.cache_budget.limit == assignment_files.CACHE_BYTES // 2 for reader in readers.readers)
        assert sum(reader.cache_budget.peak for reader in readers.readers) <= assignment_files.CACHE_BYTES
    assert all(reader.closed for reader in readers.readers)
    assert all(reader.cache_budget.used == 0 for reader in readers.readers)
    with pytest.raises(ValueError, match="phase is closed"):
        readers.get()


@pytest.mark.parametrize(
    ("field", "value"), [("previous", ["A"]), ("following", {"residue": "A"}), ("ntt", True), ("nmc", 1.0)]
)
def test_occurrence_cache_rejects_nonflat_selected_metadata_without_budget_leak(tmp_path, field, value):
    info = {"previous": "A", "following": "K", "ntt": 2, "nmc": 0}
    info[field] = value
    descriptor = _index(
        tmp_path,
        [{"form": "f", "protein": "p", "start": 0, "info": json.dumps(info)}],
        schema=assignment_files.OFFERED_SCHEMA,
    )
    budget = assignment_files._CacheBudget(1024**2)
    with pytest.raises(ValueError, match="occurrence metadata changed"):
        assignment_files.FileKeyLookup(descriptor, cache_budget=budget, normalization_metadata=True)
    assert budget.used == 0
    with closing(assignment_files.FileKeyLookup(descriptor)) as lookup:
        assert json.loads(next(lookup.column_values(("f",), "info"))) == info


def test_partial_group_array_creation_releases_earlier_writable_mmaps(tmp_path, monkeypatch):
    original = assignment_files.np.lib.format.open_memmap
    opened = []

    def open_memmap(filename, *args, **kwargs):
        if Path(filename).name == "stop.npy":
            raise OSError("index write interrupted")
        array = original(filename, *args, **kwargs)
        opened.append(array)
        return array

    monkeypatch.setattr(assignment_files.np.lib.format, "open_memmap", open_memmap)
    with pytest.raises(OSError, match="write interrupted"):
        _index(tmp_path, [{"form": "a", "protein": "p"}])
    assert len(opened) == 3
    assert all(array._mmap.closed for array in opened)


def test_inventory_worker_cap_is_checked_before_extra_cache_construction(tmp_path, monkeypatch):
    descriptor = _index(tmp_path, [{"form": "f", "protein": "p"}], keys=("protein",))
    with closing(protein_assignments._InventoryReaders(descriptor, 1)) as readers:
        readers.get()

        def excess_constructor(*args, **kwargs):
            pytest.fail("A rejected worker must not construct or allocate another scientific lookup")

        monkeypatch.setattr(assignment_files, "FileKeyLookup", excess_constructor)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(readers.get)
            with pytest.raises(MemoryError, match="bounded worker population"):
                future.result(timeout=5)
