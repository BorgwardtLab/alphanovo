"""Exact file-backed native ownership keys and independent shared-hit counts."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pyarrow as pa
import pytest

from scripts.dda_search import assignment_files, protein_assignments


def test_variable_length_keys_preserve_all_cross_row_group_occurrences(tmp_path):
    schema = pa.schema([("form", pa.string()), ("protein", pa.string()), ("start", pa.int64())])
    rows = [{"form": "shared", "protein": f"protein-{index}", "start": index} for index in range(65540)]
    rows.extend(
        [{"form": value, "protein": "literal", "start": 0} for value in ('a"b', "a\\b", "\u03b1", "", "shared!")]
    )
    source = tmp_path / "occurrences.parquet"
    assignment_files.relations.write_rows(source, schema, reversed(rows))
    descriptor = assignment_files.build_index(source, ("form",), tmp_path / "index")
    with closing(assignment_files.FileKeyLookup(descriptor)) as lookup:
        actual = [row for _, row in lookup.rows(("shared",))]
        assert len(actual) == 65540
        assert {row["start"] for row in actual} == set(range(65540))
        for value in ('a"b', "a\\b", "\u03b1", "", "shared!"):
            assert [row for _, row in lookup.rows((value,))] == [{"form": value, "protein": "literal", "start": 0}]
        assert list(lookup.rows(("absent",))) == []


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
    source = tmp_path / "empty.parquet"
    schema = pa.schema([("form", pa.string())])
    assignment_files.relations.write_rows(source, schema, [])
    descriptor = assignment_files.build_index(source, ("form",), tmp_path / "index")
    lookup = assignment_files.FileKeyLookup(descriptor)
    lookup.close()
    lookup.close()
    with pytest.raises(ValueError, match="closed"):
        list(lookup.rows(("missing",)))


def test_failed_lookup_constructor_releases_every_opened_mmap(tmp_path, monkeypatch):
    source = tmp_path / "rows.parquet"
    schema = pa.schema([("form", pa.string())])
    assignment_files.relations.write_rows(source, schema, [{"form": "present"}])
    descriptor = assignment_files.build_index(source, ("form",), tmp_path / "index")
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


@pytest.mark.parametrize(
    "omitted",
    [
        "parameters",
        "adapter",
        "database",
        "java",
        "producer",
        "peptide_inputs_producer",
        "assignment_files_producer",
        "file_relations_producer",
    ],
)
def test_assignment_certificate_requires_each_input_and_scientific_helper(tmp_path, omitted):
    database = tmp_path / "source.fasta"
    database.write_text(">reference\nPEPTIDEK\n")
    parameters = tmp_path / "fragger.params"
    parameters.write_text(f"database_name = {database}\n")
    adapter = tmp_path / "adapter.jar"
    adapter.write_bytes(b"fixture adapter identity")
    java = tmp_path / "jdk/bin/java"
    java.parent.mkdir(parents=True)
    java.write_bytes(b"fixture Java identity")
    inventory = tmp_path / "inventory.jsonl"
    inventory.write_text("")
    inputs = protein_assignments._normalization_inputs(parameters, adapter, java.parent.parent, database)
    record = {
        "schema": "dda_native_assignments/v1",
        "status": "complete",
        "rows_dropped": 0,
        "inputs": inputs,
        "files": [],
        "inventory": {"offered_forms": protein_assignments.peptide_inputs.file_identity(inventory)},
    }
    certificate = tmp_path / "NATIVE_ASSIGNMENTS.json"
    assignment_files.relations.atomic_complete(certificate, record)
    assert protein_assignments._read_assignment_certificate(certificate, parameters, adapter, []) == record
    del inputs[omitted]
    assignment_files.relations.atomic_complete(certificate, record)
    with pytest.raises(ValueError, match="complete input and scientific producer closure"):
        protein_assignments._read_assignment_certificate(certificate, parameters, adapter, [])


def test_projected_payload_reconstructs_exact_unicode_null_and_int64_fields(tmp_path):
    schema = pa.schema(
        [("start", pa.int64()), ("first", pa.string()), ("detail", pa.string()), ("second", pa.string())]
    )
    rows = [
        {"start": -(2**63), "first": '\u03b1\u0000\\"', "detail": None, "second": ""},
        {"start": 2**63 - 1, "first": '\u03b1\u0000\\"', "detail": '\u03b2\\"', "second": ""},
    ]
    source = tmp_path / "rows.parquet"
    assignment_files.relations.write_rows(source, schema, rows)
    descriptor = assignment_files.build_index(source, ("second", "first"), tmp_path / "index")
    with closing(assignment_files.FileKeyLookup(descriptor)) as lookup:
        actual = [row for _, row in lookup.rows(("", '\u03b1\u0000\\"'))]
        assert actual == rows
        assert list(actual[0]) == schema.names
        assert lookup.payload_fields == ("start", "detail")


@pytest.mark.parametrize("sidecar", ["offsets", "payload_offsets"])
@pytest.mark.parametrize("damage", ["dtype", "repeated", "bounds"])
def test_damaged_byte_spans_fail_before_lookup_can_claim_absence(tmp_path, sidecar, damage):
    source = tmp_path / "rows.parquet"
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    assignment_files.relations.write_rows(
        source, schema, [{"form": "a", "protein": "p"}, {"form": "b", "protein": "q"}]
    )
    descriptor = assignment_files.build_index(source, ("form",), tmp_path / "index")
    offsets = assignment_files.np.load(descriptor[sidecar], allow_pickle=False)
    if damage == "dtype":
        offsets = offsets.astype(assignment_files.np.float64)
    elif damage == "repeated":
        offsets[1] = offsets[0]
    else:
        offsets[1] = offsets[-1] + 1
    assignment_files.np.save(descriptor[sidecar], offsets, allow_pickle=False)
    descriptor["physical_states"][sidecar]["state"] = assignment_files._physical_state(Path(descriptor[sidecar]))
    descriptor["content_sha256"][sidecar] = assignment_files._content_sha(Path(descriptor[sidecar]))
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
    source = tmp_path / "rows.parquet"
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    assignment_files.relations.write_rows(source, schema, [{"form": "a", "protein": "p"}])
    descriptor = assignment_files.build_index(source, ("form",), tmp_path / "index")
    with (
        closing(assignment_files.FileKeyLookup(descriptor)) as lookup,
        pytest.raises(ValueError, match="key shape"),
    ):
        list(lookup.rows(("a", "extra")))
    with (
        closing(assignment_files.FileKeyLookup(descriptor)) as lookup,
        pytest.raises(TypeError, match="must be tuples"),
    ):
        list(lookup.rows("a"))


@pytest.mark.parametrize("sidecar", ["keys", "payload"])
def test_same_size_sidecar_mutation_with_restored_mtime_fails_phase_guard(tmp_path, sidecar):
    source = tmp_path / "rows.parquet"
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    assignment_files.relations.write_rows(source, schema, [{"form": "a", "protein": "p"}])
    descriptor = assignment_files.build_index(source, ("form",), tmp_path / "index")
    lookup = assignment_files.FileKeyLookup(descriptor)
    mapped = list(lookup._mapped_arrays)
    path = Path(descriptor[sidecar])
    before = path.stat()
    original = path.read_bytes()
    changed = bytes([original[0] ^ 1]) + original[1:]
    assert changed != original
    assert len(changed) == len(original)
    path.write_bytes(changed)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="source or sidecar changed"):
        assignment_files.validate_index_state(descriptor)
    with pytest.raises(ValueError, match="source or sidecar changed"):
        lookup.close()
    assert all(owner._mmap.closed for owner in mapped)
    with pytest.raises(ValueError, match="source or sidecar changed"):
        assignment_files.FileKeyLookup(descriptor)


def test_content_guard_rejects_mutation_even_with_identical_physical_state(tmp_path, monkeypatch):
    source = tmp_path / "rows.parquet"
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    assignment_files.relations.write_rows(source, schema, [{"form": "a", "protein": "p"}])
    descriptor = assignment_files.build_index(source, ("form",), tmp_path / "index")
    original_state = assignment_files._physical_state
    states = {identity["path"]: identity["state"] for identity in descriptor["physical_states"].values()}

    def unchanged(path):
        return states.get(str(path.resolve()), original_state(path))

    monkeypatch.setattr(assignment_files, "_physical_state", unchanged)
    path = Path(descriptor["keys"])
    original = path.read_bytes()
    changed = bytes([original[0] ^ 1]) + original[1:]
    assert changed != original
    assert len(changed) == len(original)
    path.write_bytes(changed)
    with pytest.raises(ValueError, match="source or sidecar changed"):
        assignment_files.FileKeyLookup(descriptor)


def _rebind_sidecar(descriptor, name):
    path = Path(descriptor[name])
    descriptor["physical_states"][name]["state"] = assignment_files._physical_state(path)
    descriptor["content_sha256"][name] = assignment_files._content_sha(path)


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
    path = tmp_path / "rows.parquet"
    assignment_files.relations.write_rows(path, schema, [{"first": "a", "second": "z", "protein": "p"}])
    descriptor = assignment_files.build_index(path, ("first", "second"), tmp_path / "index")
    descriptor["key_fields"] = ["second", "first"]
    with pytest.raises(ValueError, match="key fields and literal"):
        assignment_files.FileKeyLookup(descriptor)


@pytest.mark.parametrize("damage", ["overlap", "digest", "merged"])
def test_grouped_lookup_requires_complete_exact_homogeneous_spans(tmp_path, damage):
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    path = tmp_path / "rows.parquet"
    assignment_files.relations.write_rows(
        path, schema, [{"form": form, "protein": str(index)} for form in ("a", "b", "c") for index in range(2)]
    )
    descriptor = assignment_files.build_index(path, ("form",), tmp_path / "index")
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
        _rebind_sidecar(descriptor, name)
    with pytest.raises(ValueError, match="exact group"):
        assignment_files.FileKeyLookup(descriptor)


def test_rebound_monotone_offsets_must_match_actual_row_boundaries(tmp_path):
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    path = tmp_path / "rows.parquet"
    assignment_files.relations.write_rows(path, schema, [{"form": "a", "protein": "p"}, {"form": "bb", "protein": "q"}])
    descriptor = assignment_files.build_index(path, ("form",), tmp_path / "index")
    offsets = assignment_files.np.load(descriptor["offsets"], allow_pickle=False)
    offsets[1] += 1
    assignment_files.np.save(descriptor["offsets"], offsets, allow_pickle=False)
    _rebind_sidecar(descriptor, "offsets")
    with pytest.raises(ValueError, match="row boundaries"):
        assignment_files.FileKeyLookup(descriptor)


def test_forced_max_uint64_collision_preserves_present_absent_and_duplicate_spans(tmp_path, monkeypatch):
    monkeypatch.setattr(assignment_files, "_key_digest", lambda value: 2**64 - 1)
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    path = tmp_path / "rows.parquet"
    rows = [
        {"form": "\u03b1\x00", "protein": "p"},
        {"form": "a", "protein": "q"},
        {"form": "\u03b1\x00", "protein": "r"},
    ]
    assignment_files.relations.write_rows(path, schema, rows)
    descriptor = assignment_files.build_index(path, ("form",), tmp_path / "index")
    with closing(assignment_files.FileKeyLookup(descriptor)) as lookup:
        assert [row for _, row in lookup.rows(("\u03b1\x00",))] == [rows[0], rows[2]]
        assert [row for _, row in lookup.rows(("a",))] == [rows[1]]
        assert list(lookup.rows(("absent in the same hash bucket",))) == []


@pytest.mark.parametrize("projection", ["column", "tuple"])
def test_paused_resident_iterator_releases_cache_and_fails_closed(tmp_path, projection):
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    path = tmp_path / "rows.parquet"
    assignment_files.relations.write_rows(path, schema, [{"form": "a", "protein": "p"}, {"form": "a", "protein": "q"}])
    descriptor = assignment_files.build_index(path, ("form",), tmp_path / "index")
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
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    path = tmp_path / "rows.parquet"
    assignment_files.relations.write_rows(path, schema, [{"form": "a", "protein": "p"}])
    descriptor = assignment_files.build_index(path, ("form",), tmp_path / "index")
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
            assert [row for _, row in lookup.rows(("a",))] == rows
            assert [value for _, value in lookup.payload_tuples(("a",), ())] == [()] * len(rows)
            with pytest.raises(ValueError, match="absent payload field"):
                list(lookup.column_values(("a",), "metadata"))
        assert budget.used == 0
        assert budget.peak <= cache_limit


def test_inventory_readers_reuse_independent_thread_lifetimes(tmp_path):
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    path = tmp_path / "requests.parquet"
    assignment_files.relations.write_rows(path, schema, [{"form": "f", "protein": "p"}])
    descriptor = assignment_files.build_index(path, ("protein",), tmp_path / "index")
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


def test_inventory_phase_mutation_closes_all_owned_readers(tmp_path):
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    path = tmp_path / "requests.parquet"
    assignment_files.relations.write_rows(path, schema, [{"form": "f", "protein": "p"}])
    descriptor = assignment_files.build_index(path, ("protein",), tmp_path / "index")
    readers = protein_assignments._InventoryReaders(descriptor, 1)
    lookup = readers.get()
    mapped = list(lookup._mapped_arrays)
    keys = Path(descriptor["keys"])
    original = keys.read_bytes()
    keys.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError, match="source or sidecar changed"):
        readers.close()
    assert lookup.closed
    assert all(owner._mmap.closed for owner in mapped)


@pytest.mark.parametrize(
    ("field", "value"), [("previous", ["A"]), ("following", {"residue": "A"}), ("ntt", True), ("nmc", 1.0)]
)
def test_occurrence_cache_rejects_nonflat_selected_metadata_without_budget_leak(tmp_path, field, value):
    info = {"previous": "A", "following": "K", "ntt": 2, "nmc": 0}
    info[field] = value
    path = tmp_path / "offered.parquet"
    assignment_files.relations.write_rows(
        path, assignment_files.OFFERED_SCHEMA, [{"form": "f", "protein": "p", "start": 0, "info": json.dumps(info)}]
    )
    descriptor = assignment_files.build_index(path, ("form",), tmp_path / "index")
    budget = assignment_files._CacheBudget(1024**2)
    with pytest.raises(ValueError, match="occurrence metadata changed"):
        assignment_files.FileKeyLookup(descriptor, cache_budget=budget, normalization_metadata=True)
    assert budget.used == 0
    with closing(assignment_files.FileKeyLookup(descriptor)) as lookup:
        assert json.loads(next(lookup.rows(("f",)))[1]["info"]) == info


def test_partial_group_array_creation_releases_earlier_writable_mmaps(tmp_path, monkeypatch):
    path = tmp_path / "rows.parquet"
    schema = pa.schema([("form", pa.string()), ("protein", pa.string())])
    assignment_files.relations.write_rows(path, schema, [{"form": "a", "protein": "p"}])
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
        assignment_files.build_index(path, ("form",), tmp_path / "index")
    assert len(opened) == 3
    assert all(array._mmap.closed for array in opened)


def test_inventory_worker_cap_is_checked_before_extra_cache_construction(tmp_path, monkeypatch):
    path = tmp_path / "requests.parquet"
    assignment_files.relations.write_rows(path, assignment_files.REQUEST_SCHEMA, [{"form": "f", "protein": "p"}])
    descriptor = assignment_files.build_index(path, ("protein",), tmp_path / "index")
    with closing(protein_assignments._InventoryReaders(descriptor, 1)) as readers:
        readers.get()

        def excess_constructor(*args, **kwargs):
            pytest.fail("A rejected worker must not construct or allocate another scientific lookup")

        monkeypatch.setattr(assignment_files, "FileKeyLookup", excess_constructor)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(readers.get)
            with pytest.raises(MemoryError, match="bounded worker population"):
                future.result(timeout=5)
