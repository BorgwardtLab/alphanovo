"""Compact immutable mass catalogs derived from validated occurrence partitions.

Build bindings are the ``index``, ``metadata`` and ``physical_state`` fields of a
fully validated reference partition descriptor. Its digest is reused, not
recomputed over the source. Catalogs retain original peptide IDs and masses;
physical occurrence provenance always remains in the original reference index.
"""

import json
import os
import sqlite3
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import typer

from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(add_completion=False)
_STATE_FIELDS = ("inode", "size", "mtime_ns", "ctime_ns")
_COLUMNS = "base_mass,peptide_id,sequence,protein_nterm"


def _portable(state: tuple[int, ...]) -> dict[str, int]:
    return dict(zip(_STATE_FIELDS, state[1:], strict=True))


def _identity3(identity: dict) -> dict:
    return {key: identity[key] for key in ("path", "size", "sha256")}


def _guard(path: Path | str, identity: dict, expected: dict) -> tuple[int, ...]:
    path = Path(path).resolve()
    state = screen._index_file_state(path)
    if (
        Path(identity["path"]).resolve() != path
        or identity["size"] != state[2]
        or len(identity["sha256"]) != 64
        or ("mtime_ns" in identity and identity["mtime_ns"] != state[3])
        or _portable(state) != expected
    ):
        raise ValueError(f"Catalog/reference physical identity changed: {path}")
    return state


def _unchanged(states: dict[Path, tuple[int, ...]]) -> None:
    for path, expected in states.items():
        if screen._index_file_state(path) != expected:
            raise ValueError(f"Catalog/reference changed while open: {path}")


def _connect(path: Path | str) -> sqlite3.Connection:
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA cache_size=-8192")
    db.execute("PRAGMA query_only=ON")
    return db


def _completion(db: sqlite3.Connection) -> dict:
    row = db.execute("SELECT value FROM metadata WHERE key='completion'").fetchone()
    _require(row is not None, "Catalog/reference has no completion record")
    value = json.loads(row[0])
    _require(value["status"] == "complete", "Catalog/reference is incomplete")
    return value


def _source_completion(db: sqlite3.Connection) -> dict:
    value = _completion(db)
    _require(
        isinstance(value.get("native_digest"), dict) and value["native_digest"].get("status") == "complete",
        "Source reference lacks a complete actual native digestion definition",
    )
    screen.validate_native_digest(value["native_digest"], screen.ScreenSettings(**value["settings"]))
    _require(
        value.get("scientific_definitions")
        == screen.reference_index_scientific_definitions(screen.current_scientific_definitions()),
        "Source reference numerical/digestion definitions differ",
    )
    return value


def _layout(db: sqlite3.Connection) -> None:
    expected = [
        (0, "base_mass", "REAL", 1, None, 1),
        (1, "peptide_id", "INTEGER", 1, None, 2),
        (2, "sequence", "TEXT", 1, None, 0),
        (3, "protein_nterm", "INTEGER", 1, None, 0),
    ]
    tables = {row[1]: row for row in db.execute("PRAGMA table_list") if row[0] == "main"}
    _require(
        list(db.execute("PRAGMA table_info(peptides)")) == expected
        and "peptides" in tables
        and (tables["peptides"][2:5] == ("table", 4, 1)),
        "Catalog does not have the covering mass/peptide WITHOUT ROWID layout",
    )


def _read_report(reference_path: Path | str, report_path: Path | str) -> tuple[dict, dict, dict[Path, tuple[int, ...]]]:
    reference_path, report_path = Path(reference_path).resolve(), Path(report_path).resolve()
    states = {report_path: screen._index_file_state(report_path)}
    marker = dda._file_identity(report_path)
    report = json.loads(report_path.read_text())
    _require(report["status"] == "complete", "Catalog report is incomplete")
    coverage = report["coverage"]
    states[reference_path] = _guard(reference_path, coverage["source"], _portable(coverage["source_physical_state"]))
    catalog_path = Path(report["output"]["path"]).resolve()
    states[catalog_path] = _guard(catalog_path, report["output"], _portable(report["output_physical_state"]))
    with closing(_connect(reference_path)) as source:
        completion = _source_completion(source)
    current = screen.reference_index_scientific_definitions(screen.current_scientific_definitions())
    _require(
        coverage["status"] == "complete"
        and coverage["source_completion"] == completion
        and (coverage["settings"] == completion["settings"])
        and (coverage["scientific_definitions"] == current)
        and (type(coverage["peptides"]) is int)
        and (not coverage["peptides"] < 0)
        and (type(coverage["terminal_peptides"]) is int)
        and (0 <= coverage["terminal_peptides"] <= coverage["peptides"]),
        "Catalog source, settings, numerical definitions or completeness differ",
    )
    _unchanged(states)
    descriptor = {
        "catalog": report["output"],
        "catalog_completion": marker,
        "catalog_state": _portable(states[catalog_path]),
    }
    return report, descriptor, states


def _check_catalog(db: sqlite3.Connection, coverage: dict) -> None:
    _require(_completion(db) == coverage, "Catalog report differs from actual SQLite completion")
    _layout(db)


def validate_catalog(reference_path: Path, report_path: Path) -> dict:
    """Validate a catalog of the complete native-digestion domain without copying.

    Only the small report is hashed. Published source/catalog digests are bound
    by portable physical guards and actual SQLite completion, not rescanned.
    Legacy catalogs without the actual native digestion export are not complete
    domain evidence and cannot be adopted.
    """
    report, descriptor, states = _read_report(reference_path, report_path)
    with closing(_connect(report["output"]["path"])) as db:
        _check_catalog(db, report["coverage"])
    _unchanged(states)
    return descriptor


@contextmanager
def open_catalog(partition: dict, *, identities: dict | None = None) -> Iterator[sqlite3.Connection]:
    """Open one mandatory partition catalog, checking guards again on closure.

    Pass ``ReferenceIndex._identities`` to retain all guards through the final
    reference-publication barrier. Enter every partition before streaming rows.
    """
    source = Path(partition["index"]["path"]).resolve()
    report_path = Path(partition["catalog_completion"]["path"])
    report, descriptor, states = _read_report(source, report_path)
    _require(
        not any((partition[key] != value for key, value in descriptor.items()))
        and _identity3(partition["index"]) == report["coverage"]["source"]
        and (partition["metadata"] == report["coverage"]["source_completion"])
        and (partition["physical_state"] == _portable(states[source])),
        "Catalog does not belong to the bound reference partition",
    )
    if identities is not None:
        for path, state in states.items():
            if path in identities and identities[path] != state:
                raise ValueError(f"Catalog/reference process identity changed: {path}")
            identities[path] = state
    with closing(_connect(report["output"]["path"])) as db:
        _check_catalog(db, report["coverage"])
        _unchanged(states)
        try:
            yield db
        except BaseException as error:
            try:
                _unchanged(states)
            except (OSError, ValueError) as guard_error:
                error.add_note(str(guard_error))
            raise
        else:
            _unchanged(states)


def catalog_rows(
    db: sqlite3.Connection, windows: Iterable[tuple[float, float]], *, batch_size: int = 4096
) -> Iterator[tuple[float, int, str, bool]]:
    """Stream original rows in inclusive, ordered, disjoint base-mass windows."""
    _require(not batch_size < 1, "Catalog row batch size must be positive")
    previous = None
    for low, high in windows:
        _require(
            low <= high and (previous is None or not low <= previous),
            "Catalog windows must be ordered, disjoint inclusive intervals",
        )
        previous = high
        cursor = db.execute(
            f"SELECT {_COLUMNS} FROM peptides WHERE base_mass BETWEEN ? AND ? ORDER BY base_mass,peptide_id",  # noqa: S608 -- fixed SQL identifiers or escaped file paths; query values are bound
            (low, high),
        )
        try:
            while rows := cursor.fetchmany(batch_size):
                yield from rows
        finally:
            cursor.close()


def _readonly_source(
    action: int, _table: str | None, _column: str | None, database: str | None, _trigger: str | None
) -> int:
    if database == "original" and action != sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _publish_report(path: Path, payload: dict) -> None:
    """Exclusively publish a closed, durable small completion report."""
    linked = False
    try:
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as directory:
            temporary = Path(directory) / "report.json"
            with temporary.open("x") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            published = temporary.stat()
            path.hardlink_to(temporary)
            linked = True
            temporary.unlink()
            with closing_fd(os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)) as descriptor:
                os.fsync(descriptor)
    except BaseException:
        if linked and path.exists():
            current = path.stat()
            if (current.st_dev, current.st_ino) == (published.st_dev, published.st_ino):
                path.unlink()
                with closing_fd(os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)) as descriptor:
                    os.fsync(descriptor)
        raise


@contextmanager
def closing_fd(descriptor: int) -> Iterator[int]:
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _populate_catalog(*, db: sqlite3.Connection, source: Path) -> tuple:
    db.execute("ATTACH DATABASE ? AS original", (str(source),))
    db.execute("PRAGMA original.cache_size=-8192")
    db.set_authorizer(_readonly_source)
    db.execute("PRAGMA temp_store=MEMORY")
    db.executescript("""
        CREATE TEMP TABLE terminal(peptide_id INTEGER PRIMARY KEY);
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE peptides(base_mass REAL NOT NULL,peptide_id INTEGER NOT NULL,
            sequence TEXT NOT NULL,protein_nterm INTEGER NOT NULL,
            PRIMARY KEY(base_mass,peptide_id)) WITHOUT ROWID;
    """)
    db.execute("BEGIN")
    db.execute(
        "INSERT OR IGNORE INTO terminal SELECT peptide_id FROM original.occurrences NOT INDEXED WHERE protein_nterm=1"
    )
    terminals = db.execute("SELECT count(*) FROM terminal").fetchone()[0]
    db.execute("""INSERT INTO peptides
        SELECT p.base_mass,p.id,p.sequence,CASE WHEN t.peptide_id IS NULL THEN 0 ELSE 1 END
        FROM original.peptides AS p NOT INDEXED LEFT JOIN terminal AS t ON t.peptide_id=p.id""")
    copied = db.execute("SELECT changes()").fetchone()[0]
    rows, actual_terminals = db.execute("SELECT count(*),coalesce(sum(protein_nterm),0) FROM peptides").fetchone()
    _require(
        copied == rows and actual_terminals == terminals,
        "Catalog did not retain every source peptide/terminal context",
    )
    return rows, terminals


def build_catalog(source_binding: Path, destination: Path, report_path: Path) -> dict:
    """Publish a compact catalog from a globally validated partition descriptor.

    ``source_binding`` is JSON extracted verbatim from the aggregate reference's
    ``partitions[shard]``. Source hashes are trusted only with its complete
    metadata and unchanged inode/size/mtime/ctime guards. No fragment cache is
    required, and no original occurrence or sequence is rewritten.
    """
    source_binding, destination, report_path = map(Path, (source_binding, destination, report_path))
    for path in (destination, report_path):
        if path.exists():
            raise FileExistsError(path)
    _require(destination.resolve() != report_path.resolve(), "Catalog and completion report must have distinct paths")
    binding_state = screen._index_file_state(source_binding)
    binding_identity = dda._file_identity(source_binding)
    binding = json.loads(source_binding.read_text())
    source = Path(binding["index"]["path"]).resolve()
    before = _guard(source, binding["index"], binding["physical_state"])
    states = {source: before, source_binding: binding_state}
    definitions = screen.reference_index_scientific_definitions(screen.current_scientific_definitions())
    with closing(_connect(source)) as original:
        completion = _source_completion(original)
    _require(completion == binding["metadata"], "Source reference completion differs from validated binding")
    _unchanged(states)
    published_state = None
    report_state = None
    try:
        with screen._unpublished_reference_index(destination, None, compact=True) as db:
            # The RAM publisher is not URI-enabled: attach a concrete path, then
            # deny every action on the attached source except reading columns.
            rows, terminals = _populate_catalog(db=db, source=source)
            metadata = {
                "status": "complete",
                "source": _identity3(binding["index"]),
                "source_physical_state": list(before),
                "source_completion": completion,
                "settings": completion["settings"],
                "scientific_definitions": definitions,
                "peptides": rows,
                "terminal_peptides": terminals,
                "representation": "Covering mass-ordered original peptide ID, literal sequence, verbatim fixed-CAM base mass, and actual any-occurrence protein-N-terminal flag. No fragment or variable-form materialization.",
                "transaction": "One final commit into a fresh RAM database; no repeated random-page transaction journaling.",
            }
            _unchanged(states)
            _require(
                definitions == screen.reference_index_scientific_definitions(screen.current_scientific_definitions()),
                "Numerical definitions changed during catalog derivation",
            )
            db.execute("INSERT INTO metadata VALUES ('completion',?)", (json.dumps(metadata, sort_keys=True),))
            db.commit()
        published_state = screen._index_file_state(destination)
        identity = dda._file_identity(destination)
        states[destination] = published_state
        _unchanged(states)
        payload = {
            "status": "complete",
            "coverage": metadata,
            "output": identity,
            "output_physical_state": list(published_state),
            "source_publication": binding_identity,
        }
        _publish_report(report_path, payload)
        report_state = screen._index_file_state(report_path)
        _unchanged(states)
        validate_catalog(source, report_path)
    except BaseException:
        # Remove only this invocation's publications, never pre-existing/replaced files.
        for path, state in ((report_path, report_state), (destination, published_state)):
            if state is not None and path.exists() and screen._index_file_state(path) == state:
                path.unlink()
                with closing_fd(os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)) as descriptor:
                    os.fsync(descriptor)
        raise
    return payload


@app.command()
def build(source_binding: Path, destination: Path, report: Path) -> None:
    """Build from an extracted reference partition binding; outputs must not exist."""
    payload = build_catalog(source_binding, destination, report)
    typer.echo(json.dumps({key: value for key, value in payload.items() if key != "coverage"}, sort_keys=True))


if __name__ == "__main__":
    app()
