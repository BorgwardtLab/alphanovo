"""Compact immutable mass catalogs derived from validated occurrence partitions.

Build bindings are the ``index``, ``metadata`` and ``physical_state`` fields of a
fully validated reference partition descriptor. Its digest is reused, not
recomputed over the source. Catalogs retain original peptide IDs and masses;
physical occurrence provenance always remains in the original reference index.
"""

import json
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer

from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations import reference_files
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(add_completion=False)
_STATE_FIELDS = ("inode", "size", "mtime_ns", "ctime_ns")
_COLUMNS = "base_mass,peptide_id,sequence,protein_nterm"


def _portable(state: tuple[int, ...]) -> dict[str, int]:
    return dict(zip(_STATE_FIELDS, state[1:], strict=True))


def _identity3(identity: dict) -> dict:
    return {key: identity[key] for key in ("path", "size", "sha256")}


def _guard(path: Path | str, identity: dict, expected: dict) -> tuple[int, int, int, int, int]:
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


class FileMassCatalogue(reference_files.NumericFile):
    """Read a covering mass index bound to complete reference provenance."""

    def __init__(self, path: Path) -> None:
        self.metadata = json.loads(Path(path).read_text())
        self.states = reference_files.file_states(self.metadata)
        super().__init__(self.metadata["lookup"])


def _read_report(reference_path: Path | str, report_path: Path | str) -> tuple[dict, dict, dict]:
    reference_path, report_path = Path(reference_path).resolve(), Path(report_path).resolve()
    states = {report_path: screen._index_file_state(report_path)}
    marker = dda._file_identity(report_path)
    report = json.loads(report_path.read_text())
    _require(report["status"] == "complete", "Catalog report is incomplete")
    coverage = report["coverage"]
    states[reference_path] = _guard(reference_path, coverage["source"], _portable(coverage["source_physical_state"]))
    catalog_path = Path(report["output"]["path"]).resolve()
    states[catalog_path] = _guard(catalog_path, report["output"], _portable(report["output_physical_state"]))
    completion = screen.reference_index_metadata(reference_path)
    states.update(reference_files.file_states(completion))
    actual = json.loads(catalog_path.read_text())
    states.update(reference_files.file_states(actual))
    _require(
        coverage == actual
        and coverage["status"] == "complete"
        and coverage["source_completion"] == completion
        and coverage["settings"] == completion["settings"]
        and coverage["scientific_definitions"]
        == screen.reference_index_scientific_definitions(screen.current_scientific_definitions())
        and type(coverage["peptides"]) is int
        and coverage["peptides"] == completion["peptides"]
        and type(coverage["terminal_peptides"]) is int
        and 0 <= coverage["terminal_peptides"] <= coverage["peptides"],
        "Catalog source, settings, numerical definitions or completeness differ",
    )
    _require(
        coverage["lookup"] == completion["lookups"]["mass"]
        and coverage["files"] == {name: completion["files"][name] for name in ("mass", "mass_keys")}
        and pq.read_schema(coverage["lookup"]["path"]) == reference_files.PEPTIDE_SCHEMA,
        "Catalog files or lookup do not cover the source mass relation",
    )
    _unchanged(states)
    return (
        report,
        {"catalog": report["output"], "catalog_completion": marker, "catalog_state": _portable(states[catalog_path])},
        states,
    )


def validate_catalog(reference_path: Path, report_path: Path) -> dict:
    """Validate a complete native-digestion catalogue and its immutable files."""
    _, descriptor, states = _read_report(reference_path, report_path)
    _unchanged(states)
    return descriptor


@contextmanager
def open_catalog(partition: dict, *, identities: dict | None = None) -> Iterator[FileMassCatalogue]:
    """Open a complete catalogue and retain physical guards through closure."""
    source = Path(partition["index"]["path"]).resolve()
    report, descriptor, states = _read_report(source, partition["catalog_completion"]["path"])
    _require(
        not any(partition[key] != value for key, value in descriptor.items())
        and _identity3(partition["index"]) == report["coverage"]["source"]
        and partition["metadata"] == report["coverage"]["source_completion"]
        and partition["physical_state"] == _portable(states[source]),
        "Catalog does not belong to the bound reference partition",
    )
    if identities is not None:
        for path, state in states.items():
            if path in identities and identities[path] != state:
                raise ValueError(f"Catalog/reference process identity changed: {path}")
            identities[path] = state
    with closing(FileMassCatalogue(Path(report["output"]["path"]))) as reader:
        try:
            yield reader
        finally:
            _unchanged(states)


def catalog_rows(
    reader: FileMassCatalogue, windows: Iterable[tuple[float, float]], *, batch_size: int = 4096
) -> Iterator[tuple[float, int, str, bool]]:
    """Stream original peptides in inclusive, ordered, disjoint mass windows."""
    _require(batch_size > 0, "Catalog row batch size must be positive")
    previous = None
    for low, high in windows:
        _require(
            low <= high and (previous is None or low > previous),
            "Catalog windows must be ordered, disjoint inclusive intervals",
        )
        previous = high
        for row in reader.rows_between(low, high):
            yield row["base_mass"], row["peptide_id"], row["sequence"], row["protein_nterm"]


def build_catalog(source_binding: Path, destination: Path, report_path: Path) -> dict:
    """Bind existing mass-sorted reference files without duplicating them."""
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
    completion = screen.reference_index_metadata(source)
    _require(completion == binding["metadata"], "Source reference completion differs from validated binding")
    states = {source: before, source_binding: binding_state, **reference_files.file_states(completion)}
    terminals = sum(
        pc.sum(batch.column(0).cast("int64")).as_py() or 0
        for batch in relations.scan_batches(completion["files"]["peptides"]["path"], columns=["protein_nterm"])
    )
    metadata = {
        "status": "complete",
        "source": _identity3(binding["index"]),
        "source_physical_state": list(before),
        "source_completion": completion,
        "settings": completion["settings"],
        "scientific_definitions": screen.reference_index_scientific_definitions(
            screen.current_scientific_definitions()
        ),
        "peptides": completion["peptides"],
        "terminal_peptides": terminals,
        "lookup": completion["lookups"]["mass"],
        "files": {name: completion["files"][name] for name in ("mass", "mass_keys")},
        "representation": "mass-sorted original IDs, literal sequences, fixed-CAM base masses and any-occurrence terminal eligibility",
    }
    _unchanged(states)
    published = {}
    try:
        relations.atomic_complete(destination, metadata, exclusive=True)
        published_state = screen._index_file_state(destination)
        published[destination] = published_state
        payload = {
            "status": "complete",
            "coverage": metadata,
            "output": dda._file_identity(destination),
            "output_physical_state": list(published_state),
            "source_publication": binding_identity,
        }
        _unchanged(states)
        relations.atomic_complete(report_path, payload, exclusive=True)
        published[report_path] = screen._index_file_state(report_path)
        validate_catalog(source, report_path)
    except BaseException:
        for path, state in published.items():
            if path.exists() and screen._index_file_state(path) == state:
                path.unlink()
        raise
    return payload


@app.command()
def build(source_binding: Path, destination: Path, report: Path) -> None:
    """Bind a complete mass catalogue to a validated source partition."""
    build_catalog(source_binding, destination, report)


if __name__ == "__main__":
    app()
