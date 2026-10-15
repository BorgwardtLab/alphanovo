"""Immutable package-derived reference ions; candidates still require owner verification.

The mass-sorted ``forms`` file stores C-order native package fragment matrices.
Its charge-unmasked ions are a conservative prefilter, never a physical
witness. Acetylated rows require protein-N-terminal occurrences; other rows retain
every occurrence in the unchanged source index, including methionine clipping.
"""

import hashlib
import json
import resource
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import typer
from alphabase.constants import _const
from alphabase.constants._const import PEAK_MZ_DTYPE
from alphabase.peptide import mass_calc, precursor

from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations import reference_files
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.validation import require as _require

FORM_COLUMNS = "neutral_mass,peptide_id,mods,mod_sites,sequence,nAA,protein_nterm,fragments"
MAX_FRAGMENT_CHARGE = max(int(kind.rsplit("_z", 1)[1]) for kind in screen.FRAGMENT_TYPES)
app = typer.Typer(add_completion=False)


def decode_fragments(blob: bytes, n_aa: int, metadata: dict) -> np.ndarray:
    """View an immutable covering-row payload without changing package precision.

    Parameters
    ----------
    blob : bytes
        Native fragment byte payload.
    n_aa : int
        Peptide length.
    metadata : dict
        Validated cache completion metadata.
    """
    return np.frombuffer(blob, dtype=np.dtype(metadata["fragment_dtype"])).reshape(
        n_aa - 1, len(metadata["fragment_columns"])
    )


def fragment_index_metadata(path: Path) -> dict:
    """Read a completed cache contract, rejecting partial or incompatible layouts."""
    metadata = json.loads(Path(path).read_text())
    reference_files.file_states(metadata)
    _require(
        metadata["status"] == "complete"
        and metadata["fragment_columns"] == list(screen.FRAGMENT_TYPES)
        and (metadata["fragment_dtype"] == np.dtype(PEAK_MZ_DTYPE).str)
        and (metadata["fragment_order"] == "C"),
        "Incompatible or incomplete fragment index",
    )
    return metadata


def _package_matrix(records: list[tuple], charge: int) -> list[np.ndarray]:
    frame = pd.DataFrame(
        [
            {
                "sequence": row[4],
                "mods": row[2],
                "mod_sites": row[3],
                "nAA": row[5],
                "charge": charge,
                "query_ordinal": ordinal,
            }
            for ordinal, row in enumerate(records)
        ]
    ).sort_values("nAA", ignore_index=True)
    matrix = screen.create_fragment_mz_dataframe(frame, list(screen.FRAGMENT_TYPES))
    _require(
        set(frame.query_ordinal) == set(range(len(records)))
        and list(matrix.columns) == list(screen.FRAGMENT_TYPES)
        and (matrix.to_numpy().dtype == np.dtype(PEAK_MZ_DTYPE)),
        "Package fragment batching changed ownership or numerical layout",
    )
    values = matrix.to_numpy()
    arrays = {
        row.query_ordinal: values[row.frag_start_idx : row.frag_stop_idx] for row in frame.itertuples(index=False)
    }
    return [arrays[ordinal] for ordinal in range(len(records))]


def _prove_charge_superset(records: list[tuple], arrays: list[np.ndarray], settings: screen.ScreenSettings) -> int:
    compared = 0
    for charge in range(1, max(settings.max_charge, MAX_FRAGMENT_CHARGE) + 1):
        direct = _package_matrix(records, charge)
        for cached, physical in zip(arrays, direct, strict=True):
            _require(
                bool(np.array_equal(cached[physical != 0], physical[physical != 0])),
                "Cached ions are not an exact superset under owner charge",
            )
            compared += physical.size
    return compared


FORM_SCHEMA = reference_files.FRAGMENT_SCHEMA


def _form_batches(  # noqa: PLR0913 -- scientific inputs and separate provenance accumulators
    completion: dict,
    settings: screen.ScreenSettings,
    batch_size: int,
    counts: Counter,
    metrics: Counter,
    form_digest: object,
) -> Iterator[pa.RecordBatch]:
    pending = []
    batches = 0

    def packed(records: list[tuple], *, prove: bool) -> pa.RecordBatch:
        started = time.monotonic()
        arrays = _package_matrix(records, max(settings.max_charge, MAX_FRAGMENT_CHARGE))
        metrics["package_seconds"] += time.monotonic() - started
        started = time.monotonic()
        metrics["compared_values"] += _prove_charge_superset(records, arrays, settings) if prove else 0
        metrics["proof_seconds"] += time.monotonic() - started
        return pa.RecordBatch.from_pylist(
            [
                dict(zip(FORM_SCHEMA.names, (*row, array.tobytes(order="C")), strict=True))
                for row, array in zip(records, arrays, strict=True)
            ],
            schema=FORM_SCHEMA,
        )

    for row in relations.scan_rows(completion["files"]["peptides"]["path"]):
        peptide_id, sequence, terminal = row["peptide_id"], row["sequence"], row["protein_nterm"]
        counts["source_peptides"] += 1
        counts["source_nterm_peptides"] += terminal
        for form in screen.enumerate_reference_forms(
            str(peptide_id), sequence, protein_nterm=terminal, settings=settings
        ):
            counts["enumerated_forms"] += 1
            mods, sites, mass = screen._chemistry(sequence, form.mods, form.mod_sites, settings, protein_nterm=terminal)
            if not settings.min_length <= len(sequence) <= settings.max_length:
                counts["excluded_length"] += 1
                continue
            acetyl = screen.ACETYL in mods.split(";")
            record = (mass, peptide_id, mods, sites, sequence, len(sequence), acetyl)
            form_digest.update((json.dumps(record, separators=(",", ":")) + "\n").encode())
            pending.append(record)
            counts["forms"] += 1
            counts["acetyl_forms"] += acetyl
            counts["oxidized_forms"] += screen.OXIDATION in mods
            counts["cam_forms"] += screen.CAM_MODIFICATION in mods
            counts["fragment_values"] += (len(sequence) - 1) * len(screen.FRAGMENT_TYPES)
            if len(pending) == batch_size:
                yield packed(pending, prove=batches % 256 == 0)
                pending.clear()
                batches += 1
    if pending:
        yield packed(pending, prove=True)
        batches += 1
    counts["batches"] = batches


def build_fragment_index(
    source: Path,
    destination: Path,
    settings: screen.ScreenSettings | None = None,
    *,
    max_index_bytes: int = 8 * 1024**3,
    batch_size: int = 4096,
) -> dict:
    """Publish every allowed native form with exact package fragment bytes.

    Parameters
    ----------
    source : Path
        Complete read-only reference file manifest.
    destination : Path
        Exclusive JSON completion path.
    settings : ScreenSettings or None
        Frozen source settings; None inherits them exactly.
    max_index_bytes : int
        Maximum completed file and numeric-index bytes.
    batch_size : int
        Maximum forms per package fragment call.
    """
    source, destination = Path(source).resolve(), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    _require(batch_size > 0, "Fragment batch size must be positive")
    before = screen._index_file_state(source)
    source_identity = screen._file_identity(source)
    completion = screen.reference_index_metadata(source)
    source_states = reference_files.file_states(completion)
    settings = screen.ScreenSettings(**completion["settings"]) if settings is None else settings
    _require(completion["settings"] == asdict(settings), "Source reference completion/settings mismatch")
    _require(1 <= settings.min_charge <= settings.max_charge, "Invalid frozen charge range")
    definitions = screen.current_scientific_definitions()
    producer_paths = (
        set(screen.scientific_producer_paths())
        | {
            str(Path(module.__file__).resolve())
            for module in (_const, mass_calc, precursor, relations, reference_files)
        }
        | {str(Path(__file__).resolve())}
    )
    producers = [screen._file_identity(path) for path in sorted(producer_paths)]
    counts, metrics, form_digest = Counter(), Counter(), hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix="metaproteomics-fragments-") as directory:
        unsorted = Path(directory) / "forms.parquet"
        relations.write_batches(
            unsorted, FORM_SCHEMA, _form_batches(completion, settings, batch_size, counts, metrics, form_digest)
        )
        output = destination.parent / f"{destination.stem}-{uuid.uuid4().hex}-forms.parquet"
        sorted_forms = relations.external_sort(
            unsorted,
            output,
            ("neutral_mass", "peptide_id", "mods", "mod_sites"),
            schema=FORM_SCHEMA,
            memory_bytes=256 * 1024**2,
        )
    after, source_after = screen._index_file_state(source), screen._file_identity(source)
    _require(
        after == before
        and source_after == source_identity
        and reference_files.file_states(completion) == source_states,
        "Source reference changed during derivation",
    )
    _require(counts["forms"] == sorted_forms.rows, "Fragment cache omitted allowed forms")
    _require(
        definitions == screen.current_scientific_definitions(),
        "Loaded scientific definitions changed during derivation",
    )
    metadata = {
        "status": "complete",
        "schema": str(FORM_SCHEMA),
        "source": source_identity,
        "source_physical_state": list(before),
        "source_portable_state": dict(zip(("inode", "size", "mtime_ns", "ctime_ns"), before[1:], strict=True)),
        "source_identity_after": source_after,
        "source_portable_state_after": dict(zip(("inode", "size", "mtime_ns", "ctime_ns"), after[1:], strict=True)),
        "source_completion": completion,
        "settings": asdict(settings),
        "scientific_definitions": definitions,
        "producers": producers,
        "producers_after": [screen._file_identity(record["path"]) for record in producers],
        "fragment_columns": list(screen.FRAGMENT_TYPES),
        "fragment_dtype": np.dtype(PEAK_MZ_DTYPE).str,
        "fragment_order": "C",
        "fragment_charge": max(settings.max_charge, MAX_FRAGMENT_CHARGE),
        "fragment_use": "exact nonzero owner-charge ion superset; candidate prefilter only",
        "protein_nterm": "acetyl requires a terminal occurrence; other forms retain all occurrences",
        "coverage": dict(counts),
        "source_nterm_peptides": counts["source_nterm_peptides"],
        "form_stream_sha256": form_digest.hexdigest(),
        "batches": counts["batches"],
        "candidate_prefilter_only": True,
        "phase_seconds": {key: value for key, value in metrics.items() if key.endswith("_seconds")},
        "numerical_proof": {
            "compared_values": metrics["compared_values"],
            "charges": list(range(1, max(settings.max_charge, MAX_FRAGMENT_CHARGE) + 1)),
            "sampling": "all forms in first/every-256th/last partial package batch",
            "assertion": "every nonzero owner-charge value equals the corresponding cached native value",
        },
        "storage_backend": "sorted_parquet_numeric_mmap",
    }

    def validate_before_complete() -> None:
        _require(
            screen._index_file_state(source) == before
            and screen._file_identity(source) == source_identity
            and reference_files.file_states(completion) == source_states,
            "Source reference changed during fragment publication",
        )
        _require(
            [screen._file_identity(record["path"]) for record in producers] == producers,
            "Fragment scientific producer changed during derivation",
        )
        _require(
            screen.current_scientific_definitions() == definitions,
            "Fragment numerical definitions changed during publication",
        )

    return reference_files.publish_table(
        destination,
        output,
        "neutral_mass",
        metadata,
        max_index_bytes=max_index_bytes,
        validate_before_complete=validate_before_complete,
    )


def _io_counters() -> dict[str, int]:
    return {
        key: int(value)
        for key, value in (line.split(":", 1) for line in Path("/proc/self/io").read_text().splitlines())
    }


@app.command()
def build(
    source: Path, destination: Path, report: Path, max_index_bytes: int = 8 * 1024**3, batch_size: int = 4096
) -> None:
    """Build a full reference shard and exclusively record its physical proof."""
    if report.exists():
        raise FileExistsError(report)
    started, cpu, io = time.monotonic(), time.process_time(), _io_counters()
    metadata = build_fragment_index(source, destination, max_index_bytes=max_index_bytes, batch_size=batch_size)
    before = screen._index_file_state(destination)
    identity: dict = screen._file_identity(destination)
    after = screen._index_file_state(destination)
    _require(before == after, "Published fragment index changed during digest validation")
    identity["mtime_ns"] = before[3]
    identity["physical_state"] = dict(zip(("inode", "size", "mtime_ns", "ctime_ns"), before[1:], strict=True))
    final_io = _io_counters()
    payload = {
        "status": "complete",
        "coverage": metadata,
        "elapsed_seconds": time.monotonic() - started,
        "cpu_seconds": time.process_time() - cpu,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "io": {key: final_io[key] - io[key] for key in io},
        "output": identity,
        "output_physical_state_before": list(before),
        "output_physical_state_after": list(after),
        "source_identity_before": metadata["source"],
        "source_identity_after": metadata["source_identity_after"],
    }
    with report.open("x") as handle:
        json.dump(payload, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "coverage"}, sort_keys=True))


if __name__ == "__main__":
    app()
