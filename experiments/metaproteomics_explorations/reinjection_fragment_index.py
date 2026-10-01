"""Immutable package-derived reference ions; candidates still require owner verification.

The covering ``forms`` B-tree stores C-order native package fragment matrices.
Its charge-unmasked ions are a conservative prefilter, never a physical
witness. Acetylated rows require protein-N-terminal occurrences; other rows retain
every occurrence in the unchanged source index, including methionine clipping.
"""

import hashlib
import json
import resource
import sqlite3
import time
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from alphabase.constants import _const
from alphabase.constants._const import PEAK_MZ_DTYPE
from alphabase.peptide import mass_calc, precursor
from loguru import logger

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
        SQLite fragment payload.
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
    with closing(sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='completion'").fetchone()
    _require(row is not None, "Fragment index has no committed completion")
    metadata = json.loads(row[0])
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


def _insert_batch(
    db: sqlite3.Connection, records: list[tuple], settings: screen.ScreenSettings, *, prove: bool
) -> dict:
    started = time.monotonic()
    arrays = _package_matrix(records, max(settings.max_charge, MAX_FRAGMENT_CHARGE))
    package_finished = time.monotonic()
    compared = _prove_charge_superset(records, arrays, settings) if prove else 0
    proof_finished = time.monotonic()
    db.executemany(
        "INSERT INTO forms VALUES (?,?,?,?,?,?,?,?)",
        ((*row, array.tobytes(order="C")) for row, array in zip(records, arrays, strict=True)),
    )
    db.commit()
    return {
        "compared_values": compared,
        "package_seconds": package_finished - started,
        "proof_seconds": proof_finished - package_finished,
        "sqlite_seconds": time.monotonic() - proof_finished,
    }


def _populate_fragment_cache(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    batches: int,
    batch_size: int,
    counts: Counter,
    db: sqlite3.Connection,
    form_digest: object,
    metrics: Counter,
    nterm: set[int],
    original: sqlite3.Connection,
    settings: screen.ScreenSettings,
) -> tuple:
    pending = []
    enumeration_started = time.monotonic()
    for peptide_id, sequence in original.execute("SELECT id,sequence FROM peptides ORDER BY id"):
        counts["source_peptides"] += 1
        terminal = peptide_id in nterm
        for form in screen.enumerate_reference_forms(
            str(peptide_id), sequence, protein_nterm=terminal, settings=settings
        ):
            counts["enumerated_forms"] += 1
            mods, sites, mass = screen._chemistry(sequence, form.mods, form.mod_sites, settings, protein_nterm=terminal)
            if not settings.min_length <= len(sequence) <= settings.max_length:
                counts["excluded_length"] += 1
                continue
            acetyl = int(screen.ACETYL in mods.split(";"))
            record = (mass, peptide_id, mods, sites, sequence, len(sequence), acetyl)
            form_digest.update((json.dumps(record, separators=(",", ":")) + "\n").encode())
            pending.append(record)
            counts["forms"] += 1
            counts["acetyl_forms"] += acetyl
            counts["oxidized_forms"] += screen.OXIDATION in mods
            counts["cam_forms"] += screen.CAM_MODIFICATION in mods
            counts["fragment_values"] += (len(sequence) - 1) * len(screen.FRAGMENT_TYPES)
            if len(pending) == batch_size:
                metrics["enumeration_digest_seconds"] += time.monotonic() - enumeration_started
                metrics.update(_insert_batch(db, pending, settings, prove=batches % 256 == 0))
                pending.clear()
                batches += 1
                if batches % 64 == 0:
                    logger.info(
                        "Fragment cache build progress: {}",
                        {
                            "status": "building",
                            "batches": batches,
                            "coverage": dict(counts),
                            "metrics": dict(metrics),
                            "logical_bytes": db.execute("PRAGMA page_count").fetchone()[0]
                            * db.execute("PRAGMA page_size").fetchone()[0],
                        },
                    )
                enumeration_started = time.monotonic()
    metrics["enumeration_digest_seconds"] += time.monotonic() - enumeration_started
    if pending:
        metrics.update(_insert_batch(db, pending, settings, prove=True))
        batches += 1
    return counts, batches, metrics, form_digest


def build_fragment_index(
    source: Path,
    destination: Path,
    settings: screen.ScreenSettings | None = None,
    *,
    max_index_bytes: int = 8 * 1024**3,
    batch_size: int = 4096,
) -> dict:
    """Enumerate every allowed source form once and durably publish its native ions.

    Parameters
    ----------
    source : Path
        Completed, read-only occurrence index; never modified.
    destination : Path
        Exclusive publication path in the experiment output root.
    settings : ScreenSettings or None
        Must equal the source settings; None inherits them exactly.
    max_index_bytes : int
        Hard SQLite logical-page budget, excluding bounded batches/bookkeeping.
    batch_size : int
        Maximum forms per package fragment call.
    """
    source, destination = Path(source).resolve(), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    _require(not batch_size < 1, "Fragment batch size must be positive")
    before = screen._index_file_state(source)
    source_identity = screen._file_identity(source)
    definitions = screen.current_scientific_definitions()
    producer_paths = set(screen.scientific_producer_paths()) | {
        str(Path(__file__).resolve()),
        *(str(Path(module.__file__).resolve()) for module in (_const, mass_calc, precursor)),
    }
    producers = [screen._file_identity(path) for path in sorted(producer_paths)]
    with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro&immutable=1", uri=True)) as original:
        original.execute("PRAGMA cache_size=-65536")
        row = original.execute("SELECT value FROM metadata WHERE key='completion'").fetchone()
        _require(row is not None, "Source reference index has no completion")
        completion = json.loads(row[0])
        settings = screen.ScreenSettings(**completion["settings"]) if settings is None else settings
        _require(
            completion["status"] == "complete" and completion["settings"] == asdict(settings),
            "Source reference completion/settings mismatch",
        )
        _require(bool(1 <= settings.min_charge <= settings.max_charge), "Invalid frozen charge range")
        # Force a sequential occurrence scan rather than DISTINCT over random lookups.
        nterm = {
            row[0] for row in original.execute("SELECT peptide_id FROM occurrences NOT INDEXED WHERE protein_nterm=1")
        }
        counts = Counter()
        batches = 0
        metrics = Counter()
        form_digest = hashlib.sha256()
        with screen._unpublished_reference_index(destination, max_index_bytes, compact=True) as db:
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("PRAGMA cache_size=-262144")
            db.executescript("""CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE forms(neutral_mass REAL NOT NULL,peptide_id INTEGER NOT NULL,
                    mods TEXT NOT NULL,mod_sites TEXT NOT NULL,sequence TEXT NOT NULL,
                    nAA INTEGER NOT NULL,protein_nterm INTEGER NOT NULL,fragments BLOB NOT NULL,
                    PRIMARY KEY(neutral_mass,peptide_id,mods,mod_sites)) WITHOUT ROWID;""")
            counts, batches, metrics, form_digest = _populate_fragment_cache(
                batches=batches,
                batch_size=batch_size,
                counts=counts,
                db=db,
                form_digest=form_digest,
                metrics=metrics,
                nterm=nterm,
                original=original,
                settings=settings,
            )
            source_after = screen._file_identity(source)
            after = screen._index_file_state(source)
            _require(after == before and source_after == source_identity, "Source reference changed during derivation")
            _require(
                counts["forms"] == db.execute("SELECT count(*) FROM forms").fetchone()[0],
                "Fragment cache omitted allowed forms",
            )
            _require(
                definitions == screen.current_scientific_definitions(),
                "Loaded scientific definitions changed during derivation",
            )
            metadata = {
                "status": "complete",
                "schema": dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name")),
                "source": source_identity,
                "source_physical_state": list(before),
                "source_portable_state": dict(zip(("inode", "size", "mtime_ns", "ctime_ns"), before[1:], strict=True)),
                "source_identity_after": source_after,
                "source_portable_state_after": dict(
                    zip(("inode", "size", "mtime_ns", "ctime_ns"), after[1:], strict=True)
                ),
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
                "protein_nterm": "one means acetyl requires a protein-N-terminal occurrence; zero retains all",
                "coverage": dict(counts),
                "source_nterm_peptides": len(nterm),
                "form_stream_sha256": form_digest.hexdigest(),
                "batches": batches,
                "candidate_prefilter_only": True,
                "phase_seconds": {key: value for key, value in metrics.items() if key.endswith("_seconds")},
                "numerical_proof": {
                    "compared_values": metrics["compared_values"],
                    "charges": list(range(1, max(settings.max_charge, MAX_FRAGMENT_CHARGE) + 1)),
                    "sampling": "all forms in first/every-256th/last partial package batch",
                    "assertion": "every nonzero owner-charge value equals the corresponding cached native value",
                },
                "storage": {
                    name: db.execute(f"PRAGMA {name}").fetchone()[0]
                    for name in ("page_size", "page_count", "max_page_count", "cache_size", "temp_store")
                },
                "publication": "native_vacuum_into_private_close_fsync_exclusive_hardlink_directory_fsync",
            }
            db.execute("INSERT INTO metadata VALUES ('completion',?)", (json.dumps(metadata, sort_keys=True),))
            db.commit()
    return metadata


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
    identity = screen._file_identity(destination)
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
