"""Split a big-species MGF into fixed-size chunks and reassemble RNoVA's output.

RNoVA runs a whole species MGF through one monolithic 6-stage pipeline, so a
1.3M-spectrum species (Bacillus) that hits walltime loses everything and the
species restarts from zero. Splitting the MGF into chunks makes the run
resumable: each chunk is scored independently, completed chunk CSVs persist, and
a resubmit skips them.

Splitting and reassembly here preserve order but the full RNoVA pipeline must
not run independently per chunk: stage 4 derives a global top-k PTM vocabulary,
which feeds SeqFiller. ``rnova_resumable.sbatch`` therefore pins that vocabulary
from the whole species with stages 1-4, then chunks only stage 5. Every reusable
pin and prediction artifact is content-addressed against its input, runtime,
candidate vocabulary, and output bytes; cardinality alone never authorizes reuse.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import typer

app = typer.Typer(help="Chunk MGF files and reassemble RNoVA per-chunk output.")
FINALIZATION_SCHEMA_VERSION = 1


def _finalization_value(cell: str, species: str, shard_count: int) -> dict[str, int | str]:
    if shard_count <= 1:
        raise ValueError(f"shard_count must exceed one before finalization is needed, got {shard_count}")
    return {
        "schema_version": FINALIZATION_SCHEMA_VERSION,
        "state": "needs_finalization",
        "cell": cell,
        "species": species,
        "shard_count": shard_count,
    }


def _write_finalization_marker(path: Path, cell: str, species: str, shard_count: int) -> None:
    value = _finalization_value(cell, species, shard_count)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(value, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _require_finalization_marker(path: Path, cell: str, species: str) -> dict[str, int | str]:
    try:
        with path.open() as handle:
            value = json.load(handle)
    except FileNotFoundError:
        raise FileNotFoundError(f"needs-finalization marker missing: {path}") from None
    if not isinstance(value, dict):
        raise TypeError(f"needs-finalization marker must contain a JSON object: {path}")
    if value.get("state") != "needs_finalization":
        raise ValueError(f"marker is not in needs_finalization state: {path}")
    if value.get("cell") != cell or value.get("species") != species:
        raise ValueError(f"needs-finalization marker does not match {cell}/{species}: {path}")
    if value.get("schema_version") != FINALIZATION_SCHEMA_VERSION:
        raise ValueError(f"unsupported needs-finalization marker schema: {path}")
    shard_count = value.get("shard_count")
    if not isinstance(shard_count, int) or shard_count <= 1:
        raise ValueError(f"invalid needs-finalization shard count in {path}")
    return value


def count_spectra(mgf: Path) -> int:
    """Count ``BEGIN IONS`` markers in an MGF."""
    with mgf.open() as handle:
        return sum(1 for line in handle if line.startswith("BEGIN IONS"))


def split_mgf(mgf: Path, out_dir: Path, chunk_size: int) -> list[Path]:
    """Split ``mgf`` into files of at most ``chunk_size`` spectra, preserving order.

    Chunks are named ``<stem>.chunk_000.mgf`` etc. and rewritten unconditionally on
    every call (deterministic in the input, so re-running is idempotent in content
    though not a no-op on disk). A spectrum is every line from a ``BEGIN IONS``
    through its matching ``END IONS`` inclusive; any preamble before the first
    ``BEGIN IONS`` is discarded (MGF has none in this suite).

    Parameters
    ----------
    mgf : Path
        Source MGF for one species.
    out_dir : Path
        Directory to hold the chunk MGFs (created if absent).
    chunk_size : int
        Maximum spectra per chunk.

    Returns
    -------
    list[Path]
        Chunk paths in spectrum order.

    Raises
    ------
    ValueError
        If ``chunk_size`` is not positive, or the MGF contains no spectra.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = mgf.stem

    chunks: list[Path] = []
    buffer: list[str] = []
    spectra_in_chunk = 0
    chunk_idx = 0
    in_spectrum = False

    def flush() -> None:
        nonlocal buffer, spectra_in_chunk, chunk_idx
        if not buffer:
            return
        path = out_dir / f"{stem}.chunk_{chunk_idx:03d}.mgf"
        path.write_text("".join(buffer))
        chunks.append(path)
        buffer = []
        spectra_in_chunk = 0
        chunk_idx += 1

    with mgf.open() as handle:
        for line in handle:
            if line.startswith("BEGIN IONS"):
                in_spectrum = True
            if in_spectrum:
                buffer.append(line)
            if line.startswith("END IONS"):
                in_spectrum = False
                spectra_in_chunk += 1
                if spectra_in_chunk >= chunk_size:
                    flush()
    flush()

    if not chunks:
        raise ValueError(f"no spectra found in {mgf}")
    return chunks


def select_chunk_shard[T](chunks: list[T], shard_index: int, shard_count: int) -> list[T]:
    """Select one disjoint, order-preserving shard of a chunk list.

    Parameters
    ----------
    chunks : list[T]
        Ordered chunks for one source MGF.
    shard_index : int
        Zero-based worker index.
    shard_count : int
        Total number of workers sharing the chunk list.

    Returns
    -------
    list[T]
        Every ``shard_count``-th chunk beginning at ``shard_index``.

    Raises
    ------
    ValueError
        If the shard count is not positive or the index is out of range.
    """
    if shard_count <= 0:
        raise ValueError(f"shard_count must be positive, got {shard_count}")
    if not 0 <= shard_index < shard_count:
        raise ValueError(f"shard_index must be in [0, {shard_count}), got {shard_index}")
    return chunks[shard_index::shard_count]


def concat_csvs(chunk_csvs: list[Path], out_csv: Path) -> int:
    """Concatenate per-chunk RNoVA CSVs into one, keeping a single header.

    Parameters
    ----------
    chunk_csvs : list[Path]
        Chunk output CSVs in spectrum order. Each has a header row.
    out_csv : Path
        Destination CSV.

    Returns
    -------
    int
        Total data rows written (excluding the single header).

    Raises
    ------
    FileNotFoundError
        If any chunk CSV is missing — a partial concat would silently drop
        spectra, which the scorer would then read as a shorter prediction set
        and fail on the count-mismatch guard, so fail loudly here instead.
    """
    missing = [str(c) for c in chunk_csvs if not c.exists()]
    if missing:
        raise FileNotFoundError(f"cannot concat, {len(missing)} chunk CSV(s) missing: {missing}")

    total_rows = 0
    header_written = False
    with out_csv.open("w") as out:
        for csv in chunk_csvs:
            lines = csv.read_text().splitlines(keepends=True)
            if not lines:
                continue
            # Key the header write to the first NON-EMPTY chunk, not chunk index 0:
            # an empty leading chunk would otherwise leave the concat headerless
            # and shift the first data row into the header position downstream.
            if not header_written:
                out.write(lines[0])
                header_written = True
            out.writelines(lines[1:])
            total_rows += len(lines) - 1
    return total_rows


@app.command()
def split(
    mgf: Path,
    out_dir: Path,
    chunk_size: int = 100_000,
    shard_index: int = 0,
    shard_count: int = 1,
) -> None:
    """Split MGF into chunks and print one selected shard in order."""
    chunks = split_mgf(mgf, out_dir, chunk_size)
    for chunk in select_chunk_shard(chunks, shard_index, shard_count):
        typer.echo(str(chunk))


@app.command()
def concat(out_csv: Path, chunk_csvs: list[Path]) -> None:
    """Concatenate chunk CSVs (given in order) into out_csv."""
    n = concat_csvs(chunk_csvs, out_csv)
    typer.echo(f"{out_csv}: {n} rows from {len(chunk_csvs)} chunks")


@app.command("mark-needs-finalization")
def mark_needs_finalization(marker: Path, cell: str, species: str, shard_count: int) -> None:
    """Atomically record that successful shards still require concatenation."""
    _write_finalization_marker(marker, cell, species, shard_count)
    typer.echo(str(marker))


@app.command("require-finalization")
def require_finalization(marker: Path, cell: str, species: str) -> None:
    """Reject a finalizer unless a matching sharded run requested it."""
    _require_finalization_marker(marker, cell, species)
    typer.echo(str(marker))


@app.command()
def nspectra(mgf: Path) -> None:
    """Print the spectrum count of an MGF."""
    typer.echo(str(count_spectra(mgf)))


if __name__ == "__main__":
    app()
