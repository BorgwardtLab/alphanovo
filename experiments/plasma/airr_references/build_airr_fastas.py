"""Build protein FASTAs and record tables from AIRR repertoire tables.

Productive IGH, IGK, and IGL rows are ungapped, checked for stop codons, and collapsed by protein
sequence. Ambiguous ``X`` residues remain because removing them would join unrelated sequence.
Each protein column produces its own donor FASTAs and record tables.
"""

import json
import multiprocessing
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger

from experiments.plasma.provenance.airr_inputs import DONORS
from experiments.plasma.provenance.provenance_common import load_config, sequence_id

app = typer.Typer(add_completion=False)

RECORD_COLUMNS = (
    "sequence_id",
    "locus",
    "v_call",
    "j_call",
    "cdr3_aa",
    "sequence_alignment_aa",
    "germline_alignment_aa",
    "fwr1_aa",
    "cdr1_aa",
    "fwr2_aa",
    "cdr2_aa",
    "fwr3_aa",
    "fwr4_aa",
)
SELECTION_COLUMNS = ("locus", "productive")
# ``sequence_alignment_aa`` ends at FR4 and cannot represent variable-to-constant junctions.
# ``sequence_aa`` translates the whole read and may include upstream amplicon residues.
SEQUENCE_FIELDS = ("sequence_alignment_aa", "sequence_aa")
# Each worker streams one donor and retains its distinct sequences, so memory bounds concurrency.
# AIRR ``sample_S01`` through ``sample_S18`` map by index to plasma ``Ind1`` through ``Ind18``.
SAMPLE_DIR_PREFIX = "sample_S"


@dataclass(frozen=True)
class Selection:
    """Row disposition for one AIRR table.

    The exclusion counts and ``kept`` partition ``rows``.

    Attributes
    ----------
    sequence_field : str
        AIRR protein column used for this selection.
    rows : int
        Rows read.
    not_productive : int
        Rows whose ``productive`` value was not ``T``.
    other_locus : int
        Rows outside IGH, IGK, and IGL.
    empty_alignment : int
        Rows empty after removing alignment gaps.
    stop_codon : int
        Rows containing a stop codon.
    kept : int
        Rows retained, including clonal copies.
    distinct : int
        Distinct protein sequences.
    multi_locus : int
        Distinct sequences observed at multiple loci.
    """

    sequence_field: str
    rows: int
    not_productive: int
    other_locus: int
    empty_alignment: int
    stop_codon: int
    kept: int
    distinct: int
    multi_locus: int


def fasta_entry_name(locus: str, sequence: str) -> str:
    """Return a deterministic FASTA identifier for one repertoire sequence.

    Parameters
    ----------
    locus : str
        IGH, IGK, or IGL.
    sequence : str
        Ungapped amino-acid sequence.

    Returns
    -------
    str
        Identifier of the form ``IGH_<16 hex digits>``.

    Examples
    --------
    >>> fasta_entry_name("IGH", "QVQLVQSGAEVKKPGASVKVSCKAS")
    'IGH_0b0a800c1af13a5b'
    """
    # A 64-bit digest prefix; ``write_fasta`` detects collisions.
    digest = sequence_id(sequence)
    return f"{locus}_{digest[:16]}"


@dataclass
class _ExclusionCounts:
    not_productive: int = 0
    other_locus: int = 0
    empty_alignment: int = 0
    stop_codon: int = 0

    @property
    def total(self) -> int:
        return self.not_productive + self.other_locus + self.empty_alignment + self.stop_codon


@dataclass(slots=True)
class _SequenceEntry:
    locus: str
    count: int


@dataclass
class _RepertoireState:
    entries: dict[str, _SequenceEntry]
    conflicted: set[str]
    excluded: _ExclusionCounts
    rows: int = 0


@dataclass
class _BuildState:
    repertoire: _RepertoireState
    raw_records: Path
    writer: pq.ParquetWriter | None = None


def _rows_kept(chunk: pd.DataFrame, excluded: _ExclusionCounts, sequence_field: str) -> pd.DataFrame:
    """Filter one chunk and update disjoint exclusion counts."""
    productive = chunk["productive"] == "T"
    productive_rows = int(productive.sum())
    excluded.not_productive += len(chunk) - productive_rows
    located = productive & chunk["locus"].isin(("IGH", "IGK", "IGL"))
    excluded.other_locus += productive_rows - int(located.sum())
    gaps = str.maketrans("", "", ".-")
    sequences = chunk.loc[located, sequence_field].str.upper().str.translate(gaps)
    present = sequences != ""
    excluded.empty_alignment += int((~present).sum())
    sequences = sequences.loc[present]
    coding = ~sequences.str.contains("*", regex=False)
    excluded.stop_codon += int((~coding).sum())
    sequences = sequences.loc[coding]
    return chunk.loc[sequences.index].assign(sequence=sequences)


def _update_entries(entries: dict[str, _SequenceEntry], conflicted: set[str], rows: pd.DataFrame) -> None:
    for locus, sequence in zip(rows["locus"], rows["sequence"], strict=True):
        entry = entries.get(sequence)
        if entry is None:
            entries[sequence] = _SequenceEntry(locus, 1)
            continue
        entry.count += 1
        if entry.locus != locus:
            conflicted.add(sequence)
            entry.locus = min(entry.locus, locus)


def _selection_from_entries(
    airr_tsv: Path,
    sequence_field: str,
    state: _RepertoireState,
) -> Selection:
    if not state.entries:
        raise ValueError(f"no productive IGH/IGK/IGL protein sequence in {airr_tsv}")
    kept_count = sum(entry.count for entry in state.entries.values())
    assert state.excluded.total + kept_count == state.rows, "row dispositions must partition the input"
    assert len(state.entries) <= kept_count, "a distinct sequence needs at least one row"
    return Selection(
        sequence_field=sequence_field,
        rows=state.rows,
        not_productive=state.excluded.not_productive,
        other_locus=state.excluded.other_locus,
        empty_alignment=state.excluded.empty_alignment,
        stop_codon=state.excluded.stop_codon,
        kept=kept_count,
        distinct=len(state.entries),
        multi_locus=len(state.conflicted),
    )


def _write_raw_records(state: _BuildState, rows: pd.DataFrame) -> None:
    if rows.empty:
        return
    table = pa.Table.from_pydict(
        {
            "sequence": rows["sequence"].tolist(),
            **{column: rows[column].tolist() for column in RECORD_COLUMNS},
        }
    )
    if state.writer is None:
        state.writer = pq.ParquetWriter(state.raw_records, table.schema)
    state.writer.write_table(table)


def _finish_records_parquet(
    raw_records: Path,
    path: Path,
    entries: Mapping[str, _SequenceEntry],
    batch_rows: int,
) -> int:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.unlink(missing_ok=True)
    writer: pq.ParquetWriter | None = None
    records_written = 0
    try:
        try:
            for batch in pq.ParquetFile(raw_records).iter_batches(batch_size=batch_rows):
                table = pa.Table.from_batches([batch])
                names = [
                    fasta_entry_name(entries[sequence].locus, sequence)
                    for sequence in table.column("sequence").to_pylist()
                ]
                table = table.add_column(0, "name", pa.array(names, type=pa.string()))
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema)
                writer.write_table(table)
                records_written += len(table)
        finally:
            if writer is not None:
                writer.close()
        if records_written:
            temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    if not records_written:
        raise ValueError(f"no productive IGH/IGK/IGL record in {raw_records}")
    return records_written


def write_fasta(entries: Mapping[str, _SequenceEntry], path: Path) -> None:
    """Write distinct protein sequences as a deterministic FASTA.

    Parameters
    ----------
    entries : Mapping[str, _SequenceEntry]
        Ungapped sequence mapped to locus and copy count.
    path : pathlib.Path
        Destination FASTA.

    Raises
    ------
    ValueError
        If two sequences share a truncated digest.
    """
    names_seen: set[str] = set()
    with path.open("w") as handle:
        for sequence in sorted(entries):
            entry = entries[sequence]
            locus, copy_count = entry.locus, entry.count
            name = fasta_entry_name(locus, sequence)
            if name in names_seen:
                raise ValueError(f"digest collision on {name}; widen the digest prefix in fasta_entry_name")
            names_seen.add(name)
            handle.write(f">{name} locus={locus} copies={copy_count}\n{sequence}\n")


def records_path(fasta: Path) -> Path:
    return fasta.with_suffix(".records.parquet")


def donor_fasta_path(directory: Path, donor: str) -> Path:
    return directory / f"{donor}.ig.fasta"


def selection_path(fasta: Path) -> Path:
    return fasta.with_suffix(".selection.json")


def _build_states(fastas: dict[str, Path]) -> dict[str, _BuildState]:
    states = {}
    for sequence_field, fasta in fastas.items():
        fasta.parent.mkdir(parents=True, exist_ok=True)
        raw_records = records_path(fasta).with_name(f".{records_path(fasta).name}.raw")
        raw_records.unlink(missing_ok=True)
        states[sequence_field] = _BuildState(_RepertoireState({}, set(), _ExclusionCounts()), raw_records)
    return states


def _read_donor_repertoires(airr_tsv: Path, states: dict[str, _BuildState], chunk_rows: int) -> None:
    columns = list(dict.fromkeys([*SELECTION_COLUMNS, *states, *RECORD_COLUMNS]))
    try:
        reader = pd.read_csv(
            airr_tsv,
            sep="\t",
            usecols=columns,
            dtype=str,
            na_filter=False,
            chunksize=chunk_rows,
        )
        for chunk in reader:
            for sequence_field, state in states.items():
                repertoire = state.repertoire
                repertoire.rows += len(chunk)
                rows = _rows_kept(chunk, repertoire.excluded, sequence_field)
                _update_entries(repertoire.entries, repertoire.conflicted, rows)
                _write_raw_records(state, rows)
    finally:
        for state in states.values():
            if state.writer is not None:
                state.writer.close()
                state.writer = None


def _build_donor_ig_fastas(
    airr_tsv: Path,
    fastas: dict[str, Path],
    chunk_rows: int = 500_000,
) -> dict[str, Selection]:
    """Build one donor's requested protein FASTAs and record tables in one input pass."""
    assert chunk_rows > 0, "streaming needs at least one row per chunk"
    states = _build_states(fastas)
    logger.info("reading {} once for {}", airr_tsv, tuple(states))
    try:
        _read_donor_repertoires(airr_tsv, states, chunk_rows)
        selections = {
            sequence_field: _selection_from_entries(airr_tsv, sequence_field, state.repertoire)
            for sequence_field, state in states.items()
        }
        for sequence_field, state in states.items():
            fasta = fastas[sequence_field]
            entries = state.repertoire.entries
            write_fasta(entries, fasta)
            records = _finish_records_parquet(state.raw_records, records_path(fasta), entries, chunk_rows)
            state.raw_records.unlink()
            selection = selections[sequence_field]
            assert records == selection.kept, "the records parquet and FASTA selection disagree"
            selection_path(fasta).write_text(json.dumps(asdict(selection), indent=2) + "\n", encoding="utf-8")
            logger.info(
                "{}: {} rows -> {} kept -> {} distinct sequences",
                fasta.name,
                selection.rows,
                selection.kept,
                selection.distinct,
            )
            state.repertoire.entries.clear()
            state.repertoire.conflicted.clear()
        return selections
    finally:
        for state in states.values():
            state.raw_records.unlink(missing_ok=True)


def _run_donor_jobs(samples: list[Path], staging: Path, workers: int) -> None:
    jobs = []
    for sample in sorted(samples, key=lambda path: (path / "airr.tsv").stat().st_size, reverse=True):
        donor = f"Ind{int(sample.name.removeprefix(SAMPLE_DIR_PREFIX))}"
        fastas = {field: donor_fasta_path(staging / field, donor) for field in SEQUENCE_FIELDS}
        jobs.append((sample / "airr.tsv", fastas))
    if workers == 1:
        for airr_tsv, fastas in jobs:
            _build_donor_ig_fastas(airr_tsv, fastas)
    else:
        with multiprocessing.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            pool.starmap(_build_donor_ig_fastas, jobs, chunksize=1)


def run(config: dict) -> None:
    """Write per-donor FASTAs and matching AIRR record tables for the complete cohort.

    Parameters
    ----------
    config : dict
        Resolved plasma configuration with the ``workflow.airr_tables`` input (``sample_S*/airr.tsv``),
        the new ``bcr.fasta.root`` output, ``provenance.scratch_dir`` and the ``airr_references`` worker count.
    """
    airr_dir = Path(config["workflow"]["airr_tables"])
    out_dir = Path(config["bcr"]["fasta"]["root"])
    scratch_dir = Path(config["provenance"]["scratch_dir"])
    scratch_dir.mkdir(parents=True, exist_ok=True)
    workers = config["workflow"]["stages"]["airr_references"]["cpus_per_task"]
    samples = [airr_dir / f"{SAMPLE_DIR_PREFIX}{index:02d}" for index in range(1, len(DONORS) + 1)]
    if out_dir.exists():
        raise FileExistsError(f"Choose a fresh AIRR output directory: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=scratch_dir) as scratch,
        tempfile.TemporaryDirectory(dir=out_dir.parent) as temp,
    ):
        _run_donor_jobs(samples, Path(scratch), workers)
        staged = Path(temp) / out_dir.name
        shutil.copytree(scratch, staged)
        staged.rename(out_dir)


@app.command()
def main(config_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Build the donor AIRR FASTAs from a plasma configuration file."""
    run(load_config(config_path))


if __name__ == "__main__":
    app()
