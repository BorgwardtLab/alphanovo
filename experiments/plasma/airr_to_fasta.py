"""Build protein FASTAs and record tables from AIRR repertoire tables.

Productive IGH, IGK, and IGL rows are ungapped, checked for stop codons, and collapsed by protein
sequence. Ambiguous ``X`` residues remain because removing them would join unrelated sequence.
The selected AIRR protein column is recorded with each output generation.
"""

import hashlib
import json
import multiprocessing
import os
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger

from experiments.plasma.plasma_config import DONORS

app = typer.Typer(add_completion=False)

LOCI = ("IGH", "IGK", "IGL")
PRODUCTIVE = "T"
STOP_CODON = "*"
GAPS = str.maketrans("", "", ".-")
REGIONS = ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")
RECORD_COLUMNS = tuple(
    dict.fromkeys(
        (
            "sequence_id",
            "locus",
            "v_call",
            "j_call",
            "cdr3_aa",
            "sequence_alignment_aa",
            "germline_alignment_aa",
            *(f"{region}_aa" for region in REGIONS),
        )
    )
)
BASE_COLUMNS = ("locus", "productive")
# ``sequence_alignment_aa`` ends at FR4 and cannot represent variable-to-constant junctions.
# ``sequence_aa`` translates the whole read and may include upstream amplicon residues. The caller
# chooses the biological scope, and the generation record preserves that choice.
SEQUENCE_FIELDS = ("sequence_alignment_aa", "sequence_aa")
DEFAULT_SEQUENCE_FIELD = SEQUENCE_FIELDS[0]
# Each worker streams one donor and retains its distinct sequences, so memory bounds concurrency.
DEFAULT_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
# Use a 64-bit digest prefix; ``write_fasta`` detects collisions.
ID_HEX = 16
# AIRR ``sample_S01`` through ``sample_S18`` map by index to plasma ``Ind1`` through ``Ind18``.
SAMPLE_PREFIX = "sample_S"
GENERATION_ROOT_NAME = ".ig_fasta_generations"
CURRENT_GENERATION_NAME = "current"
GENERATION_RECORD_NAME = "generation.json"
COHORT_MANIFEST_NAME = "ig_fasta_manifest.tsv"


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


def sequence_id(locus: str, sequence: str) -> str:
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
    >>> from airr_to_fasta import sequence_id
    >>> sequence_id("IGH", "QVQLVQSGAEVKKPGASVKVSCKAS")
    'IGH_0b0a800c1af13a5b'
    """
    digest = hashlib.sha256(sequence.encode()).hexdigest()
    return f"{locus}_{digest[:ID_HEX]}"


@dataclass
class _Excluded:
    not_productive: int = 0
    other_locus: int = 0
    empty_alignment: int = 0
    stop_codon: int = 0

    @property
    def total(self) -> int:
        return self.not_productive + self.other_locus + self.empty_alignment + self.stop_codon


def _retained(chunk: pd.DataFrame, excluded: _Excluded, sequence_field: str) -> pd.DataFrame:
    """Filter one chunk and update disjoint exclusion counts."""
    productive = chunk.loc[chunk["productive"] == PRODUCTIVE]
    excluded.not_productive += len(chunk) - len(productive)
    located = productive.loc[productive["locus"].isin(LOCI)]
    excluded.other_locus += len(productive) - len(located)
    sequences = located[sequence_field].str.upper().str.translate(GAPS)
    present = sequences.str.len() > 0
    excluded.empty_alignment += int((~present).sum())
    sequences = sequences.loc[present]
    coding = ~sequences.str.contains(STOP_CODON, regex=False)
    excluded.stop_codon += int((~coding).sum())
    sequences = sequences.loc[coding]
    return located.loc[sequences.index].assign(sequence=sequences)


def read_repertoire(
    airr: Path,
    sequence_field: str = DEFAULT_SEQUENCE_FIELD,
    chunk_rows: int = 500_000,
) -> tuple[dict[str, tuple[str, int]], Selection]:
    """Read distinct productive IG protein sequences from an AIRR table.

    Parameters
    ----------
    airr : pathlib.Path
        AIRR TSV.
    sequence_field : str
        AIRR protein column, one of :data:`SEQUENCE_FIELDS`.
    chunk_rows : int
        Rows per read chunk.

    Returns
    -------
    dict[str, tuple[str, int]]
        Ungapped sequence mapped to locus and row count.
    Selection
        Row disposition.

    Raises
    ------
    ValueError
        If ``sequence_field`` is unsupported or no sequence survives.
    """
    assert chunk_rows > 0, "streaming needs at least one row per chunk"
    if sequence_field not in SEQUENCE_FIELDS:
        raise ValueError(f"sequence_field must be one of {SEQUENCE_FIELDS}, not {sequence_field!r}")
    entries: dict[str, list] = {}
    conflicted: set[str] = set()
    excluded = _Excluded()
    rows = 0
    reader = pd.read_csv(
        airr,
        sep="\t",
        usecols=[*BASE_COLUMNS, sequence_field],
        dtype=str,
        na_filter=False,
        chunksize=chunk_rows,
    )
    for chunk in reader:
        rows += len(chunk)
        kept_chunk = _retained(chunk, excluded, sequence_field)
        for locus, sequence in zip(kept_chunk["locus"], kept_chunk["sequence"], strict=True):
            entry = entries.get(sequence)
            if entry is None:
                entries[sequence] = [locus, 1]
                continue
            entry[1] += 1
            if entry[0] != locus:
                conflicted.add(sequence)
                entry[0] = min(entry[0], locus)
    if not entries:
        raise ValueError(f"no productive IGH/IGK/IGL protein sequence in {airr}")
    kept = sum(entry[1] for entry in entries.values())
    assert excluded.total + kept == rows, "row dispositions must partition the input"
    assert len(entries) <= kept, "a distinct sequence needs at least one row"
    return {sequence: (locus, count) for sequence, (locus, count) in entries.items()}, Selection(
        sequence_field=sequence_field,
        rows=rows,
        not_productive=excluded.not_productive,
        other_locus=excluded.other_locus,
        empty_alignment=excluded.empty_alignment,
        stop_codon=excluded.stop_codon,
        kept=kept,
        distinct=len(entries),
        multi_locus=len(conflicted),
    )


def build_record_table(
    airr: Path,
    path: Path,
    sequence_field: str = DEFAULT_SEQUENCE_FIELD,
    chunk_rows: int = 500_000,
) -> int:
    """Write retained AIRR records keyed by their FASTA identifiers.

    Records remain in AIRR row order and use the same filter as the FASTA.

    Parameters
    ----------
    airr : pathlib.Path
        AIRR TSV.
    path : pathlib.Path
        Destination parquet.
    sequence_field : str
        AIRR protein column, one of :data:`SEQUENCE_FIELDS`.
    chunk_rows : int
        Rows per read chunk.

    Returns
    -------
    int
        Records written.

    Raises
    ------
    ValueError
        If ``sequence_field`` is unsupported or no record survives.
    """
    assert chunk_rows > 0, "streaming needs at least one row per chunk"
    if sequence_field not in SEQUENCE_FIELDS:
        raise ValueError(f"sequence_field must be one of {SEQUENCE_FIELDS}, not {sequence_field!r}")
    columns = list(dict.fromkeys([*BASE_COLUMNS, sequence_field, *RECORD_COLUMNS]))
    excluded = _Excluded()
    written = 0
    writer: pq.ParquetWriter | None = None
    reader = pd.read_csv(airr, sep="\t", usecols=columns, dtype=str, na_filter=False, chunksize=chunk_rows)
    try:
        for chunk in reader:
            kept = _retained(chunk, excluded, sequence_field)
            if kept.empty:
                continue
            names = [
                sequence_id(locus, sequence) for locus, sequence in zip(kept["locus"], kept["sequence"], strict=True)
            ]
            table = pa.Table.from_pydict(
                {
                    "name": names,
                    "sequence": kept["sequence"].tolist(),
                    **{column: kept[column].tolist() for column in RECORD_COLUMNS},
                }
            )
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema)
            writer.write_table(table)
            written += len(kept)
    finally:
        if writer is not None:
            writer.close()
    if not written:
        raise ValueError(f"no productive IGH/IGK/IGL record in {airr}")
    return written


def write_fasta(entries: dict[str, tuple[str, int]], path: Path) -> None:
    """Write distinct protein sequences as a deterministic FASTA.

    Parameters
    ----------
    entries : dict[str, tuple[str, int]]
        Ungapped sequence mapped to locus and copy count.
    path : pathlib.Path
        Destination FASTA.

    Raises
    ------
    ValueError
        If two sequences share a truncated digest.
    """
    seen: dict[str, str] = {}
    with path.open("w") as handle:
        for sequence in sorted(entries):
            locus, count = entries[sequence]
            name = sequence_id(locus, sequence)
            claimed = seen.setdefault(name, sequence)
            if claimed != sequence:
                raise ValueError(f"digest collision on {name}; widen ID_HEX")
            handle.write(f">{name} locus={locus} copies={count}\n{sequence}\n")


def donor_label(sample_dir: str) -> str:
    """Return the plasma donor label for an AIRR sample directory.

    Parameters
    ----------
    sample_dir : str
        Directory name such as ``sample_S07``.

    Returns
    -------
    str
        Donor label such as ``Ind7``.

    Raises
    ------
    ValueError
        If the directory does not follow the demultiplexing convention.

    Example
    -------
    >>> from airr_to_fasta import donor_label
    >>> donor_label("sample_S07")
    'Ind7'
    """
    if not sample_dir.startswith(SAMPLE_PREFIX):
        raise ValueError(f"not an AIRR sample directory: {sample_dir}")
    index = sample_dir.removeprefix(SAMPLE_PREFIX)
    if not index.isdigit():
        raise ValueError(f"sample directory has no numeric index: {sample_dir}")
    return f"Ind{int(index)}"


def record_path(fasta: Path) -> Path:
    return fasta.with_suffix(".records.parquet")


def iter_sample_dirs(airr_dir: Path) -> Iterator[Path]:
    samples = sorted(path for path in airr_dir.iterdir() if path.is_dir() and path.name.startswith(SAMPLE_PREFIX))
    if not samples:
        raise FileNotFoundError(f"no {SAMPLE_PREFIX}* directories under {airr_dir}")
    yield from samples


def build_one(airr: Path, out_fasta: Path, sequence_field: str = DEFAULT_SEQUENCE_FIELD) -> Selection:
    """Build one donor's FASTA, AIRR record table, and selection record."""
    logger.info("reading {} ({})", airr, sequence_field)
    entries, selection = read_repertoire(airr, sequence_field)
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    write_fasta(entries, out_fasta)
    records = build_record_table(airr, record_path(out_fasta), sequence_field)
    assert records == selection.kept, "the record table and the FASTA disagree on the records kept"
    out_fasta.with_suffix(".selection.json").write_text(json.dumps(asdict(selection), indent=2) + "\n")
    logger.info(
        "{}: {} rows -> {} kept -> {} distinct sequences, {} records",
        out_fasta.name,
        selection.rows,
        selection.kept,
        selection.distinct,
        records,
    )
    return selection


@app.command("build")
def build_cmd(
    airr: Path = typer.Option(..., help="AIRR TSV for one donor."),
    out: Path = typer.Option(..., help="Destination FASTA."),
    sequence_field: str = typer.Option(DEFAULT_SEQUENCE_FIELD, help=f"AIRR protein column {SEQUENCE_FIELDS}."),
) -> None:
    """Build one donor's repertoire artifacts."""
    build_one(airr, out, sequence_field)


def _build_task(job: tuple[Path, Path, str]) -> Selection:
    airr, fasta, sequence_field = job
    return build_one(airr, fasta, sequence_field)


def _cohort_samples(airr_dir: Path) -> list[Path]:
    """Return the complete cohort in canonical donor order."""
    by_donor: dict[str, Path] = {}
    for path in iter_sample_dirs(airr_dir):
        donor = donor_label(path.name)
        if donor in by_donor:
            raise ValueError(f"{airr_dir} names {donor} more than once: {by_donor[donor].name}, {path.name}")
        by_donor[donor] = path
    missing = set(DONORS) - set(by_donor)
    unexpected = set(by_donor) - set(DONORS)
    if missing or unexpected:
        raise ValueError(
            f"{airr_dir} must hold the complete {len(DONORS)}-donor AIRR roster; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    return [by_donor[donor] for donor in DONORS]


def _input_record(samples: list[Path], sequence_field: str) -> dict:
    """Describe the AIRR inputs that define one immutable output generation."""
    airr_inputs = []
    for sample in samples:
        airr = (sample / "airr.tsv").resolve(strict=True)
        stat = airr.stat()
        if not airr.is_file() or stat.st_size <= 0:
            raise ValueError(f"AIRR input is not a non-empty file: {airr}")
        airr_inputs.append(
            {
                "donor": donor_label(sample.name),
                "sample": sample.name,
                "airr": str(airr),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return {"schema": 2, "sequence_field": sequence_field, "airr_inputs": airr_inputs}


def _generation_digest(record: dict) -> str:
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _manifest_rows(
    samples: list[Path],
    destination: Path,
    selections: dict[int, Selection],
    input_record: dict,
) -> list[dict]:
    rows = []
    for slot, sample in enumerate(samples):
        donor = donor_label(sample.name)
        fasta = (destination / f"{donor}.ig.fasta").resolve(strict=False)
        rows.append(
            {
                "donor": donor,
                "sample": sample.name,
                "airr": input_record["airr_inputs"][slot]["airr"],
                "ig_fasta": str(fasta),
                "records": str(record_path(fasta)),
                "selection": str(fasta.with_suffix(".selection.json")),
                **asdict(selections[slot]),
            }
        )
    return rows


def _validate_generation(destination: Path, record: dict) -> None:
    """Reject a generation unless every donor artifact agrees with its manifest."""
    saved_record = json.loads((destination / GENERATION_RECORD_NAME).read_text(encoding="utf-8"))
    if saved_record != record:
        raise RuntimeError(f"generation identity disagrees at {destination}")
    manifest_path = destination / COHORT_MANIFEST_NAME
    manifest = pd.read_csv(manifest_path, sep="\t")
    if manifest["donor"].tolist() != list(DONORS):
        raise ValueError(f"{manifest_path} does not contain the complete donor roster")
    for row in manifest.itertuples(index=False):
        fasta = Path(row.ig_fasta).resolve(strict=True)
        records = Path(row.records).resolve(strict=True)
        selection = Path(row.selection).resolve(strict=True)
        expected = destination.resolve() / f"{row.donor}.ig.fasta"
        if (
            fasta != expected
            or records != record_path(expected)
            or selection != expected.with_suffix(".selection.json")
        ):
            raise ValueError(f"{row.donor} manifest paths do not resolve inside {destination}")
        selected = json.loads(selection.read_text(encoding="utf-8"))
        parquet = pq.ParquetFile(records)
        missing_columns = sorted({"name", "sequence", *RECORD_COLUMNS} - set(parquet.schema_arrow.names))
        if fasta.stat().st_size <= 0 or parquet.metadata.num_rows != selected["kept"]:
            raise ValueError(f"{row.donor} FASTA, records, and selection do not describe one complete build")
        if missing_columns:
            raise ValueError(f"{row.donor} AIRR record parquet lacks published columns: {missing_columns}")


def _publish_pointer(out_dir: Path, generation: Path) -> Path:
    """Atomically point readers at one complete cohort generation."""
    current = out_dir / CURRENT_GENERATION_NAME
    temporary = out_dir / f".{CURRENT_GENERATION_NAME}.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(Path(GENERATION_ROOT_NAME) / generation.name, target_is_directory=True)
    temporary.replace(current)
    return current / COHORT_MANIFEST_NAME


def _build_generation(
    samples: list[Path],
    out_dir: Path,
    sequence_field: str,
    workers: int,
    record: dict,
) -> Path:
    """Build into staging, validate, then rename the immutable generation into place."""
    generations = out_dir / GENERATION_ROOT_NAME
    generations.mkdir(parents=True, exist_ok=True)
    destination = generations / _generation_digest(record)
    if destination.exists():
        _validate_generation(destination, record)
        return destination
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=generations))
    try:
        jobs = [
            (sample / "airr.tsv", staging / f"{donor}.ig.fasta", sequence_field)
            for sample, donor in zip(samples, DONORS, strict=True)
        ]
        order = sorted(range(len(jobs)), key=lambda slot: -jobs[slot][0].stat().st_size)
        worker_count = min(workers, len(jobs))
        if worker_count == 1:
            done = [_build_task(jobs[slot]) for slot in order]
        else:
            with multiprocessing.get_context("fork").Pool(worker_count) as children:
                done = children.map(_build_task, [jobs[slot] for slot in order], chunksize=1)
        selections = dict(zip(order, done, strict=True))
        rows = _manifest_rows(samples, destination, selections, record)
        pd.DataFrame(rows).to_csv(staging / COHORT_MANIFEST_NAME, sep="\t", index=False)
        (staging / GENERATION_RECORD_NAME).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        staging.replace(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    _validate_generation(destination, record)
    return destination


def build_cohort(
    airr_dir: Path,
    out_dir: Path,
    sequence_field: str = DEFAULT_SEQUENCE_FIELD,
    workers: int = DEFAULT_WORKERS,
) -> Path:
    """Build and atomically publish one complete 18-donor repertoire generation."""
    assert workers >= 1, "a cohort build needs at least one worker"
    if sequence_field not in SEQUENCE_FIELDS:
        raise ValueError(f"sequence_field must be one of {SEQUENCE_FIELDS}, not {sequence_field!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = _cohort_samples(airr_dir)
    record = _input_record(samples, sequence_field)
    logger.info("building {} donor FASTAs from {} on {} workers", len(samples), sequence_field, workers)
    generation = _build_generation(samples, out_dir, sequence_field, workers, record)
    manifest = _publish_pointer(out_dir, generation)
    logger.info(
        "published {} donor FASTAs through {} -> {}", len(samples), out_dir / CURRENT_GENERATION_NAME, generation
    )
    return manifest


@app.command("build-cohort")
def build_cohort_cmd(
    airr_dir: Path = typer.Option(..., help="Directory holding sample_S*/airr.tsv inputs."),
    out_dir: Path = typer.Option(..., help="Directory to write <donor>.ig.fasta into."),
    sequence_field: str = typer.Option(DEFAULT_SEQUENCE_FIELD, help=f"AIRR protein column {SEQUENCE_FIELDS}."),
    workers: int = typer.Option(DEFAULT_WORKERS, min=1, help="Donors to build at once, one child process each."),
) -> None:
    """Build one repertoire FASTA per donor and a manifest pairing donors to files."""
    build_cohort(airr_dir, out_dir, sequence_field, workers)


if __name__ == "__main__":
    app()
