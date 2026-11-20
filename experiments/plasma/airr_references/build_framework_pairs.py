"""Build a cohort table of framework amino-acid sequence pairs that flank each CDR in AIRR records."""

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils.io import write_tsv_atomic
from experiments.plasma.airr_references.build_airr_fastas import DONOR_LABELS

app = typer.Typer(add_completion=False)

OUTPUT_COLUMNS = (
    "locus",
    "cdr",
    "left_framework_region",
    "left_sequence_aa",
    "right_framework_region",
    "right_sequence_aa",
    "read_count",
    "donor_count",
    "donors",
)
REGION_COLUMNS = (
    "fwr1_aa",
    "cdr1_aa",
    "fwr2_aa",
    "cdr2_aa",
    "fwr3_aa",
    "cdr3_aa",
    "fwr4_aa",
)
REQUIRED_COLUMNS = ("sequence", "locus", *REGION_COLUMNS)
CDR_FLANKS = (
    ("CDR1", "FWR1", "fwr1_aa", "FWR2", "fwr2_aa"),
    ("CDR2", "FWR2", "fwr2_aa", "FWR3", "fwr3_aa"),
    ("CDR3", "FWR3", "fwr3_aa", "FWR4", "fwr4_aa"),
)
BATCH_ROWS_DEFAULT = 250_000
_GAP_TRANSLATION = str.maketrans("", "", ".-")


@dataclass
class _Support:
    read_count: int = 0
    donors: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class _PairAggregation:
    supports: dict[tuple[str, str, str, str, str, str], _Support]
    rows_read: int
    validated_rows: int


def _donor_sort_key(donor: str) -> tuple[int, str]:
    match = re.fullmatch(r"Ind([1-9][0-9]*)", donor)
    if match is None:
        raise ValueError(f"invalid AIRR donor label: {donor!r}")
    return int(match.group(1)), donor


def _normalize_amino_acid(value: object, *, column: str, path: Path) -> str:
    if value is None or pd.isna(value):
        return ""
    if not isinstance(value, str):
        raise TypeError(f"{path} has a non-string value in {column}: {value!r}")
    return value.strip().upper().translate(_GAP_TRANSLATION)


def _extract_batch(
    frame: pd.DataFrame,
    donor: str,
    path: Path,
    supports: dict[tuple[str, str, str, str, str, str], _Support],
) -> tuple[int, int]:
    normalized = {
        column: [_normalize_amino_acid(value, column=column, path=path) for value in frame[column].tolist()]
        for column in REQUIRED_COLUMNS
    }
    valid_rows = 0
    observed_pairs = 0
    for row_index in range(len(frame)):
        locus = normalized["locus"][row_index]
        if locus not in {"IGH", "IGK", "IGL"}:
            raise ValueError(f"{path} has invalid locus {locus!r}")
        sequence = normalized["sequence"][row_index]
        reconstruction = "".join(normalized[column][row_index] for column in REGION_COLUMNS)
        if not sequence or reconstruction != sequence:
            continue
        valid_rows += 1
        for cdr, left_region, left_column, right_region, right_column in CDR_FLANKS:
            left_sequence = normalized[left_column][row_index]
            right_sequence = normalized[right_column][row_index]
            if not left_sequence or not right_sequence:
                continue
            key = (locus, cdr, left_region, left_sequence, right_region, right_sequence)
            support = supports.setdefault(key, _Support())
            support.read_count += 1
            support.donors.add(donor)
            observed_pairs += 1
    return valid_rows, observed_pairs


def _aggregate_framework_pairs(
    donor_records: list[tuple[str, Path]],
    batch_rows: int,
) -> _PairAggregation:
    supports: dict[tuple[str, str, str, str, str, str], _Support] = {}
    rows_read = 0
    validated_rows = 0
    for donor, path in donor_records:
        parquet = pq.ParquetFile(path)
        missing = set(REQUIRED_COLUMNS) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"{path} lacks required AIRR record columns: {sorted(missing)}")
        donor_rows = parquet.metadata.num_rows
        if donor_rows == 0:
            raise ValueError(f"AIRR record table contains no rows: {path}")
        logger.debug("reading {} AIRR framework records from {}", donor, path)
        rows_read += donor_rows
        donor_validated = 0
        donor_pairs = 0
        for batch_index, batch in enumerate(
            parquet.iter_batches(batch_size=batch_rows, columns=list(REQUIRED_COLUMNS)),
            start=1,
        ):
            batch_validated, batch_pairs = _extract_batch(batch.to_pandas(), donor, path, supports)
            donor_validated += batch_validated
            donor_pairs += batch_pairs
            logger.debug(
                "{} batch {}: {:,} rows, {:,} validated, {:,} paired flanks",
                donor,
                batch_index,
                len(batch),
                batch_validated,
                batch_pairs,
            )
        validated_rows += donor_validated
        logger.info(
            "{}: {:,} rows -> {:,} validated rows -> {:,} paired CDR flanks",
            donor,
            donor_rows,
            donor_validated,
            donor_pairs,
        )
    if rows_read == 0:
        raise ValueError("AIRR generation contains no records")
    if not supports:
        raise ValueError("AIRR generation contains no validated records with paired CDR flanks")
    return _PairAggregation(
        supports=supports,
        rows_read=rows_read,
        validated_rows=validated_rows,
    )


def _framework_pair_frame(supports: dict[tuple[str, str, str, str, str, str], _Support]) -> pd.DataFrame:
    rows = []
    for key in sorted(supports):
        support = supports[key]
        donors = sorted(support.donors, key=_donor_sort_key)
        rows.append(
            {
                **dict(zip(OUTPUT_COLUMNS[:6], key, strict=True)),
                "read_count": support.read_count,
                "donor_count": len(donors),
                "donors": ",".join(donors),
            }
        )
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


@app.command()
def main(
    records_dir: Path = typer.Option(Path("output/plasma/airr/sequence_alignment_aa"), exists=True, file_okay=False),
    output_path: Path = typer.Option(Path("output/plasma/airr_framework_pairs.tsv")),
    batch_rows: int = typer.Option(BATCH_ROWS_DEFAULT, min=1),
) -> None:
    """Extract pairs of framework sequences flanking each CDR in the same aligned AIRR read."""
    records = [(donor, records_dir / f"{donor}.ig.records.parquet") for donor in DONOR_LABELS]
    aggregation = _aggregate_framework_pairs(records, batch_rows)
    output = _framework_pair_frame(aggregation.supports)
    write_tsv_atomic(output, output_path)
    logger.info(
        "Read {:,} rows, validated {:,}, retained {:,} flank pairs",
        aggregation.rows_read,
        aggregation.validated_rows,
        len(output),
    )


if __name__ == "__main__":
    app()
