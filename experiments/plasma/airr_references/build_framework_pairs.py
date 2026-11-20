"""Build a cohort table of framework amino-acid sequence pairs that flank each CDR in AIRR records."""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import typer

from alphanovo.constants.imgt import AIRR_REGION_COLUMNS, PAIR_COLUMNS
from alphanovo.utils.io import write_tsv_atomic
from experiments.plasma.provenance.airr_inputs import DONORS

app = typer.Typer(add_completion=False)

REQUIRED_COLUMNS = ("sequence", "locus", *AIRR_REGION_COLUMNS)
CDR_FLANKS = (
    ("CDR1", "FR1", "fwr1_aa", "FR2", "fwr2_aa"),
    ("CDR2", "FR2", "fwr2_aa", "FR3", "fwr3_aa"),
    ("CDR3", "FR3", "fwr3_aa", "FR4", "fwr4_aa"),
)
BATCH_ROWS_DEFAULT = 250_000
_GAP_TRANSLATION = str.maketrans("", "", ".-")


def normalize_amino_acid(value: object, *, column: str, path: Path) -> str:
    if value is None or pd.isna(value):
        return ""
    if not isinstance(value, str):
        raise TypeError(f"{path} has a non-string value in {column}: {value!r}")
    return value.strip().upper().translate(_GAP_TRANSLATION)


def _flanks(frame: pd.DataFrame) -> pd.DataFrame:
    clean = frame.apply(lambda col: col.fillna("").str.strip().str.upper().str.translate(_GAP_TRANSLATION))
    if not clean.locus.isin(["IGH", "IGK", "IGL"]).all():
        raise ValueError("AIRR records contain an invalid immunoglobulin locus")
    reconstructed = clean[AIRR_REGION_COLUMNS[0]].str.cat([clean[col] for col in AIRR_REGION_COLUMNS[1:]])
    clean = clean[clean.sequence.ne("") & clean.sequence.eq(reconstructed)]
    frames = []
    for cdr, left, left_column, right, right_column in CDR_FLANKS:
        rows = clean[clean[left_column].ne("") & clean[right_column].ne("")]
        pairs = rows[["locus", left_column, right_column]].rename(
            columns={left_column: "left_sequence_aa", right_column: "right_sequence_aa"}
        )
        frames.append(pairs.assign(cdr=cdr, left_framework_region=left, right_framework_region=right))
    return pd.concat(frames).groupby(list(PAIR_COLUMNS[:6])).size().rename("read_count").reset_index()


@app.command()
def main(
    records_dir: Path = typer.Option(Path("output/plasma/airr/sequence_alignment_aa"), exists=True, file_okay=False),
    output_path: Path = typer.Option(Path("output/plasma/airr_framework_pairs.tsv")),
    batch_rows: int = typer.Option(BATCH_ROWS_DEFAULT, min=1),
) -> None:
    """Extract pairs of framework sequences flanking each CDR in the same aligned AIRR read."""
    counts = []
    keys = list(PAIR_COLUMNS[:6])
    for donor in DONORS:
        parquet = pq.ParquetFile(records_dir / f"{donor}.ig.records.parquet")
        chunks = [
            _flanks(batch.to_pandas())
            for batch in parquet.iter_batches(batch_size=batch_rows, columns=list(REQUIRED_COLUMNS))
        ]
        if chunks:
            counts.append(pd.concat(chunks).groupby(keys).read_count.sum().reset_index().assign(donor=donor))
    output = (
        pd.concat(counts)
        .groupby(keys, as_index=False)
        .agg(read_count=("read_count", "sum"), donor_count=("donor", "size"), donors=("donor", ",".join))
    )
    write_tsv_atomic(output, output_path)


if __name__ == "__main__":
    app()
