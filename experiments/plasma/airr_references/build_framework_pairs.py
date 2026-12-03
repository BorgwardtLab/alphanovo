"""Build a cohort table of framework amino-acid sequence pairs that flank each CDR in AIRR records."""

from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow.parquet as pq
import typer

from alphanovo.utils.io import write_tsv_atomic
from experiments.plasma.imgt import AIRR_REGION_COLUMNS, PAIR_COLUMNS
from experiments.plasma.provenance.airr_inputs import DONORS
from experiments.plasma.provenance.provenance_common import load_config

app = typer.Typer(add_completion=False)

REQUIRED_COLUMNS = ("sequence", "locus", *AIRR_REGION_COLUMNS)
CDR_FLANKS = (
    ("CDR1", "FR1", "fwr1_aa", "FR2", "fwr2_aa"),
    ("CDR2", "FR2", "fwr2_aa", "FR3", "fwr3_aa"),
    ("CDR3", "FR3", "fwr3_aa", "FR4", "fwr4_aa"),
)
BATCH_ROWS = 250_000
_GAP_TRANSLATION = str.maketrans("", "", ".-")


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


def run(config: dict) -> None:
    """Extract pairs of framework sequences flanking each CDR in the same aligned AIRR read.

    Parameters
    ----------
    config : dict
        Resolved plasma configuration with the ``bcr.fasta.sequence_alignment_aa`` record tables and
        the ``workflow.framework_pairs`` output.
    """
    records_dir = Path(config["bcr"]["fasta"]["sequence_alignment_aa"])
    output_path = Path(config["workflow"]["framework_pairs"])
    counts = []
    keys = list(PAIR_COLUMNS[:6])
    for donor in DONORS:
        parquet = pq.ParquetFile(records_dir / f"{donor}.ig.records.parquet")
        chunks = [
            _flanks(batch.to_pandas())
            for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=list(REQUIRED_COLUMNS))
        ]
        if chunks:
            counts.append(pd.concat(chunks).groupby(keys).read_count.sum().reset_index().assign(donor=donor))
    output = (
        pd.concat(counts)
        .groupby(keys, as_index=False)
        .agg(read_count=("read_count", "sum"), donor_count=("donor", "size"), donors=("donor", ",".join))
    )
    write_tsv_atomic(output, output_path)


@app.command()
def main(config_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Build the framework pairs from a plasma configuration file."""
    run(load_config(config_path))


if __name__ == "__main__":
    app()
