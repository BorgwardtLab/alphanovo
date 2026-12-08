"""Retain observed spectra from the final expanded training corpus."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import pyarrow as pa
import typer
from loguru import logger
from pyarrow import compute as pc
from pyarrow import ipc

from alphanovo.utils.arrow_splits import balanced_shard_sizes, write_arrow_stream, write_dataset_metadata
from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)

ORIGINAL_PROVENANCE = {
    "observed_noise_copy": -1,
    "observed_noise_same_peptide_donor_count": 0,
    "observed_noise_context_donor_count": 0,
    "peptdeep_backbone_status": "unchanged_original",
    "peptdeep_backbone_predicted_count": 0,
}


def observed_rows(table: pa.Table) -> pa.Table:
    """Select original spectra and validate their companion provenance.

    Parameters
    ----------
    table : pyarrow.Table
        Final expanded rows, including observed-noise and PeptDeep audit columns.

    Returns
    -------
    pyarrow.Table
        Unchanged original rows in their input order.
    """
    rows = table.filter(pc.equal(table["observed_noise_match_level"], "original"))
    for name, expected in ORIGINAL_PROVENANCE.items():
        consistent = pc.fill_null(pc.equal(rows[name], expected), fill_value=False)
        if rows.num_rows and not pc.all(consistent).as_py():
            raise ValueError(f"Original spectra have inconsistent provenance: {name}")
    return rows


def _batches(paths: list[Path]) -> Iterator[pa.Table]:
    for path in paths:
        with pa.memory_map(str(path), "r") as source:
            for batch in ipc.open_stream(source):
                yield pa.Table.from_batches([batch])


def prepare_observed_only(input_split: Path, output: Path, num_shards: int = 2048) -> dict:
    """Write balanced observed-only shards while preserving every retained field.

    Parameters
    ----------
    input_split : pathlib.Path
        Final merged training split containing Arrow stream shards.
    output : pathlib.Path
        Fresh dataset root, with a ``train`` split created beneath it.
    num_shards : int, default=2048
        Number of balanced output shards.

    Returns
    -------
    dict
        Source paths, row counts and output shard sizes saved in the manifest.
    """
    paths = sorted(input_split.glob("data-*.arrow"))
    if not paths:
        raise FileNotFoundError(f"No Arrow shards in {input_split}")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    configure_logging(output / "prepare.log")
    source_rows = 0
    retained_rows = 0
    provenance_columns = ["observed_noise_match_level", *ORIGINAL_PROVENANCE]
    for table in _batches(paths):
        source_rows += table.num_rows
        retained_rows += observed_rows(table.select(provenance_columns)).num_rows
    sizes = balanced_shard_sizes(retained_rows, num_shards)
    logger.info("Retaining {:,} of {:,} rows in {} shards", retained_rows, source_rows, num_shards)

    train = output / "train"
    train.mkdir()
    parts = []
    pending_rows = 0
    shard = 0
    for table in _batches(paths):
        retained = table.filter(pc.equal(table["observed_noise_match_level"], "original"))
        offset = 0
        while offset < retained.num_rows:
            count = min(sizes[shard] - pending_rows, retained.num_rows - offset)
            parts.append(retained.slice(offset, count))
            pending_rows += count
            offset += count
            if pending_rows == sizes[shard]:
                write_arrow_stream(train / f"data-{shard:05d}-of-{num_shards:05d}.arrow", pa.concat_tables(parts))
                shard += 1
                parts = []
                pending_rows = 0
                if shard % 128 == 0 or shard == num_shards:
                    logger.info("Wrote {}/{} observed-only shards", shard, num_shards)
    if shard != num_shards or pending_rows:
        raise RuntimeError("Observed-only row counts changed between counting and writing.")
    write_dataset_metadata(output, {"train": retained_rows})
    manifest = {
        "input_split": str(input_split.resolve()),
        "files": [str(path.resolve()) for path in paths],
        "source_rows": source_rows,
        "retained_rows": retained_rows,
        "selection": {"observed_noise_match_level": "original"},
        "companion_provenance": ORIGINAL_PROVENANCE,
        "shard_sizes": sizes,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


@app.command()
def main(
    input_split: Annotated[Path, typer.Option("--input", help="Final merged training split.")],
    output: Annotated[Path, typer.Option(help="Fresh observed-only dataset root.")] = Path(
        "logs/ablations/baseline1009357/observed_only"
    ),
    num_shards: Annotated[int, typer.Option(min=1)] = 2048,
) -> None:
    """Prepare the bootstrap-none intervention from final training shards."""
    prepare_observed_only(input_split, output, num_shards)


if __name__ == "__main__":
    app()
