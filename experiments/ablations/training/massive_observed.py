"""Expose the MassIVE-KB acquisition precursor m/z under the loader's observed-precursor column.

MassIVE-KB stores the selected-ion m/z reported by the acquisition (ProteoWizard
conversion) as ``precursor_mz``; it is not derived from the search engine. The
training loader reads ``precursor_mz_observed``, so this copies the value into that
column and rewrites the training shards unchanged otherwise. The value sits on the
monoisotopic peak for every PSM, unlike MetaPTCM's isolation-centre-like values, so
it matches ``precursor_input=observed`` only approximately.
"""

import json
from pathlib import Path
from typing import Annotated

import pyarrow as pa
import typer
from loguru import logger
from pyarrow import ipc

from alphanovo.utils.arrow_splits import write_arrow_stream, write_dataset_metadata
from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)


def with_observed_precursor(table: pa.Table) -> pa.Table:
    """Return ``table`` with ``precursor_mz_observed`` copied from ``precursor_mz``."""
    if "precursor_mz_observed" in table.column_names:
        raise ValueError("Input already holds precursor_mz_observed; refusing to overwrite it.")
    return table.append_column("precursor_mz_observed", table["precursor_mz"])


def prepare_massive_observed(input_split: Path, output: Path) -> dict:
    """Write every training shard of ``input_split`` with the observed-precursor column."""
    shards = sorted(input_split.glob("*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards in {input_split}")
    if output.exists():
        raise FileExistsError(f"Output dataset root already exists: {output}")
    train = output / "train"
    train.mkdir(parents=True)
    rows = 0
    for index, shard in enumerate(shards, start=1):
        with pa.memory_map(str(shard)) as source:
            table = with_observed_precursor(ipc.open_stream(source).read_all())
        write_arrow_stream(train / shard.name, table)
        rows += table.num_rows
        if index % 128 == 0 or index == len(shards):
            logger.info("Wrote {}/{} MassIVE shards", index, len(shards))
    write_dataset_metadata(output, {"train": rows})
    manifest = {"input_split": str(input_split.resolve()), "shards": len(shards), "rows": rows}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


@app.command()
def main(
    input_split: Annotated[Path, typer.Option("--input", help="Verified de-leaked MassIVE-KB training split.")],
    output: Annotated[Path, typer.Option(help="Fresh dataset root.")],
) -> None:
    """Prepare the MassIVE-KB training split for the observed precursor input."""
    configure_logging()
    prepare_massive_observed(input_split, output)


if __name__ == "__main__":
    app()
