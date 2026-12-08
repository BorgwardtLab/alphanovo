"""Link a seeded random subset of training shards for the data-scaling ablations."""

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pyarrow as pa
import typer
from loguru import logger
from pyarrow import ipc

from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)


def shard_rows(path: Path) -> int:
    """Count the rows of one Arrow stream shard without reading its column buffers."""
    with pa.memory_map(str(path)) as source:
        return sum(batch.num_rows for batch in ipc.open_stream(source))


def link_shard_subset(input_split: Path, output: Path, shard_count: int, seed: int) -> dict:
    """Link ``shard_count`` randomly chosen shards of ``input_split`` into a fresh dataset root.

    The links keep the source shards unchanged. ``dataset_info.json`` records the
    subset's exact row count, which the streaming training schedule reads.
    """
    shards = sorted(input_split.glob("*.arrow"))
    if shard_count > len(shards):
        raise ValueError(f"Requested {shard_count} shards, but {input_split} holds {len(shards)}.")
    if output.exists():
        raise FileExistsError(f"Output dataset root already exists: {output}")
    chosen = np.random.default_rng(seed).choice(len(shards), size=shard_count, replace=False)
    selected = [shards[index] for index in sorted(chosen)]
    train = output / "train"
    train.mkdir(parents=True)
    rows = 0
    for index, shard in enumerate(selected):
        (train / f"data-{index:05d}-of-{shard_count:05d}.arrow").symlink_to(shard.resolve())
        rows += shard_rows(shard)
    splits = {"train": {"name": "train", "num_examples": rows}}
    (output / "dataset_info.json").write_text(json.dumps({"splits": splits}) + "\n")
    (output / "dataset_dict.json").write_text(json.dumps({"splits": ["train"]}) + "\n")
    manifest = {
        "input_split": str(input_split.resolve()),
        "seed": seed,
        "source_shards": len(shards),
        "files": [str(shard.resolve()) for shard in selected],
        "rows": rows,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("Linked {}/{} shards with {} rows into {}", shard_count, len(shards), rows, output)
    return manifest


@app.command()
def main(
    input_split: Annotated[Path, typer.Option("--input", help="Final merged training split.")],
    output: Annotated[Path, typer.Option(help="Fresh dataset root for the subset.")],
    shard_count: Annotated[int, typer.Option(min=1, help="Number of shards to keep.")],
    seed: Annotated[int, typer.Option(help="Seed of the shard selection.")] = 3407,
) -> None:
    """Prepare one data-scaling training split."""
    configure_logging()
    link_shard_subset(input_split, output, shard_count, seed)


if __name__ == "__main__":
    app()
