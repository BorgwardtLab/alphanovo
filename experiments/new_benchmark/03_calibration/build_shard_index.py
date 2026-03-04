#!/usr/bin/env python3
"""Build a shard→project index for the HF dirty Arrow dataset.

Scans only the ``metadata_project_name`` column from each of the 628 Arrow
shards and writes a JSON mapping ``{project_name: [shard_indices]}`` so that
downstream per-project workers can read only the shards they need.

Usage
-----
::

    uv run python experiments/new_benchmark/03_calibration/build_shard_index.py \
        --output experiments/new_benchmark/03_calibration/shard_index.json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Annotated

import pyarrow as pa
import pyarrow.ipc as ipc
import typer
from loguru import logger

app = typer.Typer()

HF_DIRTY_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training/hf_dirty/precursor")


def _scan_shard(shard_path: Path) -> set[str]:
    """Extract unique project names from a single Arrow shard.

    Parameters
    ----------
    shard_path : Path
        Path to the Arrow IPC streaming file.

    Returns
    -------
    set[str]
        Unique project names in this shard.
    """
    with open(shard_path, "rb") as f:
        reader = ipc.open_stream(f)
        projects: set[str] = set()
        for batch in reader:
            col = batch.column("metadata_project_name")
            projects.update(col.to_pylist())
        return projects


@app.command()
def build(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output JSON file path"),
    ] = Path("experiments/new_benchmark/03_calibration/shard_index.json"),
) -> None:
    """Scan all Arrow shards and build the project→shard index."""
    shard_files = sorted(HF_DIRTY_DIR.glob("*.arrow"))
    if not shard_files:
        logger.error(f"No .arrow files found in {HF_DIRTY_DIR}")
        raise typer.Exit(1)

    logger.info(f"Scanning {len(shard_files)} shards in {HF_DIRTY_DIR}")

    index: dict[str, list[int]] = defaultdict(list)

    for i, shard_path in enumerate(shard_files):
        if i % 50 == 0:
            logger.info(f"  Scanning shard {i}/{len(shard_files)}...")
        try:
            projects = _scan_shard(shard_path)
            for project in projects:
                index[project].append(i)
        except (pa.ArrowInvalid, OSError) as e:
            logger.warning(f"  Failed to read shard {i} ({shard_path.name}): {e}")

    for project in index:
        index[project] = sorted(index[project])

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(dict(sorted(index.items())), f, indent=2)

    logger.info(f"Index written to {output}")
    logger.info(f"  {len(index)} projects across {len(shard_files)} shards")
    for project, shards in sorted(index.items()):
        logger.info(f"  {project}: {len(shards)} shards")


if __name__ == "__main__":
    app()
