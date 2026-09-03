# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2.0",
#   "pandas>=2.2",
#   "pyarrow>=18",
#   "typer>=0.15",
# ]
# ///
"""Count checkpoint-training PSMs and unique peptide backbones per modification."""

import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import typer

app = typer.Typer(add_completion=False, help=__doc__)


def _census_shard(
    task: tuple[Path, frozenset[str], dict[str, str]],
) -> tuple[Counter[str], dict[str, set[str]], int]:
    """Count target modifications in one Hugging Face Arrow stream."""
    shard, targets, merges = task
    psm_counts: Counter[str] = Counter()
    sequences_by_token: dict[str, set[str]] = defaultdict(set)
    rows = 0
    with pa.memory_map(str(shard), "r") as source:
        reader = pa.ipc.open_stream(source)
        sequence_index = reader.schema.get_field_index("sequence")
        mods_index = reader.schema.get_field_index("mods")
        if sequence_index < 0 or mods_index < 0:
            raise ValueError(f"{shard}: expected sequence and mods columns")
        for batch in reader:
            sequences = batch.column(sequence_index).to_pylist()
            mods = batch.column(mods_index).to_pylist()
            rows += batch.num_rows
            for sequence, mod_string in zip(sequences, mods, strict=True):
                if not mod_string:
                    continue
                tokens = {merges.get(token, token) for token in mod_string.split(";")}
                for token in tokens & targets:
                    psm_counts[token] += 1
                    sequences_by_token[token].add(sequence)
    return psm_counts, dict(sequences_by_token), rows


@app.command()
def census(  # noqa: PLR0913 - corpus, benchmark metadata, output and execution controls are independent
    training_dir: Path = typer.Argument(..., help="Exact checkpoint training split containing data-*.arrow"),
    manifest: Path = typer.Argument(..., help="PTM benchmark manifest.csv"),
    metadata: Path = typer.Argument(..., help="PTM benchmark metadata.json with canonical isobaric merges"),
    output: Path = typer.Argument(..., help="Output CSV"),
    min_psms: int = typer.Option(200, help="Match the PTM figure display floor"),
    workers: int = typer.Option(0, help="Parallel readers; zero uses SLURM_CPUS_PER_TASK or local CPU count"),
) -> None:
    """Count training rows and unique bare sequences containing each displayed modification."""
    if workers == 0:
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    if workers <= 0:
        raise ValueError("workers must be positive")

    frame = pd.read_csv(manifest)
    frame = frame[frame.built & (frame.psms_emitted >= min_psms)].copy()
    if frame.stratum.duplicated().any() or frame.modification.duplicated().any():
        raise ValueError("manifest must map one stratum to one canonical modification")
    targets = frozenset(frame.modification)
    build_metadata = json.loads(metadata.read_text())
    merges = {str(key): str(value) for key, value in build_metadata["isobaric_merges"].items()}
    shards = sorted(training_dir.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"no data-*.arrow shards in {training_dir}")

    psm_counts: Counter[str] = Counter()
    sequences_by_token: dict[str, set[str]] = defaultdict(set)
    rows_scanned = 0
    tasks = ((shard, targets, merges) for shard in shards)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for shard_counts, shard_sequences, shard_rows in executor.map(_census_shard, tasks, chunksize=1):
            psm_counts.update(shard_counts)
            rows_scanned += shard_rows
            for token, sequences in shard_sequences.items():
                sequences_by_token[token].update(sequences)

    frame["training_psms"] = frame.modification.map(psm_counts).fillna(0).astype(np.int64)
    frame["training_unique_sequences"] = (
        frame.modification.map({token: len(sequences) for token, sequences in sequences_by_token.items()})
        .fillna(0)
        .astype(np.int64)
    )
    frame["training_rows_scanned"] = rows_scanned
    frame["training_shards_scanned"] = len(shards)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame[
        [
            "stratum",
            "modification",
            "training_psms",
            "training_unique_sequences",
            "training_rows_scanned",
            "training_shards_scanned",
        ]
    ].to_csv(output, index=False)
    typer.echo(f"scanned {rows_scanned:,} rows across {len(shards):,} shards -> {output}")


if __name__ == "__main__":
    app()
