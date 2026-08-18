"""Sample non-tryptic rows for loss-aware dropout calibration.

Predicted backbones are too complete: the intensity model emits a value for every fragment
channel at every position, while a real spectrum shows only some of them. The dropout table
holds the share of predicted ions that were really measured, per channel and intensity bin, and
fitting it needs real peaks beside the predictions. So rows come from a train split, each tagged
with the shard and row index that find its peaks and with the project, partition and raw file
that select its context vector. Only non-tryptic peptides are sampled, because theirs are the
only backbones that get replaced.

Usage
-----
uv run python scripts/preprocessing/sample_calibration_rows.py \
    --train-dir /dais/.../v0.8.3/train \
    --output-dir /dais/u/mleb/alphanovo/analysis/v083_dropout_inputs \
    --samples 20000
"""

import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger
from pyarrow import ipc

from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)

STRATUM = "nontryptic_nonKR"

_PRECURSOR_FIELDS = (
    "sequence",
    "mods",
    "mod_sites",
    "charge",
    "nAA",
    "metadata_project_name",
    "metadata_partition_name",
    "metadata_raw_name",
)


def _sample_shard(args: tuple[Path, int, int]) -> pd.DataFrame:
    """Return up to ``per_shard`` non-tryptic rows from one train shard."""
    path, per_shard, seed = args
    with path.open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    if table.num_rows == 0:
        return pd.DataFrame()
    sequences = table.column("sequence").to_pylist()
    nontryptic = np.flatnonzero([bool(s) and s[-1] not in "KR" for s in sequences])
    if nontryptic.size == 0:
        return pd.DataFrame()
    shard_seed = int.from_bytes(hashlib.blake2b(path.name.encode(), digest_size=8).digest(), "little")
    rng = np.random.default_rng([seed, shard_seed])
    chosen = rng.choice(nontryptic, size=min(per_shard, nontryptic.size), replace=False)
    frame = table.select(list(_PRECURSOR_FIELDS)).take(chosen).to_pandas()
    frame["row_id"] = [f"{path.name}:{int(i)}" for i in chosen]
    return frame


@app.command()
def main(
    train_dir: Annotated[Path, typer.Option(help="Materialised train split with peak lists.")],
    output_dir: Annotated[Path, typer.Option(help="Directory to write calibration inputs into.")],
    samples: Annotated[int, typer.Option(min=1, help="Target number of sampled non-tryptic rows.")] = 20000,
    workers: Annotated[int, typer.Option(min=1, help="Parallel shard readers.")] = 16,
    seed: Annotated[int, typer.Option(min=0, help="Sampling seed.")] = 42,
) -> None:
    """Write sampled_rows.json and sampled_precursors.parquet for dropout calibration."""
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "sample_calibration_rows.log")

    shards = sorted(train_dir.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards in {train_dir}")
    per_shard = max(1, -(-samples // len(shards)))
    logger.info("Sampling ~{} non-tryptic rows per shard across {} shards", per_shard, len(shards))

    tasks = [(p, per_shard, seed) for p in shards]
    with multiprocessing.Pool(min(workers, len(tasks))) as pool:
        frames = [frame for frame in pool.map(_sample_shard, tasks) if not frame.empty]
    if not frames:
        raise ValueError("No non-tryptic rows were available for calibration sampling.")
    sampled = pd.concat(frames, ignore_index=True)
    if len(sampled) > samples:
        sampled = sampled.sample(n=samples, random_state=seed).reset_index(drop=True)
    logger.info("Sampled {:,} non-tryptic rows", len(sampled))

    # The prediction path builds its context key from project/partition/raw_name, which must
    # carry the same values (and order) TTO used for metadata_* or every lookup misses.
    precursor_df = sampled.rename(
        columns={
            "metadata_project_name": "project",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "raw_name",
        }
    )
    precursor_df = precursor_df[
        ["row_id", "sequence", "mods", "mod_sites", "charge", "nAA", "project", "partition", "raw_name"]
    ]
    precursor_df.to_parquet(output_dir / "sampled_precursors.parquet", index=False)

    rows = [{"row_id": rid, "stratum": STRATUM} for rid in precursor_df["row_id"]]
    (output_dir / "sampled_rows.json").write_text(json.dumps(rows))
    logger.info("Wrote {} and {}", output_dir / "sampled_rows.json", output_dir / "sampled_precursors.parquet")


if __name__ == "__main__":
    app()
