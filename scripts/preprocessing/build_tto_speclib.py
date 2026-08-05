"""Build a small annotated speclib for peptdeep_kontext test-time optimisation (TTO).

TTO learns one context embedding per context indicator — here the
(project, partition, raw file) triple — by gradient descent against observed RT and MS2
targets. It needs far fewer annotated spectra than training does, so this samples a fixed
number of precursors per raw file rather than exporting the whole corpus.

The merged speclib keeps MS2 targets in the *dense* ``fragment_intensity`` table indexed by
``frag_start_idx`` / ``frag_stop_idx`` (one row per backbone position, one column per charged
fragment type), which is exactly the layout ``SpecLibBase`` expects. Rows are gathered by
streaming that table in order, so memory stays bounded regardless of corpus size.

Usage
-----
uv run python scripts/preprocessing/build_tto_speclib.py \
    --input-root /dais/fs/scratch/mleb/alphanovo/metaptcm/merged \
    --output /dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3/tto_lib.hdf \
    --samples-per-raw 100
"""

import multiprocessing
import sys
from pathlib import Path
from typing import Annotated

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import typer
from alphabase.spectral_library.base import SpecLibBase
from loguru import logger
from pyarrow import ipc

from alphanovo.utils.fragment_reader import FragmentReader, ShardIndexEntry, build_fragment_index
from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)

INDICATOR_COLUMNS = ("metadata_project_name", "metadata_partition_name", "metadata_raw_name")

PRECURSOR_COLUMNS = (
    "sequence",
    "mods",
    "mod_sites",
    "charge",
    "nAA",
    "rt",
    "rt_norm",
    "nce",
    "precursor_mz",
    "activation",
    *INDICATOR_COLUMNS,
)


def _sample_per_context(frame: pd.DataFrame, samples_per_raw: int, seed: int) -> pd.DataFrame:
    """Randomly sample up to a fixed number of rows per context."""
    return (
        frame.sample(frac=1, random_state=seed)
        .groupby(list(INDICATOR_COLUMNS), observed=True, sort=False)
        .head(samples_per_raw)
    )


def _sample_shard(args: tuple[Path, int, int]) -> pd.DataFrame:
    """Return up to ``samples_per_raw`` rows per indicator group from one precursor shard."""
    path, samples_per_raw, seed = args
    with path.open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    if table.num_rows == 0:
        return pd.DataFrame()
    keep = [*PRECURSOR_COLUMNS, "frag_start_idx", "frag_stop_idx"]
    frame = table.select([c for c in keep if c in table.schema.names]).to_pandas()
    return _sample_per_context(frame, samples_per_raw, seed)


def _gather_dense(
    frame: pd.DataFrame,
    index: list[ShardIndexEntry],
    columns: list[str],
) -> np.ndarray:
    """Read dense fragment ranges and stack them in frame order."""
    if frame.empty:
        return np.empty((0, len(columns)), dtype=np.float32)
    starts = frame["frag_start_idx"].to_numpy(dtype=np.int64)
    stops = frame["frag_stop_idx"].to_numpy(dtype=np.int64)
    lengths = stops - starts
    if np.any(lengths <= 0):
        raise RuntimeError("Dense fragment ranges must be non-empty.")

    reader = FragmentReader(index)
    first = reader.take(int(starts[0]), int(stops[0]), columns)
    gathered = np.empty((int(lengths.sum()), len(columns)), dtype=np.result_type(*first.values()))
    offset = 0
    for row, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        values = first if row == 0 else reader.take(int(start), int(stop), columns)
        length = int(stop - start)
        for column_index, column in enumerate(columns):
            gathered[offset : offset + length, column_index] = values[column]
        offset += length
    return gathered


@app.command()
def main(  # noqa: PLR0913
    input_root: Annotated[Path, typer.Option(help="Merged speclib root.")],
    output: Annotated[Path, typer.Option(help="Destination .hdf speclib.")],
    samples_per_raw: Annotated[int, typer.Option(min=1, help="Precursors sampled per raw file.")] = 100,
    workers: Annotated[int, typer.Option(min=1, help="Parallel shard readers.")] = 16,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 42,
    index_cache: Annotated[Path | None, typer.Option(help="Fragment index cache path.")] = None,
) -> None:
    """Sample an annotated speclib for TTO and write it as an alphabase HDF."""
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output.with_suffix(".log"))

    precursor_paths = sorted((input_root / "precursor").glob("data-*.arrow"))
    if not precursor_paths:
        raise FileNotFoundError(f"No precursor shards in {input_root / 'precursor'}")
    logger.info("Sampling {} precursors per raw file across {} shards", samples_per_raw, len(precursor_paths))

    tasks = [(p, samples_per_raw, seed) for p in precursor_paths]
    with multiprocessing.Pool(min(workers, len(tasks))) as pool:
        frames = [frame for frame in pool.map(_sample_shard, tasks) if not frame.empty]
    if not frames:
        raise ValueError("No precursor rows were available for TTO sampling.")
    sampled = pd.concat(frames, ignore_index=True)
    logger.info("Pre-merge sample: {:,} rows", len(sampled))

    # A raw file can span shards, so trim to the per-group cap once more after merging.
    sampled = _sample_per_context(sampled, samples_per_raw, seed).reset_index(drop=True)
    n_groups = sampled.groupby(list(INDICATOR_COLUMNS), observed=True).ngroups
    logger.info("Sampled {:,} precursors across {:,} context groups", len(sampled), n_groups)

    sampled = sampled.sort_values("frag_start_idx").reset_index(drop=True)

    cache = index_cache or output.with_name(f"{output.stem}_dense_index.json")
    intensity_index = build_fragment_index(input_root / "fragment_intensity", cache, workers=workers)
    with intensity_index[0].path.open("rb") as handle:
        frag_columns = list(ipc.open_stream(handle).schema.names)
    logger.info("Dense fragment columns: {}", frag_columns)

    intensities = _gather_dense(sampled, intensity_index, frag_columns)
    logger.info("Gathered dense intensity rows: {:,}", len(intensities))

    # SpecLibBase.load_hdf recovers charged_frag_types from fragment_mz_df; without it the
    # intensity columns come back empty and the TTO library loader finds nothing to train on.
    # The observed m/z table is used rather than recomputing theoretical values, which would
    # fail on the ~2% of modifications outside the vocabulary.
    mz_index = build_fragment_index(
        input_root / "fragment_mz", output.with_name(f"{output.stem}_mz_index.json"), workers=workers
    )
    if mz_index[-1].stop != intensity_index[-1].stop:
        raise RuntimeError(
            f"fragment_mz has {mz_index[-1].stop:,} rows but fragment_intensity has "
            f"{intensity_index[-1].stop:,}; they must share frag_start_idx."
        )
    fragment_mzs = _gather_dense(sampled, mz_index, frag_columns)
    logger.info("Gathered dense m/z rows: {:,}", len(fragment_mzs))

    lengths = (sampled["frag_stop_idx"] - sampled["frag_start_idx"]).to_numpy(dtype=np.int64)
    new_starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    precursor_df = sampled[[c for c in PRECURSOR_COLUMNS if c in sampled.columns]].copy()
    precursor_df["frag_start_idx"] = new_starts
    precursor_df["frag_stop_idx"] = new_starts + lengths

    lib = SpecLibBase(charged_frag_types=frag_columns)
    lib._precursor_df = precursor_df
    lib._fragment_intensity_df = pd.DataFrame(intensities, columns=frag_columns)
    lib._fragment_mz_df = pd.DataFrame(fragment_mzs, columns=frag_columns)
    lib.save_hdf(str(output))
    logger.info("Wrote {} ({:,} precursors, {:,} fragment rows)", output, len(precursor_df), len(intensities))


if __name__ == "__main__":
    app()
