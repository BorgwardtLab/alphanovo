"""Remove validation rows whose peptide also occurs in training Arrow splits.

The run-level holdout splits train from validation by raw file, so the same peptide can
legitimately appear on both sides. This pass enforces peptide-level separation: any validation
row whose normalized bare sequence appears in any supplied training split is dropped.

Peptide identity ignores modifications, case, surrounding whitespace, and I/L substitutions.
Isoleucine and leucine are indistinguishable by mass spectrometry and are treated equivalently
by the evaluation metrics and targeted-holdout pipeline.

The validation set is smaller than the training set, so it is the set held in memory. Training shards are streamed
past it: each is memory mapped, only the sequence column is read, and whole batches are tested
at once. Memory therefore scales with the validation set, not the training corpus.

The output is a materialized Hugging Face dataset root. Without ``--by-species`` it contains a
``validation`` split; with it, each recognized species is a split. Evaluation ``spec_idx``
values are made globally unique, and their source values are preserved as ``source_spec_idx``.

Usage
-----
uv run python scripts/preprocessing/filter_validation_arrow.py \
    --train-dir /dais/.../v0.8.3/_build/capped20/train \
    --validation-dir /dais/.../v0.8.3/_build/gathered/validation \
    --output-dir /dais/.../v0.8.3/validation_zero_overlap
"""

import json
import multiprocessing
from pathlib import Path
from typing import Annotated

import pyarrow as pa
import pyarrow.compute as pc
import typer
from loguru import logger
from pyarrow import ipc

from alphanovo.utils.arrow_splits import prepare_output, write_dataset_metadata
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence

app = typer.Typer(add_completion=False)

SEQUENCE_COLUMN = "sequence"
PARTITION_COLUMN = "metadata_partition_name"
SPEC_IDX_COLUMN = "spec_idx"
SOURCE_SPEC_IDX_COLUMN = "source_spec_idx"
SPECIES = (
    "Chromera_Velia",
    "Monodelphis_domestica",
    "N_crassa",
    "Oryzias_latipes",
    "Phaeodactylum_tricornutum",
)
_VALUE_SET: pa.Array | None = None


def species_of(partition_name: str) -> str:
    """Return the supported species encoded in a partition name.

    Parameters
    ----------
    partition_name : str
        Value of ``metadata_partition_name``. Spaces and underscores are treated
        equivalently and matching is case-insensitive.

    Returns
    -------
    str
        Canonical species name from ``SPECIES``.

    Raises
    ------
    ValueError
        If the partition does not contain a supported species name.
    """
    if not partition_name:
        raise ValueError("metadata_partition_name is empty; cannot determine its species.")
    normalized = partition_name.replace(" ", "_").lower()
    for candidate in SPECIES:
        if candidate.lower() in normalized:
            return candidate
    expected = ", ".join(SPECIES)
    raise ValueError(f"Could not determine species from partition {partition_name!r}; expected one of: {expected}.")


def _normalize_arrow_sequences(column: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    column = column.cast(pa.large_string())
    column = pc.utf8_trim_whitespace(column)
    column = pc.utf8_upper(column)
    return pc.replace_substring(column, pattern="L", replacement="I")


def _sequence_set(column: pa.ChunkedArray) -> set[str]:
    values = column.to_pylist()
    if any(value is None for value in values):
        raise ValueError(f"{SEQUENCE_COLUMN} contains null values.")
    return {normalize_peptide_sequence(value) for value in values}


def _init_worker(values: list[str]) -> None:
    global _VALUE_SET  # noqa: PLW0603  # per-worker lookup for the Arrow membership kernel
    _VALUE_SET = pa.array(values, type=pa.large_string())


def _matches_in_shard(path: Path) -> set[str]:
    """Return normalized candidate sequences occurring in one training shard."""
    if _VALUE_SET is None:
        raise RuntimeError("Training scan worker was not initialized.")
    found: set[str] = set()
    with pa.memory_map(str(path), "rb") as source:
        reader = ipc.open_stream(source)
        index = reader.schema.get_field_index(SEQUENCE_COLUMN)
        if index < 0:
            raise KeyError(f"{path} has no {SEQUENCE_COLUMN!r} column.")
        for batch in reader:
            column = _normalize_arrow_sequences(batch.column(index))
            mask = pc.is_in(column, value_set=_VALUE_SET)
            found.update(pc.unique(pc.filter(column, mask)).to_pylist())
    return found


def leaked_sequences(directory: Path, values: list[str], *, workers: int) -> set[str]:
    """Return candidate sequences occurring in a training Arrow split.

    Parameters
    ----------
    directory : Path
        Training split directory holding ``data-*.arrow`` shards.
    values : list[str]
        Normalized candidate sequences.
    workers : int
        Maximum number of parallel shard readers.

    Returns
    -------
    set[str]
        Members of ``values`` present in the split.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    paths = sorted(directory.glob("data-*.arrow"))
    if not paths:
        raise FileNotFoundError(f"No Arrow shards in {directory}")
    logger.info("Scanning {} shards in {} for {:,} candidate sequences", len(paths), directory, len(values))

    leaked: set[str] = set()
    process_count = min(workers, len(paths))
    if process_count == 1:
        _init_worker(values)
        results = map(_matches_in_shard, paths)
    else:
        pool = multiprocessing.Pool(process_count, initializer=_init_worker, initargs=(values,))
        results = pool.imap_unordered(_matches_in_shard, paths, chunksize=4)

    try:
        for done, hits in enumerate(results, 1):
            leaked.update(hits)
            if done % 512 == 0 or done == len(paths):
                logger.info("  {}: {}/{} shards, {:,} leaked so far", directory.name, done, len(paths), len(leaked))
    finally:
        if process_count > 1:
            pool.close()
            pool.join()
    return leaked


def _read_validation(validation_dir: Path) -> pa.Table:
    """Concatenate every Arrow shard of a validation split."""
    paths = sorted(validation_dir.glob("data-*.arrow"))
    if not paths:
        raise FileNotFoundError(f"No Arrow shards in {validation_dir}")
    tables = []
    for path in paths:
        with pa.memory_map(str(path), "rb") as source:
            tables.append(ipc.open_stream(source).read_all())
    return pa.concat_tables(tables)


def _assign_unique_spec_idx(table: pa.Table) -> pa.Table:
    """Assign globally unique evaluation IDs while preserving source IDs."""
    if SPEC_IDX_COLUMN not in table.column_names:
        raise KeyError(f"Validation data has no {SPEC_IDX_COLUMN!r} column.")
    if SOURCE_SPEC_IDX_COLUMN in table.column_names:
        raise ValueError(f"Validation data already has a {SOURCE_SPEC_IDX_COLUMN!r} column.")
    index = table.schema.get_field_index(SPEC_IDX_COLUMN)
    field = table.schema.field(index)
    if not pa.types.is_integer(field.type):
        raise TypeError(f"{SPEC_IDX_COLUMN} must have an integer Arrow type, found {field.type}.")
    source_spec_idx = table.column(index)
    unique_spec_idx = pa.array(range(table.num_rows), type=pa.int64())
    table = table.set_column(index, SPEC_IDX_COLUMN, unique_spec_idx)
    return table.append_column(SOURCE_SPEC_IDX_COLUMN, source_spec_idx)


def _output_shards(output_dir: Path) -> list[Path]:
    return sorted([*output_dir.glob("*.arrow"), *output_dir.glob("*/*.arrow")])


def _prepare_output(output_dir: Path, split_names: tuple[str, ...], *, overwrite: bool) -> None:
    existing = _output_shards(output_dir)
    if existing and not overwrite:
        raise FileExistsError(f"Arrow shards already exist under {output_dir}; use --overwrite.")

    old_split_names = {path.parent.name for path in existing if path.parent != output_dir}
    prepare_output(output_dir, tuple(sorted(old_split_names | set(split_names))), overwrite=overwrite)
    for path in output_dir.glob("*.arrow"):
        path.unlink()
    for split_name in old_split_names | set(split_names):
        split_dir = output_dir / split_name
        for metadata_name in ("dataset_info.json", "dataset_dict.json"):
            (split_dir / metadata_name).unlink(missing_ok=True)


def _write_split(output_dir: Path, split_name: str, table: pa.Table) -> None:
    path = output_dir / split_name / "data-00000-of-00001.arrow"
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _find_training_leaks(
    train_dirs: list[Path], validation_sequences: set[str], *, workers: int
) -> dict[str, set[str]]:
    candidates = sorted(validation_sequences)
    per_train = {str(directory): leaked_sequences(directory, candidates, workers=workers) for directory in train_dirs}
    for name, leaked in per_train.items():
        logger.info("{} leaks {:,} of {:,} validation sequences", name, len(leaked), len(validation_sequences))
    return per_train


def _load_extra_sequences(path: Path | None, validation_sequences: set[str]) -> tuple[set[str], set[str]]:
    if path is None:
        return set(), set()
    all_sequences = {normalize_peptide_sequence(line) for line in path.read_text().splitlines() if line.strip()}
    in_validation = all_sequences & validation_sequences
    logger.info(
        "Adding {:,} of {:,} sequences from {} that occur in validation",
        len(in_validation),
        len(all_sequences),
        path,
    )
    return all_sequences, in_validation


def _partition_table(table: pa.Table, *, by_species: bool) -> dict[str, pa.Table]:
    if not by_species:
        return {"validation": table}
    partition_values = table.column(PARTITION_COLUMN).to_pylist()
    species_values = pa.array([species_of(partition) for partition in partition_values])
    return {name: table.filter(pc.equal(species_values, name)) for name in sorted(set(species_values.to_pylist()))}


def _filter_source_splits(
    source_splits: dict[str, pa.Table],
    leak_set: set[str],
    per_train: dict[str, set[str]],
) -> tuple[dict[str, pa.Table], dict[str, dict[str, object]]]:
    leak_array = pa.array(sorted(leak_set), type=pa.large_string())
    per_train_arrays = {key: pa.array(sorted(leaked), type=pa.large_string()) for key, leaked in per_train.items()}
    clean_splits: dict[str, pa.Table] = {}
    summaries: dict[str, dict[str, object]] = {}
    for name, subset in source_splits.items():
        subset_sequences = _normalize_arrow_sequences(subset.column(SEQUENCE_COLUMN))
        clean = subset.filter(pc.invert(pc.is_in(subset_sequences, value_set=leak_array)))
        dropped = subset.num_rows - clean.num_rows
        per_train_percent = {}
        for key, value_set in per_train_arrays.items():
            hits = pc.sum(pc.is_in(subset_sequences, value_set=value_set)).as_py() or 0
            per_train_percent[key] = round(100.0 * hits / subset.num_rows, 3) if subset.num_rows else 0.0
        summaries[name] = {
            "rows_before": subset.num_rows,
            "rows_after": clean.num_rows,
            "rows_dropped": dropped,
            "dropped_percent": round(100.0 * dropped / subset.num_rows, 3) if subset.num_rows else 0.0,
            "dropped_percent_per_train": per_train_percent,
        }
        residual = _sequence_set(clean.column(SEQUENCE_COLUMN)) & leak_set
        if residual:
            raise RuntimeError(f"{len(residual)} normalized sequences survived de-leaking in {name}.")
        clean_splits[name] = clean
        logger.info(
            "{}: {:,} -> {:,} rows ({:,} dropped, {:.2f}%)",
            name,
            subset.num_rows,
            clean.num_rows,
            dropped,
            summaries[name]["dropped_percent"],
        )
    return clean_splits, summaries


def _write_dataset(output_dir: Path, clean_splits: dict[str, pa.Table], *, overwrite: bool) -> None:
    _prepare_output(output_dir, tuple(clean_splits), overwrite=overwrite)
    for name, clean in clean_splits.items():
        _write_split(output_dir, name, clean)
    write_dataset_metadata(output_dir, {name: clean.num_rows for name, clean in clean_splits.items()})


def filter_validation_arrow(  # noqa: PLR0913
    train_dirs: list[Path],
    validation_dir: Path,
    output_dir: Path,
    *,
    workers: int = 16,
    by_species: bool = False,
    extra_sequences: Path | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    """Filter an Arrow validation split against one or more training splits.

    Parameters
    ----------
    train_dirs : list[Path]
        Training splits defining peptide leakage. A match in any split removes a
        validation row.
    validation_dir : Path
        Validation split to filter.
    output_dir : Path
        Destination Hugging Face dataset root.
    workers : int
        Maximum parallel readers per training split.
    by_species : bool
        Write one split per recognized species instead of a ``validation`` split.
    extra_sequences : Path | None
        Optional newline-separated sequences to exclude in addition to training matches.
    overwrite : bool
        Replace existing Arrow shards under ``output_dir``.

    Returns
    -------
    dict[str, object]
        Filtering summary also written to ``filter_summary.json``.
    """
    if not train_dirs:
        raise ValueError("At least one training split is required.")
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    if _output_shards(output_dir) and not overwrite:
        raise FileExistsError(f"Arrow shards already exist under {output_dir}; use --overwrite.")

    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "filter_validation_arrow.log")

    table = _assign_unique_spec_idx(_read_validation(validation_dir))
    validation_sequences_raw = set(table.column(SEQUENCE_COLUMN).to_pylist())
    validation_sequences = _sequence_set(table.column(SEQUENCE_COLUMN))
    logger.info(
        "Validation {:,} rows, {:,} raw sequences, {:,} normalized sequences",
        table.num_rows,
        len(validation_sequences_raw),
        len(validation_sequences),
    )

    per_train = _find_training_leaks(train_dirs, validation_sequences, workers=workers)
    leak_set: set[str] = set().union(*per_train.values())
    extra_all, extra_in_validation = _load_extra_sequences(extra_sequences, validation_sequences)
    leak_set |= extra_in_validation
    logger.info("Union leak set: {:,} normalized validation sequences", len(leak_set))

    clean_splits, split_summaries = _filter_source_splits(
        _partition_table(table, by_species=by_species), leak_set, per_train
    )
    _write_dataset(output_dir, clean_splits, overwrite=overwrite)

    summary: dict[str, object] = {
        "source_train_dirs": [str(directory) for directory in train_dirs],
        "source_validation_dir": str(validation_dir),
        "output_root": str(output_dir),
        "workers": workers,
        "by_species": by_species,
        "extra_sequences_path": str(extra_sequences) if extra_sequences is not None else None,
        "extra_sequences_total": len(extra_all),
        "extra_sequences_in_validation": len(extra_in_validation),
        "validation_rows_before": table.num_rows,
        "validation_rows_after": sum(clean.num_rows for clean in clean_splits.values()),
        "validation_unique_sequences_before": len(validation_sequences_raw),
        "validation_unique_normalized_sequences_before": len(validation_sequences),
        "leaked_unique_sequences_per_train": {key: len(value) for key, value in per_train.items()},
        "leaked_unique_sequences_union": len(leak_set),
        "residual_overlap_unique_sequences": 0,
        "source_spec_idx_column": SOURCE_SPEC_IDX_COLUMN,
        "splits": split_summaries,
    }
    (output_dir / "filter_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Wrote summary to {}", output_dir / "filter_summary.json")
    return summary


@app.command()
def main(  # noqa: PLR0913
    train_dir: Annotated[list[Path], typer.Option(help="Train split defining leakage; repeatable.")],
    validation_dir: Annotated[Path, typer.Option(help="Validation Arrow split to filter.")],
    output_dir: Annotated[Path, typer.Option(help="Destination Hugging Face dataset root.")],
    workers: Annotated[int, typer.Option(min=1, help="Maximum parallel shard readers.")] = 16,
    by_species: Annotated[bool, typer.Option(help="Write one split per supported species.")] = False,  # noqa: FBT002
    extra_sequences: Annotated[
        Path | None, typer.Option(help="Optional newline-separated sequence list to also exclude.")
    ] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace existing output Arrow shards.")] = False,  # noqa: FBT002
) -> None:
    """Drop validation rows whose normalized bare sequence occurs in training."""
    filter_validation_arrow(
        train_dir,
        validation_dir,
        output_dir,
        workers=workers,
        by_species=by_species,
        extra_sequences=extra_sequences,
        overwrite=overwrite,
    )


if __name__ == "__main__":
    app()
