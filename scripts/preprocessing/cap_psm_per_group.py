"""Cap PSMs per (sequence + mods + charge) group to reduce training redundancy.

Two-pass, numpy-vectorized approach:

Pass 1 — Scan
    Read all train shards, extract ``mod_seq_charge_hash``, ``score``, and
    ``activation`` into flat numpy arrays along with shard/row indices.

Compute keep mask
    Cap each group with activation-aware round-robin selection.  Within a
    group (identified by hash), rank rows within each activation type by
    score descending, then interleave activation types round-robin (each
    round ordered by score descending) and keep at most *K* rows per group.
    Selection is therefore not pure top-K by score: a higher-scoring
    majority-activation PSM can be dropped in favor of a lower-scoring
    minority-activation PSM.

Pass 2 — Write
    For each input shard, apply its precomputed boolean mask and write the
    filtered rows to the corresponding output shard.  Empty shards are
    skipped.  Output files are renamed to the HF convention after all
    shards are written.

Validation and test splits are symlinked from the source dataset.
"""

import argparse
import dataclasses
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pyarrow as pa
from datasets import DatasetInfo
from loguru import logger
from pyarrow import ipc
from tqdm import tqdm

from alphanovo.utils.arrow_splits import passthrough_split_names
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.window_metadata import (
    validate_arrow_split_isolation_windows,
    validate_arrow_table_isolation_windows,
)


def _list_train_shards(input_dir: Path) -> list[Path]:
    """Discover input train Arrow shards.

    Parameters
    ----------
    input_dir : Path
        Root directory containing a ``train`` subdirectory.

    Returns
    -------
    list[Path]
        Sorted Arrow shard paths.
    """
    train_dir = input_dir / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Missing train split directory: {train_dir}")
    shards = sorted(train_dir.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No train Arrow shards found in {train_dir}")
    return shards


@dataclasses.dataclass
class ScanResult:
    """Result of scanning all train shards.

    Parameters
    ----------
    hashes : np.ndarray
        ``mod_seq_charge_hash`` values (uint64).
    scores : np.ndarray
        ``score`` values (float64).
    shard_indices : np.ndarray
        Which shard each row came from (uint16).
    row_indices : np.ndarray
        Row position within each shard (uint32).
    activation_codes : np.ndarray
        Encoded activation type per row (uint16).
    code_to_activation : dict[int, str]
        Mapping from numeric code to activation string.
    """

    hashes: np.ndarray
    scores: np.ndarray
    shard_indices: np.ndarray
    row_indices: np.ndarray
    activation_codes: np.ndarray
    code_to_activation: dict[int, str]


@dataclasses.dataclass
class _ShardScanResult:
    """Result of scanning a single shard."""

    hashes: np.ndarray
    scores: np.ndarray
    activations: list[str]
    num_rows: int


def _scan_single_shard(args: tuple[int, Path]) -> _ShardScanResult:
    """Read one shard, return raw arrays for the main process to aggregate.

    Parameters
    ----------
    args : tuple[int, Path]
        ``(shard_idx, shard_path)``.

    Returns
    -------
    _ShardScanResult
        Per-shard arrays (activation kept as strings; encoding is done in the
        main process to guarantee a consistent global mapping).
    """
    _shard_idx, path = args
    with path.open("rb") as handle:
        reader = ipc.open_stream(handle)
        table = reader.read_all()

    validate_arrow_table_isolation_windows(table, where=str(path))

    n = table.num_rows
    if n == 0:
        return _ShardScanResult(
            hashes=np.empty(0, dtype=np.uint64),
            scores=np.empty(0, dtype=np.float64),
            activations=[],
            num_rows=0,
        )

    hashes = table.column("mod_seq_charge_hash").to_numpy().astype(np.uint64)
    scores = table.column("score").to_numpy().astype(np.float64)
    activations = [str(v) for v in table.column("activation").to_pylist()]

    return _ShardScanResult(hashes=hashes, scores=scores, activations=activations, num_rows=n)


def _scan_shards(shard_paths: list[Path], workers: int = 1) -> ScanResult:
    """Pass 1: read all train shards and extract hash/score/activation/location arrays.

    Parameters
    ----------
    shard_paths : list[Path]
        Sorted list of input train Arrow shard paths.
    workers : int
        Number of parallel workers for reading shards (default: 1).

    Returns
    -------
    ScanResult
        Aggregated arrays and activation code mapping.
    """
    tasks = list(enumerate(shard_paths))

    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            shard_results = list(tqdm(pool.imap(_scan_single_shard, tasks), total=len(tasks), desc="Scanning shards"))
    else:
        shard_results = [_scan_single_shard(t) for t in tqdm(tasks, desc="Scanning shards")]

    # Aggregate results in the main process to build a consistent activation
    # encoding and shard/row index arrays.
    all_hashes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_shard_indices: list[np.ndarray] = []
    all_row_indices: list[np.ndarray] = []
    all_activation_codes: list[np.ndarray] = []

    activation_to_code: dict[str, int] = {}

    for shard_idx, sr in enumerate(shard_results):
        n = sr.num_rows
        if n == 0:
            continue

        codes = np.empty(n, dtype=np.uint16)
        for i, act_str in enumerate(sr.activations):
            if act_str not in activation_to_code:
                activation_to_code[act_str] = len(activation_to_code)
            codes[i] = activation_to_code[act_str]

        all_hashes.append(sr.hashes)
        all_scores.append(sr.scores)
        all_shard_indices.append(np.full(n, shard_idx, dtype=np.uint16))
        all_row_indices.append(np.arange(n, dtype=np.uint32))
        all_activation_codes.append(codes)

    if not all_hashes:
        return ScanResult(
            hashes=np.empty(0, dtype=np.uint64),
            scores=np.empty(0, dtype=np.float64),
            shard_indices=np.empty(0, dtype=np.uint16),
            row_indices=np.empty(0, dtype=np.uint32),
            activation_codes=np.empty(0, dtype=np.uint16),
            code_to_activation={},
        )

    code_to_activation = {code: act for act, code in activation_to_code.items()}

    return ScanResult(
        hashes=np.concatenate(all_hashes),
        scores=np.concatenate(all_scores),
        shard_indices=np.concatenate(all_shard_indices),
        row_indices=np.concatenate(all_row_indices),
        activation_codes=np.concatenate(all_activation_codes),
        code_to_activation=code_to_activation,
    )


def _compute_keep_mask(
    hashes: np.ndarray,
    scores: np.ndarray,
    activation_codes: np.ndarray,
    max_psms_per_group: int,
) -> np.ndarray:
    """Compute a boolean keep mask with activation-aware round-robin capping.

    Within each group (identified by hash), PSMs are selected via round-robin
    across activation types.  Within each activation subgroup, rows are ranked
    by score descending.  The round-robin interleaves activation types so that
    minority activations are represented proportionally up to the cap *K*.

    Algorithm
    ---------
    1. Sort by (hash, activation_code, -score) to group PSMs by
       (hash, activation) with best scores first within each subgroup.
    2. Compute ``rank_in_activation`` — 0-based position within each
       (hash, activation) subgroup.
    3. Re-sort by (hash, rank_in_activation, -score) to produce round-robin
       order: interleaves activation types, within each "round" ordered by
       score descending.
    4. Compute ``rank_in_group`` in this new order.
    5. Keep rows where ``rank_in_group < K``.

    Parameters
    ----------
    hashes : np.ndarray
        Group hash per row (uint64).
    scores : np.ndarray
        Score per row (float64).
    activation_codes : np.ndarray
        Encoded activation type per row (uint16).
    max_psms_per_group : int
        Maximum number of PSMs to keep per group.

    Returns
    -------
    np.ndarray
        Boolean mask of length ``len(hashes)`` in original row order.
    """
    n = len(hashes)
    if n == 0:
        return np.empty(0, dtype=bool)

    order1 = np.lexsort((-scores, activation_codes, hashes))

    sorted_hashes1 = hashes[order1]
    sorted_acts1 = activation_codes[order1]

    subgroup_starts = np.empty(n, dtype=bool)
    subgroup_starts[0] = True
    subgroup_starts[1:] = (sorted_hashes1[1:] != sorted_hashes1[:-1]) | (sorted_acts1[1:] != sorted_acts1[:-1])

    cumulative_subgroup = np.cumsum(subgroup_starts)
    subgroup_start_positions = np.nonzero(subgroup_starts)[0]
    rank_in_activation_sorted = np.arange(n) - subgroup_start_positions[cumulative_subgroup - 1]

    rank_in_activation = np.empty(n, dtype=np.int64)
    rank_in_activation[order1] = rank_in_activation_sorted

    order2 = np.lexsort((-scores, rank_in_activation, hashes))

    sorted_hashes2 = hashes[order2]

    group_starts = np.empty(n, dtype=bool)
    group_starts[0] = True
    group_starts[1:] = sorted_hashes2[1:] != sorted_hashes2[:-1]

    cumulative_groups = np.cumsum(group_starts)
    group_start_positions = np.nonzero(group_starts)[0]
    rank_in_group = np.arange(n) - group_start_positions[cumulative_groups - 1]

    sorted_keep = rank_in_group < max_psms_per_group

    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[order2[sorted_keep]] = True
    return keep_mask


def _build_per_shard_masks(
    keep_mask: np.ndarray,
    shard_indices: np.ndarray,
    row_indices: np.ndarray,
    num_shards: int,
) -> list[np.ndarray | None]:
    """Convert global boolean keep mask into per-shard boolean arrays.

    Parameters
    ----------
    keep_mask : np.ndarray
        Global boolean keep mask.
    shard_indices : np.ndarray
        Shard index per row.
    row_indices : np.ndarray
        Row index within each shard per row.
    num_shards : int
        Total number of input shards.

    Returns
    -------
    list[np.ndarray | None]
        One boolean array per shard.  ``None`` for empty shards (shards that
        contributed no rows); shards that have rows but zero kept rows get an
        all-``False`` array.
    """
    per_shard: list[np.ndarray | None] = [None] * num_shards

    shard_row_counts = np.bincount(shard_indices.astype(np.int64), minlength=num_shards)

    for s_idx in range(num_shards):
        count = int(shard_row_counts[s_idx])
        if count == 0:
            continue
        per_shard[s_idx] = np.zeros(count, dtype=bool)

    kept_indices = np.nonzero(keep_mask)[0]
    for i in kept_indices:
        s_idx = int(shard_indices[i])
        r_idx = int(row_indices[i])
        per_shard[s_idx][r_idx] = True

    return per_shard


def _write_filtered_shard(args: tuple[Path, np.ndarray, Path]) -> int:
    """Apply boolean mask to an input shard and write the filtered output.

    Parameters
    ----------
    args : tuple[Path, np.ndarray, Path]
        ``(input_path, mask, output_path)``.

    Returns
    -------
    int
        Number of rows written.
    """
    input_path, mask, output_path = args
    with input_path.open("rb") as handle:
        reader = ipc.open_stream(handle)
        table = reader.read_all()

    filtered = table.filter(pa.array(mask))
    if filtered.num_rows == 0:
        return 0

    with output_path.open("wb") as handle, ipc.new_stream(handle, filtered.schema) as writer:
        writer.write_table(filtered)

    return filtered.num_rows


def _write_split_metadata(output_dir: Path, split_num_examples: dict[str, int]) -> None:
    """Write split metadata in both legacy and HF-native formats.

    Parameters
    ----------
    output_dir : Path
        Output dataset root directory.
    split_num_examples : dict[str, int]
        Mapping from split name to row count.
    """
    dataset_dict = {
        "splits": {split: {"num_examples": int(num_examples)} for split, num_examples in split_num_examples.items()}
    }
    (output_dir / "dataset_dict.json").write_text(json.dumps(dataset_dict))

    DatasetInfo(
        splits={
            split: {
                "name": split,
                "num_examples": int(num_examples),
                "num_bytes": sum(path.stat().st_size for path in (output_dir / split).glob("*.arrow")),
            }
            for split, num_examples in split_num_examples.items()
        }
    ).write_to_directory(str(output_dir))


def _log_activation_counts(scan: ScanResult, label: str, mask: np.ndarray | None = None) -> None:
    """Log per-activation PSM counts."""
    if not scan.code_to_activation:
        return
    codes = scan.activation_codes if mask is None else scan.activation_codes[mask]
    parts = [f"{act}={int(np.sum(codes == code)):,}" for code, act in sorted(scan.code_to_activation.items())]
    logger.info(f"Activation counts ({label}): {', '.join(parts)}")


def _execute_write_phase(
    shard_paths: list[Path],
    per_shard_masks: list[np.ndarray | None],
    train_out: Path,
    workers: int,
) -> tuple[list[Path], int]:
    """Build write tasks, execute them, and return temp paths + total rows."""
    write_tasks: list[tuple[Path, np.ndarray, Path]] = []
    for shard_idx, path in enumerate(shard_paths):
        mask = per_shard_masks[shard_idx]
        if mask is None or not mask.any():
            continue
        out_path = train_out / f"data-{len(write_tasks):05d}.arrow"
        write_tasks.append((path, mask, out_path))

    if workers > 1 and write_tasks:
        with multiprocessing.Pool(workers) as pool:
            row_counts = list(
                tqdm(pool.imap(_write_filtered_shard, write_tasks), total=len(write_tasks), desc="Writing shards")
            )
    else:
        row_counts = [_write_filtered_shard(t) for t in tqdm(write_tasks, desc="Writing shards")]

    return [t[2] for t in write_tasks], sum(row_counts)


def _finalize_train_shards(
    temp_paths: list[Path],
    shard_paths: list[Path],
    train_out: Path,
) -> None:
    """Rename temp shards to HF convention, or write an empty shard."""
    total_shards = len(temp_paths)
    if total_shards == 0:
        logger.warning("No rows kept — writing empty train shard")
        with shard_paths[0].open("rb") as handle:
            schema = ipc.open_stream(handle).schema
        empty_path = train_out / "data-00000-of-00001.arrow"
        with empty_path.open("wb") as handle:
            writer = ipc.new_stream(handle, schema)
            writer.write_batch(
                pa.RecordBatch.from_arrays([pa.array([], type=f.type) for f in schema], names=schema.names)
            )
            writer.close()
    else:
        for idx, path in enumerate(temp_paths):
            path.rename(path.with_name(f"data-{idx:05d}-of-{total_shards:05d}.arrow"))


def _symlink_other_splits(input_dir: Path, output_dir: Path, *, overwrite: bool) -> None:
    """Symlink every non-training split from source to output.

    Capping rewrites only ``train``; everything else has to survive untouched. The set is
    open-ended — ``validation``, ``test``, and any named holdouts — so it is discovered rather
    than hardcoded.
    """
    for split in passthrough_split_names(input_dir):
        source = input_dir / split
        target = output_dir / split
        if target.exists() or target.is_symlink():
            if overwrite:
                target.unlink()
            else:
                raise FileExistsError(f"Output split already exists: {target}. Use --overwrite.")
        if source.is_dir():
            validate_arrow_split_isolation_windows(source)
            target.symlink_to(source.resolve())
            logger.info(f"Symlinked {split}/ -> {source.resolve()}")
        else:
            logger.warning(f"Source {split}/ not found at {source}, skipping symlink")


def _build_split_counts(input_dir: Path, total_written: int) -> dict[str, int]:
    """Build split counts, carrying every non-training split through from source metadata."""
    split_counts: dict[str, int] = {"train": total_written}
    source_meta: dict = {}
    source_meta_path = input_dir / "dataset_dict.json"
    if source_meta_path.exists():
        source_meta = json.loads(source_meta_path.read_text()).get("splits", {})
    for split in passthrough_split_names(input_dir):
        if split in source_meta:
            split_counts[split] = int(source_meta[split]["num_examples"])
        else:
            split_counts[split] = _count_split_rows(input_dir / split)
    return split_counts


def _count_split_rows(split_dir: Path) -> int:
    """Count rows in a split whose row count is absent from source metadata."""
    if not split_dir.is_dir():
        return 0
    total = 0
    for path in sorted(split_dir.glob("data-*.arrow")):
        with path.open("rb") as handle:
            total += ipc.open_stream(handle).read_all().num_rows
    return total


def cap_psm_per_group(
    input_dir: Path,
    output_dir: Path,
    *,
    max_psms_per_group: int = 20,
    overwrite: bool = False,
    workers: int = 1,
) -> None:
    """Cap PSMs per (sequence + mods + charge) group in the train split.

    Parameters
    ----------
    input_dir : Path
        Source dataset root with ``train``, ``validation``, and ``test`` splits.
    output_dir : Path
        Output dataset root.
    max_psms_per_group : int
        Maximum PSMs to keep per group.
    overwrite : bool
        Whether to overwrite an existing output directory.
    workers : int
        Number of parallel workers for scan and write phases (default: 1).
    """
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists: {output_dir}. Use --overwrite to replace.")

    train_out = output_dir / "train"
    train_out.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for path in sorted(train_out.glob("*.arrow")):
            path.unlink()

    configure_logging(output_dir / "cap_psm_per_group.log")
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Max PSMs per group: {max_psms_per_group}")
    logger.info(f"Workers: {workers}")

    shard_paths = _list_train_shards(input_dir)
    logger.info(f"Found {len(shard_paths)} train shards")

    logger.info("Pass 1: Scanning shards")
    scan = _scan_shards(shard_paths, workers=workers)
    total_input = len(scan.hashes)
    logger.info(f"Total input PSMs: {total_input:,}")
    _log_activation_counts(scan, "before capping")

    logger.info("Computing keep mask")
    keep_mask = _compute_keep_mask(scan.hashes, scan.scores, scan.activation_codes, max_psms_per_group)
    total_kept = int(keep_mask.sum())
    unique_groups = len(np.unique(scan.hashes)) if len(scan.hashes) > 0 else 0
    logger.info(f"Unique groups: {unique_groups:,}")
    logger.info(f"PSMs kept: {total_kept:,} ({100 * total_kept / max(total_input, 1):.1f}%)")
    logger.info(f"PSMs dropped: {total_input - total_kept:,}")
    _log_activation_counts(scan, "after capping", mask=keep_mask)

    per_shard_masks = _build_per_shard_masks(keep_mask, scan.shard_indices, scan.row_indices, len(shard_paths))

    logger.info("Pass 2: Writing filtered shards")
    temp_paths, total_written = _execute_write_phase(shard_paths, per_shard_masks, train_out, workers)
    _finalize_train_shards(temp_paths, shard_paths, train_out)

    if total_written != total_kept:
        raise RuntimeError(f"Row conservation check failed: written={total_written} != kept={total_kept}")
    logger.info(f"Wrote {len(temp_paths)} train shards with {total_written:,} rows")

    _symlink_other_splits(input_dir, output_dir, overwrite=overwrite)
    _write_split_metadata(output_dir, _build_split_counts(input_dir, total_written))
    logger.info("Done")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Cap PSMs per (sequence + mods + charge) group in train split.")
    parser.add_argument("--input", type=Path, required=True, help="Source dataset root")
    parser.add_argument("--output", type=Path, required=True, help="Output dataset root")
    parser.add_argument(
        "--max-psms-per-group",
        type=int,
        default=20,
        help="Maximum PSMs to keep per group (default: 20)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output directory",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers for scan and write phases (default: 1)",
    )
    args = parser.parse_args()

    cap_psm_per_group(
        input_dir=args.input,
        output_dir=args.output,
        max_psms_per_group=args.max_psms_per_group,
        overwrite=args.overwrite,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
