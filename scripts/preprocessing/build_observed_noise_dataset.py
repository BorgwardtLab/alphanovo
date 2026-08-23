"""Build an Arrow training split with matched observed-noise donors.

The output spectra keep the target row metadata and labeled fragment peaks,
mix controlled target/same-peptide/context unlabeled peaks, and append audit
columns describing donor sources and final peak counts.

The metadata index covers the full donor pool. Peak columns are loaded through
a bounded LRU cache, so cache size rather than corpus size controls peak-data
memory.
"""

import dataclasses
import json
import shutil
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pyarrow as pa
import typer
from alphabase.peptide.fragment import UNANNOTATED_TYPE
from loguru import logger
from pyarrow import ipc

from alphanovo.dataset.observed_noise import (
    NOISE_AUDIT_COLUMNS,
    NOISE_SOURCE_CONTEXT,
    NOISE_SOURCE_OWN,
    NOISE_SOURCE_SAME_PEPTIDE,
    ArrowShardCache,
    AugmentedSpectrum,
    DonorMatch,
    NoisePool,
    ObservedNoiseIndex,
    ObservedNoiseMatchConfig,
    SpectrumMetadata,
    add_noise_audit_fields,
    augmented_row,
    compose_spectrum_with_noise_pool,
    extract_unlabeled_noise_pool,
    labeled_peak_mask,
    merge_noise_pools,
    peak_arrays_from_row,
    row_from_table,
    sample_desired_unlabeled_count,
    sample_noise_pool,
    table_from_rows,
    write_arrow_stream,
)
from alphanovo.utils.arrow_splits import balanced_shard_sizes
from alphanovo.utils.logging import configure_logging

TARGET_TRYPTICITY_CHOICES = ("all", "cterm_kr", "cterm_non_kr")


@dataclasses.dataclass(frozen=True)
class _TargetCandidate:
    shard_idx: int
    row_idx: int
    score: float
    activation: str
    order: int


def build_observed_noise_dataset(  # noqa: PLR0913
    input_root: Path,
    output_root: Path,
    *,
    target_max_psms_per_mod_seq_charge: int = 5,
    split_name: str = "train",
    output_split_name: str | None = None,
    seed: int = 13,
    match_config: ObservedNoiseMatchConfig = ObservedNoiseMatchConfig(),
    shard_cache_size: int = 4,
    workers: int = 1,
    source_cache_size: int = 4,
    max_index_rows: int | None = None,
    target_sample_modulus: int = 1,
    target_sample_remainder: int = 0,
    target_trypticity: str = "cterm_non_kr",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write a matched observed-noise split.

    Parameters
    ----------
    input_root : Path
        Input Hugging Face dataset root.
    output_root : Path
        Output Hugging Face dataset root.
    target_max_psms_per_mod_seq_charge : int
        Top up each selected modified-sequence/charge group to this size.
    split_name : str
        Split to augment.
    output_split_name : str | None
        Output split name. Defaults to ``split_name``.
    seed : int
        Base random seed.
    match_config : ObservedNoiseMatchConfig
        Donor matching and spectrum composition configuration.
    shard_cache_size : int
        Maximum donor peak shards retained in memory.
    workers : int
        Number of concurrent output-shard ranges.
    source_cache_size : int
        Maximum decoded source shards retained per worker.
    max_index_rows : int | None
        Optional donor-index cap for development runs.
    target_sample_modulus : int
        Select hashes whose remainder matches ``target_sample_remainder``.
    target_sample_remainder : int
        Remainder used for deterministic target subsampling.
    target_trypticity : str
        Peptide trypticity class to bootstrap.
    overwrite : bool
        Replace an existing output split.

    Returns
    -------
    dict[str, Any]
        Summary statistics for the generated split.
    """
    _validate_args(
        target_sample_modulus=target_sample_modulus,
        target_sample_remainder=target_sample_remainder,
        target_trypticity=target_trypticity,
        target_max_psms_per_mod_seq_charge=target_max_psms_per_mod_seq_charge,
        shard_cache_size=shard_cache_size,
        workers=workers,
        source_cache_size=source_cache_size,
        max_index_rows=max_index_rows,
    )
    output_split_name = split_name if output_split_name is None else output_split_name
    split_dir = input_root / split_name
    shard_paths = _list_shards(split_dir)
    _validate_output(
        input_root,
        output_root,
        input_split_name=split_name,
        output_split_name=output_split_name,
        overwrite=overwrite,
    )
    configure_logging()

    target_copy_plan, target_plan_summary = _build_target_copy_plan(
        shard_paths,
        target_trypticity=target_trypticity,
        target_sample_modulus=target_sample_modulus,
        target_sample_remainder=target_sample_remainder,
        target_max_psms_per_mod_seq_charge=target_max_psms_per_mod_seq_charge,
    )
    planned_output_rows = int(target_plan_summary["rows_seen"]) + int(target_plan_summary["synthetic_copies_planned"])
    fixed_shard_sizes = balanced_shard_sizes(planned_output_rows, len(shard_paths))

    logger.info("Building donor index from {}", split_dir)
    donor_index = ObservedNoiseIndex.from_arrow_split(split_dir, max_rows=max_index_rows)
    logger.info("Using donor Arrow shard cache size {}", shard_cache_size)
    donor_cache = ArrowShardCache(donor_index.shard_paths, max_tables=shard_cache_size)

    _prepare_output(
        input_root,
        output_root,
        input_split_name=split_name,
        output_split_name=output_split_name,
        overwrite=overwrite,
    )
    log_name = (
        "build_observed_noise_dataset.log"
        if output_split_name == split_name
        else f"build_observed_noise_dataset_{output_split_name}.log"
    )
    configure_logging(output_root / log_name)

    output_split_dir = output_root / output_split_name
    return _build_shardwise_observed_noise_dataset(
        input_root=input_root,
        output_root=output_root,
        split_name=split_name,
        output_split_name=output_split_name,
        shard_paths=shard_paths,
        output_split_dir=output_split_dir,
        donor_index=donor_index,
        donor_cache=donor_cache,
        match_config=match_config,
        target_copy_plan=target_copy_plan,
        target_plan_summary=target_plan_summary,
        fixed_shard_sizes=fixed_shard_sizes,
        planned_output_rows=planned_output_rows,
        target_trypticity=target_trypticity,
        target_max_psms_per_mod_seq_charge=target_max_psms_per_mod_seq_charge,
        seed=seed,
        workers=workers,
        source_cache_size=source_cache_size,
    )


def _build_target_copy_plan(
    shard_paths: list[Path],
    *,
    target_trypticity: str,
    target_sample_modulus: int,
    target_sample_remainder: int,
    target_max_psms_per_mod_seq_charge: int,
) -> tuple[dict[tuple[int, int], int], dict[str, Any]]:

    groups: dict[int, list[_TargetCandidate]] = defaultdict(list)
    shard_row_counts: list[int] = []
    rows_seen = 0
    target_rows = 0
    order = 0
    for shard_idx, shard_path in enumerate(shard_paths):
        with shard_path.open("rb") as handle:
            table = ipc.open_stream(handle).read_all()
        shard_row_counts.append(table.num_rows)
        hashes = table.column("mod_seq_charge_hash").to_numpy(zero_copy_only=False).astype(np.uint64, copy=False)
        scores = table.column("score").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        sequences = table.column("sequence").to_pylist()
        activations = table.column("activation").to_pylist()
        for row_idx in range(table.num_rows):
            rows_seen += 1
            row_hash = int(hashes[row_idx])
            if row_hash % target_sample_modulus != target_sample_remainder:
                continue
            if not _matches_target_trypticity(str(sequences[row_idx]), target_trypticity):
                continue
            target_rows += 1
            groups[row_hash].append(
                _TargetCandidate(
                    shard_idx=shard_idx,
                    row_idx=row_idx,
                    score=float(scores[row_idx]),
                    activation=str(activations[row_idx]),
                    order=order,
                )
            )
            order += 1

    copy_counts: Counter[tuple[int, int]] = Counter()
    augmented_groups = 0
    saturated_groups = 0
    synthetic_copies = 0
    for candidates in groups.values():
        existing = len(candidates)
        if existing >= target_max_psms_per_mod_seq_charge:
            saturated_groups += 1
            continue
        augmented_groups += 1
        needed = target_max_psms_per_mod_seq_charge - existing
        synthetic_copies += needed
        ranked = _rank_target_candidates(candidates)
        for copy_idx in range(needed):
            candidate = ranked[copy_idx % len(ranked)]
            copy_counts[(candidate.shard_idx, candidate.row_idx)] += 1

    summary = {
        "rows_seen": rows_seen,
        "target_rows": target_rows,
        "target_groups": len(groups),
        "augmented_groups": augmented_groups,
        "saturated_groups": saturated_groups,
        "synthetic_copies_planned": synthetic_copies,
        "shard_row_counts": shard_row_counts,
        "shard_row_count_min": min(shard_row_counts),
        "shard_row_count_max": max(shard_row_counts),
    }
    logger.info(
        "Planned {:,} synthetic target copies across {:,} {} groups",
        synthetic_copies,
        augmented_groups,
        target_trypticity,
    )
    return dict(copy_counts), summary


@dataclasses.dataclass(frozen=True)
class SyntheticJobPlan:
    """Deterministic order of synthetic copies and the slice each output shard consumes.

    Materialising the order up front is what lets output shards be written in any order or in
    parallel: the sequential queue made shard *k* depend on every shard before it.

    Parameters
    ----------
    source_shards : np.ndarray
        Source shard index per synthetic copy.
    row_indices : np.ndarray
        Row offset within the source shard per synthetic copy.
    copy_indices : np.ndarray
        Which copy of that target row this is.
    offsets : np.ndarray
        Cumulative quota boundaries; output shard ``k`` takes ``[offsets[k], offsets[k + 1])``.
    """

    source_shards: np.ndarray
    row_indices: np.ndarray
    copy_indices: np.ndarray
    offsets: np.ndarray

    @property
    def total_jobs(self) -> int:
        """Return the number of planned synthetic copies."""
        return len(self.source_shards)


def _build_synthetic_job_plan(
    *,
    source_shard_order: list[int],
    copy_counts_by_shard: dict[int, dict[int, int]],
    synthetic_quotas: list[int],
    seed: int,
) -> SyntheticJobPlan:
    """Expand the copy plan into a flat, reproducible generation order.

    Copies are emitted source shard by source shard following ``source_shard_order`` and
    shuffled within each shard, matching how the sequential queue was filled.

    Parameters
    ----------
    source_shard_order : list[int]
        Order in which source shards contribute copies.
    copy_counts_by_shard : dict[int, dict[int, int]]
        Per source shard, the number of copies for each row offset.
    synthetic_quotas : list[int]
        Synthetic rows each output shard must receive.
    seed : int
        Base seed for the per-shard shuffle.

    Returns
    -------
    SyntheticJobPlan
        Flat job arrays plus per-output-shard slice boundaries.
    """
    source_shards: list[np.ndarray] = []
    row_indices: list[np.ndarray] = []
    copy_indices: list[np.ndarray] = []
    for source_shard_idx in source_shard_order:
        counts = copy_counts_by_shard.get(source_shard_idx)
        if not counts:
            continue
        rows = np.fromiter(sorted(counts), dtype=np.int64, count=len(counts))
        repeats = np.fromiter((counts[int(r)] for r in rows), dtype=np.int64, count=len(rows))
        expanded_rows = np.repeat(rows, repeats)
        starts = np.concatenate([[0], np.cumsum(repeats)[:-1]])
        expanded_copies = np.arange(len(expanded_rows)) - np.repeat(starts, repeats)
        order = np.random.default_rng([seed, int(source_shard_idx)]).permutation(len(expanded_rows))
        source_shards.append(np.full(len(order), source_shard_idx, dtype=np.int32))
        row_indices.append(expanded_rows[order])
        copy_indices.append(expanded_copies[order].astype(np.int32))

    empty_i32 = np.empty(0, dtype=np.int32)
    return SyntheticJobPlan(
        source_shards=np.concatenate(source_shards) if source_shards else empty_i32,
        row_indices=np.concatenate(row_indices) if row_indices else np.empty(0, dtype=np.int64),
        copy_indices=np.concatenate(copy_indices) if copy_indices else empty_i32,
        offsets=np.concatenate([[0], np.cumsum(synthetic_quotas)]).astype(np.int64),
    )


def _shard_ranges(num_shards: int, workers: int) -> list[tuple[int, int]]:
    """Split output shards into contiguous ranges, one per worker.

    Example
    -------
    >>> from scripts.preprocessing.build_observed_noise_dataset import _shard_ranges
    >>> _shard_ranges(10, 3)
    [(0, 4), (4, 7), (7, 10)]
    """
    bounds = np.array_split(np.arange(num_shards), min(workers, num_shards))
    return [(int(b[0]), int(b[-1]) + 1) for b in bounds if len(b)]


@dataclasses.dataclass
class _ShardRangeTask:
    """Everything a worker needs to write a contiguous range of output shards."""

    shard_paths: list[Path]
    output_split_dir: Path
    job_plan: SyntheticJobPlan
    donor_index: ObservedNoiseIndex
    donor_cache: Any
    match_config: ObservedNoiseMatchConfig
    fixed_shard_sizes: list[int]
    seed: int
    source_cache_size: int


class _SourceShardCache:
    """Small LRU of decoded source shards, which arrive in runs within a job slice."""

    def __init__(self, shard_paths: list[Path], max_tables: int) -> None:
        if max_tables < 1:
            raise ValueError(f"max_tables must be >= 1, got {max_tables}.")
        self._shard_paths = shard_paths
        self._max_tables = max_tables
        self._tables: OrderedDict[int, pa.Table] = OrderedDict()

    def get(self, shard_idx: int) -> pa.Table:
        """Return a decoded source shard, loading it if not cached."""
        table = self._tables.get(shard_idx)
        if table is not None:
            self._tables.move_to_end(shard_idx)
            return table
        with self._shard_paths[shard_idx].open("rb") as handle:
            table = ipc.open_stream(handle).read_all()
        self._tables[shard_idx] = table
        if len(self._tables) > self._max_tables:
            self._tables.popitem(last=False)
        return table


def _generate_synthetic_rows_for_jobs(  # noqa: PLR0913
    task: _ShardRangeTask,
    source_cache: _SourceShardCache,
    lo: int,
    hi: int,
    *,
    stats: Counter[str],
    match_levels: Counter[str],
) -> list[dict[str, Any]]:
    """Build the synthetic rows for job slice ``[lo, hi)``.

    Each copy draws from its own seeded generator so a row's noise depends only on its identity,
    not on how the work was partitioned across workers.
    """
    plan = task.job_plan
    rows: list[dict[str, Any]] = []
    for job in range(lo, hi):
        source_shard_idx = int(plan.source_shards[job])
        row_idx = int(plan.row_indices[job])
        copy_index = int(plan.copy_indices[job])
        target_row = row_from_table(source_cache.get(source_shard_idx), row_idx)
        job_rng = np.random.default_rng([task.seed, source_shard_idx, row_idx, copy_index])
        row = _build_augmented_row(
            target_row,
            task.donor_index,
            task.donor_cache,
            job_rng,
            task.match_config,
            copy_index=copy_index,
        )
        if row is None:
            stats["copies_missed"] += 1
            row = _original_row_with_audit(target_row, copy_index=copy_index, match_level="original_no_donor")
            stats["miss_original_rows"] += 1
            match_levels["original_no_donor"] += 1
        else:
            _record_augmented_row(row, stats, match_levels)
        stats["copies_planned"] += 1
        rows.append(row)
    return rows


def _run_shard_range(task: _ShardRangeTask, shard_range: tuple[int, int]) -> dict[str, Any]:
    """Write one contiguous range of output shards; returns stats for the parent to merge."""
    start, stop = shard_range
    stats: Counter[str] = Counter()
    match_levels: Counter[str] = Counter()
    source_cache = _SourceShardCache(task.shard_paths, task.source_cache_size)
    output_schema: pa.Schema | None = None
    num_shards = len(task.fixed_shard_sizes)

    for output_shard_idx in range(start, stop):
        lo = int(task.job_plan.offsets[output_shard_idx])
        hi = int(task.job_plan.offsets[output_shard_idx + 1])
        synthetic_rows = _generate_synthetic_rows_for_jobs(
            task, source_cache, lo, hi, stats=stats, match_levels=match_levels
        )

        input_table = source_cache.get(output_shard_idx)
        if output_schema is None:
            output_schema = add_noise_audit_fields(input_table.schema)

        tables = [_original_table_with_audit(input_table, output_schema)]
        stats["original_rows"] += input_table.num_rows
        match_levels["original"] += input_table.num_rows
        if synthetic_rows:
            tables.append(table_from_rows(synthetic_rows, output_schema))
        output_table = pa.concat_tables(tables)

        expected = task.fixed_shard_sizes[output_shard_idx]
        if output_table.num_rows != expected:
            raise RuntimeError(
                f"Output shard {output_shard_idx} has {output_table.num_rows:,} rows, expected {expected:,}."
            )
        write_arrow_stream(
            task.output_split_dir / f"data-{output_shard_idx:05d}-of-{num_shards:05d}.arrow", output_table
        )
        if (output_shard_idx - start) % 64 == 0 or output_shard_idx + 1 == stop:
            logger.info("Range {}-{}: wrote shard {}", start, stop, output_shard_idx)

    return {"stats": dict(stats), "match_levels": dict(match_levels)}


def _build_shardwise_observed_noise_dataset(  # noqa: PLR0913
    *,
    input_root: Path,
    output_root: Path,
    split_name: str,
    output_split_name: str,
    shard_paths: list[Path],
    output_split_dir: Path,
    donor_index: ObservedNoiseIndex,
    donor_cache: ArrowShardCache,
    match_config: ObservedNoiseMatchConfig,
    target_copy_plan: dict[tuple[int, int], int],
    target_plan_summary: dict[str, Any],
    fixed_shard_sizes: list[int],
    planned_output_rows: int,
    target_trypticity: str,
    target_max_psms_per_mod_seq_charge: int,
    seed: int,
    workers: int,
    source_cache_size: int,
) -> dict[str, Any]:
    shard_row_counts = [int(value) for value in target_plan_summary["shard_row_counts"]]
    if len(shard_paths) != len(fixed_shard_sizes):
        raise ValueError(
            "Shardwise output requires one output shard per input shard, "
            f"got {len(fixed_shard_sizes)} output shards for {len(shard_paths)} input shards."
        )
    if len(shard_row_counts) != len(shard_paths):
        raise RuntimeError(
            "Target plan shard counts do not match input shards, "
            f"got {len(shard_row_counts)} counts for {len(shard_paths)} shards."
        )

    synthetic_quotas = [
        int(target_rows) - int(original_rows)
        for target_rows, original_rows in zip(fixed_shard_sizes, shard_row_counts, strict=True)
    ]
    negative_quota_indices = [idx for idx, quota in enumerate(synthetic_quotas) if quota < 0]
    if negative_quota_indices:
        idx = negative_quota_indices[0]
        raise RuntimeError(
            "Cannot keep original shards intact and write balanced fixed-size shards because "
            f"input shard {idx} has {shard_row_counts[idx]:,} rows but target output shard size is "
            f"{fixed_shard_sizes[idx]:,}."
        )
    expected_synthetic_rows = int(target_plan_summary["synthetic_copies_planned"])
    if sum(synthetic_quotas) != expected_synthetic_rows:
        raise RuntimeError(
            "Synthetic shard quotas do not match the target copy plan, "
            f"got quota sum {sum(synthetic_quotas):,} and planned {expected_synthetic_rows:,}."
        )

    stats: Counter[str] = Counter()
    stats["rows_seen"] = int(sum(shard_row_counts))
    # Each plan entry is one distinct target row, however many copies it contributes.
    stats["targets_selected"] = len(target_copy_plan)
    copy_counts_by_shard = _copy_counts_by_shard(target_copy_plan)
    source_shard_order = [int(value) for value in np.random.default_rng(seed).permutation(len(shard_paths))]

    job_plan = _build_synthetic_job_plan(
        source_shard_order=source_shard_order,
        copy_counts_by_shard=copy_counts_by_shard,
        synthetic_quotas=synthetic_quotas,
        seed=seed,
    )
    if job_plan.total_jobs != expected_synthetic_rows:
        raise RuntimeError(
            f"Job plan holds {job_plan.total_jobs:,} synthetic copies but {expected_synthetic_rows:,} were planned."
        )

    ranges = _shard_ranges(len(shard_paths), workers)
    logger.info("Writing {} output shards across {} worker range(s)", len(shard_paths), len(ranges))
    task = _ShardRangeTask(
        shard_paths=shard_paths,
        output_split_dir=output_split_dir,
        job_plan=job_plan,
        donor_index=donor_index,
        donor_cache=donor_cache,
        match_config=match_config,
        fixed_shard_sizes=fixed_shard_sizes,
        seed=seed,
        source_cache_size=source_cache_size,
    )
    run_range = partial(_run_shard_range, task)
    if len(ranges) > 1:
        with ThreadPoolExecutor(max_workers=len(ranges)) as executor:
            results = list(executor.map(run_range, ranges))
    else:
        results = [run_range(ranges[0])]

    match_levels: Counter[str] = Counter()
    for result in results:
        stats.update(result["stats"])
        match_levels.update(result["match_levels"])

    output_count = int(stats["original_rows"] + stats["copies_augmented"] + stats["miss_original_rows"])
    if output_count != planned_output_rows:
        raise RuntimeError(
            "Fixed-shard output requires actual rows to equal planned rows, "
            f"got actual={output_count:,} and planned={planned_output_rows:,}."
        )

    _write_split_metadata(input_root, output_root, output_split_name, output_count)
    _symlink_other_splits(input_root, output_root, output_split_name=output_split_name)
    summary = _summary_from_stats(
        input_root=input_root,
        output_root=output_root,
        split_name=split_name,
        output_split_name=output_split_name,
        stats=stats,
        match_levels=match_levels,
        output_rows=output_count,
        output_shards=len(fixed_shard_sizes),
        fixed_shard_sizes=fixed_shard_sizes,
        planned_output_rows=planned_output_rows,
        target_trypticity=target_trypticity,
        target_max_psms_per_mod_seq_charge=target_max_psms_per_mod_seq_charge,
        target_plan_summary=target_plan_summary,
        seed=seed,
        match_config=match_config,
    )
    _write_summary(output_root, output_split_name, split_name, summary)
    return summary


def _copy_counts_by_shard(target_copy_plan: dict[tuple[int, int], int]) -> dict[int, dict[int, int]]:
    copy_counts_by_shard: dict[int, dict[int, int]] = defaultdict(dict)
    for (shard_idx, row_idx), copy_count in target_copy_plan.items():
        if copy_count > 0:
            copy_counts_by_shard[int(shard_idx)][int(row_idx)] = int(copy_count)
    return dict(copy_counts_by_shard)


def _record_augmented_row(row: dict[str, Any], stats: Counter[str], match_levels: Counter[str]) -> None:
    stats["copies_augmented"] += 1
    match_levels[str(row["observed_noise_match_level"])] += 1
    stats["rows_with_shortfall"] += int(row["observed_noise_shortfall"] > 0)
    stats["total_shortfall"] += int(row["observed_noise_shortfall"])
    stats["same_peptide_donor_rows"] += int(row["observed_noise_same_peptide_donor_spec_idx"] >= 0)
    stats["same_peptide_donor_count"] += int(row["observed_noise_same_peptide_donor_count"])
    stats["context_donor_rows"] += int(row["observed_noise_context_donor_count"] > 0)
    stats["own_kept_peaks"] += int(row["observed_noise_own_kept_count"])
    stats["same_peptide_kept_peaks"] += int(row["observed_noise_same_peptide_kept_count"])
    stats["context_kept_peaks"] += int(row["observed_noise_context_kept_count"])


def _original_table_with_audit(table: pa.Table, output_schema: pa.Schema) -> pa.Table:
    unlabeled_counts = _unlabeled_counts_from_table(table)
    input_names = set(table.schema.names)
    arrays = []
    for field in output_schema:
        if field.name in input_names:
            column = table.column(field.name)
            if column.type != field.type:
                column = column.cast(field.type)
            arrays.append(column)
            continue
        arrays.append(_original_audit_array(field.name, field.type, table.num_rows, unlabeled_counts))
    return pa.Table.from_arrays(arrays, schema=output_schema)


def _unlabeled_counts_from_table(table: pa.Table) -> np.ndarray:
    if table.num_rows == 0:
        return np.empty(0, dtype=np.int64)

    fragment_types = table.column("fragment_types").combine_chunks()
    fragment_charges = table.column("fragment_charges").combine_chunks()
    fragment_numbers = table.column("fragment_numbers").combine_chunks()
    offsets = fragment_types.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    type_values = fragment_types.values.to_numpy(zero_copy_only=False)
    charge_values = fragment_charges.values.to_numpy(zero_copy_only=False)
    number_values = fragment_numbers.values.to_numpy(zero_copy_only=False)
    labeled = (
        (type_values != UNANNOTATED_TYPE) & (charge_values != UNANNOTATED_TYPE) & (number_values != UNANNOTATED_TYPE)
    )
    unlabeled = (~labeled).astype(np.int64, copy=False)
    lengths = offsets[1:] - offsets[:-1]
    counts = np.zeros(table.num_rows, dtype=np.int64)
    nonempty = lengths > 0
    if np.any(nonempty):
        counts[nonempty] = np.add.reduceat(unlabeled, offsets[:-1][nonempty])
    return counts


def _original_audit_array(  # noqa: PLR0911
    name: str,
    arrow_type: pa.DataType,
    length: int,
    unlabeled_counts: np.ndarray,
) -> pa.Array:
    if name not in NOISE_AUDIT_COLUMNS:
        raise KeyError(f"Missing non-audit column {name!r} in input table.")

    if name == "observed_noise_match_level":
        return pa.array(["original"] * length, type=arrow_type)
    if name in {
        "observed_noise_donor_raw_name",
        "observed_noise_same_peptide_match_level",
        "observed_noise_same_peptide_donor_raw_name",
        "observed_noise_same_peptide_match_levels",
        "observed_noise_context_match_levels",
    }:
        return pa.array([""] * length, type=arrow_type)
    if name in {
        "observed_noise_donor_spec_idx",
        "observed_noise_copy",
        "observed_noise_same_peptide_donor_spec_idx",
    }:
        return pa.array(np.full(length, -1, dtype=np.int64), type=arrow_type)
    if name in {"observed_noise_donor_mod_seq_hash", "observed_noise_same_peptide_donor_mod_seq_hash"}:
        return pa.array(np.zeros(length, dtype=np.uint64), type=arrow_type)
    if name in {
        "observed_noise_rt_norm_delta",
        "observed_noise_nce_delta",
        "observed_noise_precursor_mz_delta",
    }:
        return pa.array(np.full(length, np.nan, dtype=np.float32), type=arrow_type)
    if name in {
        "observed_noise_original_unlabeled_count",
        "observed_noise_desired_unlabeled_count",
        "observed_noise_final_unlabeled_count",
    }:
        return pa.array(unlabeled_counts, type=arrow_type)
    if name == "observed_noise_count_scale":
        return pa.array(np.ones(length, dtype=np.float32), type=arrow_type)
    return pa.array(np.zeros(length, dtype=np.int64), type=arrow_type)


def _summary_from_stats(  # noqa: PLR0913
    *,
    input_root: Path,
    output_root: Path,
    split_name: str,
    output_split_name: str,
    stats: Counter[str],
    match_levels: Counter[str],
    output_rows: int,
    output_shards: int,
    fixed_shard_sizes: list[int],
    planned_output_rows: int,
    target_trypticity: str,
    target_max_psms_per_mod_seq_charge: int,
    target_plan_summary: dict[str, Any],
    seed: int,
    match_config: ObservedNoiseMatchConfig,
) -> dict[str, Any]:
    return {
        "input": str(input_root),
        "output": str(output_root),
        "split_name": split_name,
        "output_split_name": output_split_name,
        "rows_seen": int(stats["rows_seen"]),
        "targets_selected": int(stats["targets_selected"]),
        "copies_planned": int(stats["copies_planned"]),
        "copies_augmented": int(stats["copies_augmented"]),
        "copies_missed": int(stats["copies_missed"]),
        "original_rows": int(stats["original_rows"]),
        "miss_original_rows": int(stats["miss_original_rows"]),
        "output_rows": int(output_rows),
        "output_shards": int(output_shards),
        "planned_output_rows": int(planned_output_rows),
        "output_shard_rows_min": min(fixed_shard_sizes),
        "output_shard_rows_max": max(fixed_shard_sizes),
        "rows_with_shortfall": int(stats["rows_with_shortfall"]),
        "total_shortfall": int(stats["total_shortfall"]),
        "same_peptide_donor_rows": int(stats["same_peptide_donor_rows"]),
        "same_peptide_donor_count": int(stats["same_peptide_donor_count"]),
        "context_donor_rows": int(stats["context_donor_rows"]),
        "own_kept_peaks": int(stats["own_kept_peaks"]),
        "same_peptide_kept_peaks": int(stats["same_peptide_kept_peaks"]),
        "context_kept_peaks": int(stats["context_kept_peaks"]),
        "match_levels": dict(match_levels),
        "target_trypticity": target_trypticity,
        "target_max_psms_per_mod_seq_charge": target_max_psms_per_mod_seq_charge,
        "target_copy_plan": target_plan_summary,
        "seed": seed,
        "match_config": _match_config_summary(match_config),
    }


def _match_config_summary(match_config: ObservedNoiseMatchConfig) -> dict[str, Any]:
    return {
        "rt_windows": list(match_config.rt_windows),
        "nce_tolerance": match_config.nce_tolerance,
        "precursor_mz_tolerance": match_config.precursor_mz_tolerance,
        "conflict_tolerance_da": match_config.conflict_tolerance_da,
        "own_unlabeled_keep_prob": match_config.own_unlabeled_keep_prob,
        "same_peptide_unlabeled_keep_prob": match_config.same_peptide_unlabeled_keep_prob,
        "context_unlabeled_keep_prob": match_config.context_unlabeled_keep_prob,
        "unlabeled_count_scale_sigma": match_config.unlabeled_count_scale_sigma,
        "unlabeled_count_scale_min": match_config.unlabeled_count_scale_min,
        "unlabeled_count_scale_max": match_config.unlabeled_count_scale_max,
        "min_unlabeled_peaks": match_config.min_unlabeled_peaks,
        "max_unlabeled_peaks": match_config.max_unlabeled_peaks,
        "noise_dedup_tolerance_da": match_config.noise_dedup_tolerance_da,
        "noise_sampling_temperature": match_config.noise_sampling_temperature,
        "max_same_peptide_donor_attempts": match_config.max_same_peptide_donor_attempts,
        "max_context_donor_attempts": match_config.max_context_donor_attempts,
    }


def _write_summary(
    output_root: Path,
    output_split_name: str,
    split_name: str,
    summary: dict[str, Any],
) -> None:
    summary_name = (
        "observed_noise_summary.json"
        if output_split_name == split_name
        else f"observed_noise_summary_{output_split_name}.json"
    )
    summary_path = output_root / summary_name
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    logger.info("Wrote {}", summary_path)


def _rank_target_candidates(candidates: list[_TargetCandidate]) -> list[_TargetCandidate]:
    by_activation: dict[str, list[_TargetCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_activation[candidate.activation].append(candidate)

    entries: list[tuple[int, float, int, _TargetCandidate]] = []
    for activation_candidates in by_activation.values():
        ranked_activation = sorted(activation_candidates, key=lambda item: (-item.score, item.order))
        for rank, candidate in enumerate(ranked_activation):
            entries.append((rank, -candidate.score, candidate.order, candidate))

    return [candidate for _, _, _, candidate in sorted(entries)]


def _build_augmented_row(  # noqa: PLR0913
    target_row: dict[str, Any],
    donor_index: ObservedNoiseIndex,
    donor_cache: ArrowShardCache,
    rng: np.random.Generator,
    match_config: ObservedNoiseMatchConfig,
    *,
    copy_index: int,
) -> dict[str, Any] | None:
    target_metadata = donor_index.metadata_from_row(target_row)
    target_mzs, _, target_fields = peak_arrays_from_row(target_row)
    target_labeled = labeled_peak_mask(target_fields)
    if not target_labeled.any():
        return None

    original_unlabeled_count = int(np.sum(~target_labeled))
    desired_unlabeled_count, count_scale = sample_desired_unlabeled_count(
        original_unlabeled_count,
        rng,
        match_config,
    )
    backbone_mzs = target_mzs[target_labeled]

    own_pool = extract_unlabeled_noise_pool(
        target_row,
        source=NOISE_SOURCE_OWN,
        keep_prob=match_config.own_unlabeled_keep_prob,
        rng=rng,
        backbone_mzs=backbone_mzs,
        config=match_config,
    )
    candidate_pool = own_pool
    candidate_pool, same_matches = _add_same_peptide_noise(
        target_metadata,
        donor_index,
        donor_cache,
        rng,
        match_config,
        backbone_mzs,
        candidate_pool=candidate_pool,
        desired_unlabeled_count=desired_unlabeled_count,
    )

    context_matches: list[DonorMatch] = []
    context_attempts = 0
    excluded_context_positions: set[int] = set()
    while candidate_pool.size < desired_unlabeled_count and context_attempts < match_config.max_context_donor_attempts:
        match = donor_index.select_donor(
            target_metadata,
            rng,
            match_config,
            excluded_positions=excluded_context_positions,
        )
        if match is None:
            break
        context_attempts += 1
        excluded_context_positions.add(match.index_position)
        donor_row = donor_cache.get_row(
            int(donor_index.shard_ids[match.index_position]),
            int(donor_index.row_offsets[match.index_position]),
        )
        context_pool = extract_unlabeled_noise_pool(
            donor_row,
            source=NOISE_SOURCE_CONTEXT,
            keep_prob=match_config.context_unlabeled_keep_prob,
            rng=rng,
            backbone_mzs=backbone_mzs,
            config=match_config,
        )
        if context_pool.size == 0:
            continue
        context_matches.append(match)
        candidate_pool = merge_noise_pools(
            [candidate_pool, context_pool],
            dedup_tolerance_da=match_config.noise_dedup_tolerance_da,
        )

    final_pool = sample_noise_pool(
        candidate_pool,
        desired_unlabeled_count,
        rng,
        temperature=match_config.noise_sampling_temperature,
    )
    if desired_unlabeled_count > 0 and final_pool.size == 0:
        return None

    augmented = compose_spectrum_with_noise_pool(
        target_row,
        final_pool,
        original_unlabeled_count=original_unlabeled_count,
        desired_unlabeled_count=desired_unlabeled_count,
        count_scale=count_scale,
    )
    if augmented is None:
        return None

    audit_values = _audit_values(
        donor_index,
        augmented,
        same_matches=same_matches,
        context_matches=context_matches,
        context_attempts=context_attempts,
        copy_index=copy_index,
    )
    return augmented_row(target_row, augmented, audit_values)


def _add_same_peptide_noise(  # noqa: PLR0913
    target_metadata: SpectrumMetadata,
    donor_index: ObservedNoiseIndex,
    donor_cache: ArrowShardCache,
    rng: np.random.Generator,
    match_config: ObservedNoiseMatchConfig,
    backbone_mzs: np.ndarray,
    *,
    candidate_pool: NoisePool,
    desired_unlabeled_count: int,
) -> tuple[NoisePool, list[DonorMatch]]:
    excluded_positions: set[int] = set()
    matches: list[DonorMatch] = []
    attempts = 0
    while candidate_pool.size < desired_unlabeled_count and attempts < match_config.max_same_peptide_donor_attempts:
        match = donor_index.select_same_peptide_donor(
            target_metadata,
            rng,
            match_config,
            excluded_positions=excluded_positions,
        )
        if match is None:
            break
        attempts += 1
        excluded_positions.add(match.index_position)
        donor_row = donor_cache.get_row(
            int(donor_index.shard_ids[match.index_position]),
            int(donor_index.row_offsets[match.index_position]),
        )
        pool = extract_unlabeled_noise_pool(
            donor_row,
            source=NOISE_SOURCE_SAME_PEPTIDE,
            keep_prob=match_config.same_peptide_unlabeled_keep_prob,
            rng=rng,
            backbone_mzs=backbone_mzs,
            config=match_config,
        )
        if pool.size > 0:
            matches.append(match)
            candidate_pool = merge_noise_pools(
                [candidate_pool, pool],
                dedup_tolerance_da=match_config.noise_dedup_tolerance_da,
            )
    return candidate_pool, matches


def _audit_values(  # noqa: PLR0913
    donor_index: ObservedNoiseIndex,
    augmented: AugmentedSpectrum,
    *,
    same_matches: list[DonorMatch],
    context_matches: list[DonorMatch],
    context_attempts: int,
    copy_index: int,
) -> dict[str, Any]:
    source_counts = augmented.source_counts
    same_match = same_matches[0] if same_matches else None
    primary_match = same_match if same_match is not None else (context_matches[0] if context_matches else None)
    same_match_levels = ";".join(match.match_level for match in same_matches)
    context_match_levels = ";".join(match.match_level for match in context_matches)
    audit = _empty_audit_values(copy_index=copy_index)
    audit.update(
        {
            "observed_noise_match_level": _combined_match_level(same_matches, context_matches),
            "observed_noise_original_unlabeled_count": int(augmented.original_unlabeled_count),
            "observed_noise_desired_unlabeled_count": int(augmented.desired_unlabeled_count),
            "observed_noise_final_unlabeled_count": int(sum(source_counts.values())),
            "observed_noise_count_scale": float(augmented.count_scale),
            "observed_noise_shortfall": max(
                0,
                int(augmented.desired_unlabeled_count) - int(sum(source_counts.values())),
            ),
            "observed_noise_own_kept_count": int(source_counts["own"]),
            "observed_noise_same_peptide_kept_count": int(source_counts["same_peptide"]),
            "observed_noise_context_kept_count": int(source_counts["context"]),
            "observed_noise_context_attempts": int(context_attempts),
            "observed_noise_same_peptide_donor_count": len(same_matches),
            "observed_noise_same_peptide_match_levels": same_match_levels,
            "observed_noise_context_donor_count": len(context_matches),
            "observed_noise_context_match_levels": context_match_levels,
        }
    )

    if primary_match is not None:
        audit.update(_legacy_donor_fields(donor_index, primary_match))
    if same_match is not None:
        audit.update(_same_peptide_donor_fields(donor_index, same_match))
    return audit


def _empty_audit_values(*, copy_index: int) -> dict[str, Any]:
    return {
        "observed_noise_match_level": "no_noise",
        "observed_noise_donor_raw_name": "",
        "observed_noise_donor_spec_idx": -1,
        "observed_noise_donor_mod_seq_hash": 0,
        "observed_noise_rt_norm_delta": np.nan,
        "observed_noise_nce_delta": np.nan,
        "observed_noise_precursor_mz_delta": np.nan,
        "observed_noise_copy": copy_index,
        "observed_noise_same_peptide_match_level": "",
        "observed_noise_same_peptide_donor_raw_name": "",
        "observed_noise_same_peptide_donor_spec_idx": -1,
        "observed_noise_same_peptide_donor_mod_seq_hash": 0,
        "observed_noise_same_peptide_match_levels": "",
        "observed_noise_same_peptide_donor_count": 0,
        "observed_noise_context_match_levels": "",
        "observed_noise_context_donor_count": 0,
        "observed_noise_original_unlabeled_count": 0,
        "observed_noise_desired_unlabeled_count": 0,
        "observed_noise_final_unlabeled_count": 0,
        "observed_noise_count_scale": np.nan,
        "observed_noise_shortfall": 0,
        "observed_noise_own_kept_count": 0,
        "observed_noise_same_peptide_kept_count": 0,
        "observed_noise_context_kept_count": 0,
        "observed_noise_context_attempts": 0,
    }


def _combined_match_level(same_matches: list[DonorMatch], context_matches: list[DonorMatch]) -> str:
    parts = []
    if same_matches:
        same_level = same_matches[0].match_level
        if len(same_matches) > 1:
            same_level = f"{same_level}:donors={len(same_matches)}"
        parts.append(same_level)
    if context_matches:
        parts.append(f"context_backfill:{len(context_matches)}")
    return "+".join(parts) if parts else "own_only"


def _legacy_donor_fields(donor_index: ObservedNoiseIndex, match: DonorMatch) -> dict[str, Any]:
    position = match.index_position
    return {
        "observed_noise_donor_raw_name": donor_index.raw_values[int(donor_index.raw_codes[position])],
        "observed_noise_donor_spec_idx": int(donor_index.spec_indices[position]),
        "observed_noise_donor_mod_seq_hash": int(donor_index.mod_seq_hashes[position]),
        "observed_noise_rt_norm_delta": float(match.rt_norm_delta),
        "observed_noise_nce_delta": float(match.nce_delta),
        "observed_noise_precursor_mz_delta": float(match.precursor_mz_delta),
    }


def _same_peptide_donor_fields(donor_index: ObservedNoiseIndex, match: DonorMatch) -> dict[str, Any]:
    position = match.index_position
    return {
        "observed_noise_same_peptide_match_level": match.match_level,
        "observed_noise_same_peptide_donor_raw_name": donor_index.raw_values[int(donor_index.raw_codes[position])],
        "observed_noise_same_peptide_donor_spec_idx": int(donor_index.spec_indices[position]),
        "observed_noise_same_peptide_donor_mod_seq_hash": int(donor_index.mod_seq_hashes[position]),
    }


def _original_row_with_audit(target_row: dict[str, Any], *, copy_index: int, match_level: str) -> dict[str, Any]:
    row = dict(target_row)
    audit_values = _empty_audit_values(copy_index=copy_index)
    _, _, target_fields = peak_arrays_from_row(target_row)
    unlabeled_count = int(np.sum(~labeled_peak_mask(target_fields)))
    audit_values.update(
        {
            "observed_noise_match_level": match_level,
            "observed_noise_original_unlabeled_count": unlabeled_count,
            "observed_noise_desired_unlabeled_count": unlabeled_count,
            "observed_noise_final_unlabeled_count": unlabeled_count,
            "observed_noise_count_scale": 1.0,
        }
    )
    row.update(audit_values)
    return row


def _matches_target_trypticity(sequence: str, target_trypticity: str) -> bool:
    if target_trypticity == "all":
        return True
    is_cterm_kr = bool(sequence) and sequence[-1] in {"K", "R"}
    if target_trypticity == "cterm_kr":
        return is_cterm_kr
    if target_trypticity == "cterm_non_kr":
        return not is_cterm_kr
    raise ValueError(f"Unknown target_trypticity={target_trypticity!r}")


def _list_shards(split_dir: Path) -> list[Path]:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")
    shard_paths = sorted(split_dir.glob("data-*-of-*.arrow"))
    if not shard_paths:
        raise FileNotFoundError(f"No Arrow shards found in {split_dir}")
    return shard_paths


def _validate_output(
    input_root: Path,
    output_root: Path,
    *,
    input_split_name: str,
    output_split_name: str,
    overwrite: bool,
) -> None:
    input_split_dir = input_root / input_split_name
    output_split_dir = output_root / output_split_name
    if input_split_dir.resolve() == output_split_dir.resolve():
        raise ValueError("Refusing to write the output split over the input split.")
    if (output_split_dir.exists() or output_split_dir.is_symlink()) and not overwrite:
        raise FileExistsError(f"Output split already exists: {output_split_dir}. Use --overwrite to replace it.")


def _prepare_output(
    input_root: Path,
    output_root: Path,
    *,
    input_split_name: str,
    output_split_name: str,
    overwrite: bool,
) -> None:
    _validate_output(
        input_root,
        output_root,
        input_split_name=input_split_name,
        output_split_name=output_split_name,
        overwrite=overwrite,
    )
    output_split_dir = output_root / output_split_name
    output_root.mkdir(parents=True, exist_ok=True)
    if output_split_dir.exists() or output_split_dir.is_symlink():
        if output_split_dir.is_symlink() or output_split_dir.is_file():
            output_split_dir.unlink()
        else:
            shutil.rmtree(output_split_dir)
    output_split_dir.mkdir(parents=True)


def _write_split_metadata(input_root: Path, output_root: Path, split_name: str, num_examples: int) -> None:
    info_path = input_root / "dataset_info.json"
    if info_path.exists():
        dataset_info = json.loads(info_path.read_text())
    else:
        dataset_info = {"splits": {}}

    dataset_info.setdefault("description", "")
    dataset_info.setdefault("citation", "")
    dataset_info.setdefault("homepage", "")
    dataset_info.setdefault("license", "")
    dataset_info.setdefault("splits", {})
    dataset_info["splits"][split_name] = {
        "name": split_name,
        "num_bytes": 0,
        "num_examples": int(num_examples),
        "dataset_name": None,
    }
    (output_root / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2))
    dataset_dict = {
        "splits": {split: {"num_examples": int(meta["num_examples"])} for split, meta in dataset_info["splits"].items()}
    }
    (output_root / "dataset_dict.json").write_text(json.dumps(dataset_dict, indent=2))


def _symlink_other_splits(
    input_root: Path,
    output_root: Path,
    *,
    output_split_name: str,
) -> None:
    if input_root.resolve() == output_root.resolve():
        return
    for split_dir in input_root.iterdir():
        if not split_dir.is_dir() or split_dir.name == output_split_name:
            continue
        if list(split_dir.glob("data-*-of-*.arrow")):
            target = output_root / split_dir.name
            if target.exists() or target.is_symlink():
                continue
            target.symlink_to(split_dir.resolve())
            logger.info("Symlinked {} -> {}", target, split_dir.resolve())


def _validate_args(  # noqa: PLR0913
    *,
    target_sample_modulus: int,
    target_sample_remainder: int,
    target_trypticity: str,
    target_max_psms_per_mod_seq_charge: int,
    shard_cache_size: int,
    workers: int,
    source_cache_size: int,
    max_index_rows: int | None,
) -> None:
    if target_sample_modulus < 1:
        raise ValueError(f"target_sample_modulus must be >= 1, got {target_sample_modulus}.")
    if not 0 <= target_sample_remainder < target_sample_modulus:
        raise ValueError(
            "target_sample_remainder must satisfy "
            f"0 <= remainder < modulus, got {target_sample_remainder} and {target_sample_modulus}."
        )
    if target_trypticity not in TARGET_TRYPTICITY_CHOICES:
        raise ValueError(f"target_trypticity must be one of {TARGET_TRYPTICITY_CHOICES}, got {target_trypticity}.")
    if target_max_psms_per_mod_seq_charge < 1:
        raise ValueError(f"target_max_psms_per_mod_seq_charge must be >= 1, got {target_max_psms_per_mod_seq_charge}.")
    if shard_cache_size < 1:
        raise ValueError(f"shard_cache_size must be >= 1, got {shard_cache_size}.")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}.")
    if source_cache_size < 1:
        raise ValueError(f"source_cache_size must be >= 1, got {source_cache_size}.")
    if max_index_rows is not None and max_index_rows < 1:
        raise ValueError(f"max_index_rows must be >= 1 when set, got {max_index_rows}.")


def main(  # noqa: PLR0913
    input_root: Path = typer.Option(..., "--input", help="Input Hugging Face dataset root."),
    output_root: Path = typer.Option(..., "--output", help="Output Hugging Face dataset root."),
    target_max_psms_per_mod_seq_charge: int = typer.Option(5, min=1),
    split_name: str = typer.Option("train"),
    output_split_name: str | None = typer.Option(None),
    target_trypticity: str = typer.Option("cterm_non_kr", help="One of: all, cterm_kr, cterm_non_kr."),
    match_config_path: Path | None = typer.Option(None, "--match-config", help="ObservedNoiseMatchConfig JSON."),
    seed: int = typer.Option(13),
    shard_cache_size: int = typer.Option(4, min=1),
    workers: int = typer.Option(1, min=1, help="Output shard ranges generated concurrently."),
    source_cache_size: int = typer.Option(4, min=1, help="Decoded source shards cached per worker."),
    max_index_rows: int | None = typer.Option(None, min=1, help="Development-only donor row cap."),
    overwrite: Annotated[bool, typer.Option()] = False,  # noqa: FBT002
) -> None:
    """Bootstrap rare PSM groups with transplanted observed noise.

    The metadata index covers the full corpus; ``--shard-cache-size`` bounds peak-data memory.
    """
    if match_config_path is None:
        match_config = ObservedNoiseMatchConfig()
    else:
        match_config_values = json.loads(match_config_path.read_text())
        if "rt_windows" in match_config_values:
            match_config_values["rt_windows"] = tuple(match_config_values["rt_windows"])
        match_config = ObservedNoiseMatchConfig(**match_config_values)

    summary = build_observed_noise_dataset(
        input_root,
        output_root,
        split_name=split_name,
        output_split_name=output_split_name,
        seed=seed,
        match_config=match_config,
        shard_cache_size=shard_cache_size,
        workers=workers,
        source_cache_size=source_cache_size,
        max_index_rows=max_index_rows,
        target_trypticity=target_trypticity,
        target_max_psms_per_mod_seq_charge=target_max_psms_per_mod_seq_charge,
        overwrite=overwrite,
    )
    typer.echo(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    typer.run(main)
