"""Build PeptDeep backbone dataset with parallel shard processing.

Run with ``uv run --script`` -- this stage cannot share the main alphanovo environment.
``peptdeep_kontext`` requires ``numpy<2``, which has no wheels for the Python >=3.13 that
alphanovo requires, so the dependencies below are resolved into their own ephemeral env.
Only torch-free ``alphanovo`` modules are imported via the repo root added to
``sys.path``, so alphanovo itself is never installed in this environment.
"""

# /// script
# requires-python = ">=3.10,<3.13"
# # Pinned by commit/version rather than locked: these four determine the predicted
# # backbones this stage writes, so drift here silently changes the training corpus.
# # alphabase in particular was previously tracked as @main, a moving branch.
# dependencies = [
#   "peptdeep_kontext @ git+https://github.com/MannLabs/peptdeep_kontext.git@1bc6ff90fc591f0a7f68451b281494b05adda77b",
#   "alphabase @ git+https://github.com/MannLabs/alphabase.git@9e80cf4775920dbb7276606cd173a17d079553f7",
#   "numpy==1.26.4",
#   "torch==2.13.0",
#   "pandas",
#   "typer==0.24.1",
#   "pyarrow",
#   "loguru",
# ]
# ///

import json
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Annotated, Any

# Repo root on the path so `scripts.peptdeep_kontext_common` resolves when this file is run
# directly (`python scripts/preprocessing/...`), which puts only its own directory on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa
import typer
from loguru import logger
from pyarrow import ipc

from alphanovo.dataset.observed_noise import table_from_rows, write_arrow_stream
from alphanovo.dataset.peptdeep_backbone import (
    BackboneDropoutTable,
    PeptDeepBackboneConfig,
    add_peptdeep_backbone_audit_fields,
    add_unchanged_peptdeep_audit_columns,
    audit_unchanged_peptdeep_row,
    load_backbone_dropout_table,
    replace_backbone_with_peptdeep,
    rng_for_synthetic_copy,
)
from alphanovo.utils.logging import configure_logging
from scripts.peptdeep_kontext_common import (
    build_fragment_mz_matrices,
    make_peptdeep_prediction_fn,
    peptide_support_mask,
)


@dataclass(frozen=True)
class _WorkerTask:
    worker_id: int
    shards: list[tuple[int, Path]]
    output_split_dir: Path
    total_shards: int
    model_root: Path
    context_path: Path
    dropout_table_path: Path
    config: PeptDeepBackboneConfig
    batch_size: int
    seed: int


def _process_shard(  # noqa: PLR0913, PLR0915
    shard_path: Path,
    output_path: Path,
    prediction_fn: Callable[[pd.DataFrame], dict[str, np.ndarray]],
    dropout_table: BackboneDropoutTable,
    config: PeptDeepBackboneConfig,
    seed: int,
    output_schema: pa.Schema,
) -> dict[str, int]:
    with shard_path.open("rb") as f:
        input_table = ipc.open_stream(f).read_all()

    unchanged_indices: list[int] = []
    unchanged_statuses: list[str] = []
    eligible_indices: list[int] = []
    rows = zip(
        input_table.column("observed_noise_match_level").to_pylist(),
        input_table.column("sequence").to_pylist(),
        strict=True,
    )
    for i, (match_level, sequence) in enumerate(rows):
        if match_level == "original":
            unchanged_indices.append(i)
            unchanged_statuses.append("unchanged_original")
        elif str(sequence).endswith(("K", "R")):
            unchanged_indices.append(i)
            unchanged_statuses.append("unchanged_tryptic")
        else:
            eligible_indices.append(i)

    stats: Counter[str] = Counter(unchanged_statuses)

    if not eligible_indices:
        output_table = add_unchanged_peptdeep_audit_columns(input_table, unchanged_statuses)
        write_arrow_stream(output_path, output_table.select(output_schema.names))
        return dict(stats)

    eligible_table = input_table.take(eligible_indices)
    candidate_df = eligible_table.select(
        [
            "sequence",
            "mods",
            "mod_sites",
            "charge",
            "nAA",
            "metadata_project_name",
            "metadata_partition_name",
            "metadata_raw_name",
        ]
    ).to_pandas()
    candidate_df.rename(
        columns={
            "metadata_project_name": "project",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "raw_name",
        },
        inplace=True,
    )
    text_columns = ["sequence", "mods", "mod_sites", "project", "partition", "raw_name"]
    candidate_df[text_columns] = candidate_df[text_columns].fillna("").astype(str)
    row_ids = [f"{shard_path.name}:{index}" for index in eligible_indices]
    candidate_df.insert(0, "row_id", row_ids)

    supported = peptide_support_mask(candidate_df)
    prediction_df = candidate_df.loc[supported]
    predictions = prediction_fn(prediction_df) if not prediction_df.empty else {}
    mz_matrices = build_fragment_mz_matrices(prediction_df) if not prediction_df.empty else {}

    processed_rows: list[dict[str, Any]] = []
    for row, row_id, is_supported in zip(eligible_table.to_pylist(), row_ids, supported, strict=True):
        stats["eligible"] += 1

        if not is_supported:
            processed_rows.append(audit_unchanged_peptdeep_row(row, "unsupported"))
            stats["unsupported"] += 1
            continue

        if row_id not in predictions:
            raise RuntimeError(f"PeptDeep predictions missing for {row_id}.")

        if row_id not in mz_matrices:
            raise RuntimeError(f"AlphaBase fragment m/z values missing for {row_id}.")
        rng = rng_for_synthetic_copy(seed, int(row["spec_idx"]), int(row["observed_noise_copy"]))
        result = replace_backbone_with_peptdeep(
            row,
            predictions[row_id],
            mz_matrices[row_id],
            dropout_table,
            rng,
            config,
        )
        status = str(result["peptdeep_backbone_status"])
        stats[status] += 1
        processed_rows.append(result)

    processed_table = table_from_rows(processed_rows, output_schema)
    unchanged_table = add_unchanged_peptdeep_audit_columns(input_table.take(unchanged_indices), unchanged_statuses)
    unchanged_table = unchanged_table.select(output_schema.names)

    combined = pa.concat_tables([unchanged_table, processed_table])
    original_order = np.argsort(unchanged_indices + eligible_indices)
    output_table = combined.take(pa.array(original_order))

    write_arrow_stream(output_path, output_table)
    return dict(stats)


def _process_worker(task: _WorkerTask) -> dict[str, int]:
    prediction_fn = make_peptdeep_prediction_fn(
        task.model_root,
        task.context_path,
        batch_size=task.batch_size,
    )
    dropout_table = load_backbone_dropout_table(task.dropout_table_path)

    with task.shards[0][1].open("rb") as handle:
        schema = ipc.open_stream(handle).schema
    output_schema = add_peptdeep_backbone_audit_fields(schema)

    total_stats: Counter[str] = Counter()
    t0 = time.perf_counter()

    for batch_idx, (shard_idx, shard_path) in enumerate(task.shards):
        output_path = task.output_split_dir / f"data-{shard_idx:05d}-of-{task.total_shards:05d}.arrow"
        shard_stats = _process_shard(
            shard_path,
            output_path,
            prediction_fn,
            dropout_table,
            task.config,
            task.seed,
            output_schema,
        )
        total_stats.update(shard_stats)

        done = batch_idx + 1
        elapsed = time.perf_counter() - t0
        remaining = (elapsed / done) * (len(task.shards) - done)
        if done <= 2 or done % 16 == 0 or done == len(task.shards):
            logger.info(
                "[worker {}] {}/{} shards ({:.0f}s elapsed, ~{:.0f}s remaining)",
                task.worker_id,
                done,
                len(task.shards),
                elapsed,
                remaining,
            )

    return dict(total_stats)


def build_peptdeep_backbone_dataset(  # noqa: C901, PLR0912, PLR0913, PLR0915
    input_root: Annotated[Path, typer.Option(help="Dataset root containing the input split.")],
    model_root: Annotated[Path, typer.Option(help="PeptDeep Kontext model root.")],
    context_path: Annotated[Path, typer.Option(help="Learned Kontext JSON.")],
    dropout_table: Annotated[Path, typer.Option(help="Loss-aware dropout CSV.")],
    output_root: Annotated[Path | None, typer.Option(help="Output root; defaults to the input root.")] = None,
    input_split_name: Annotated[str, typer.Option()] = "train_baseline_bootstrap_5",
    output_split_name: Annotated[str, typer.Option()] = "train_peptdeep_bootstrap_5",
    conflict_tolerance_da: Annotated[float, typer.Option(min=0.0)] = 0.05,
    min_predicted_intensity: Annotated[float, typer.Option(min=0.0)] = 0.0,
    count_sampling_temperature: Annotated[float, typer.Option(min=0.0)] = 1.0,
    max_backbone_scale: Annotated[float, typer.Option(min=0.0)] = float("inf"),
    batch_size: Annotated[int, typer.Option(min=1)] = 1024,
    seed: Annotated[int, typer.Option()] = 13,
    workers: Annotated[int, typer.Option(min=1)] = 4,
    overwrite: Annotated[bool, typer.Option()] = False,  # noqa: FBT002
) -> dict[str, Any]:
    """Replace synthetic backbones using parallel PeptDeep Kontext workers."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}.")
    output_root = input_root if output_root is None else output_root
    input_split_dir = input_root / input_split_name
    output_split_dir = output_root / output_split_name

    shard_paths = sorted(input_split_dir.glob("data-*-of-*.arrow"))
    if not shard_paths:
        raise FileNotFoundError(f"No Arrow shards in {input_split_dir}.")
    total_shards = len(shard_paths)

    if input_split_dir.resolve() == output_split_dir.resolve():
        raise ValueError("Refusing to write output over input.")
    output_root.mkdir(parents=True, exist_ok=True)
    configure_logging(output_root / f"build_peptdeep_backbone_{output_split_name}.log")
    logger.info("Found {} shards", total_shards)
    if output_split_dir.exists() or output_split_dir.is_symlink():
        if not overwrite:
            raise FileExistsError(f"Output exists: {output_split_dir}. Use --overwrite.")
        if output_split_dir.is_symlink() or output_split_dir.is_file():
            output_split_dir.unlink()
        else:
            shutil.rmtree(output_split_dir)
    output_split_dir.mkdir(parents=True)

    config = PeptDeepBackboneConfig(
        conflict_tolerance_da=conflict_tolerance_da,
        min_predicted_intensity=min_predicted_intensity,
        count_sampling_temperature=count_sampling_temperature,
        max_backbone_scale=max_backbone_scale,
    )
    tasks = []
    workers = min(workers, total_shards)
    for worker_id, indices in enumerate(np.array_split(range(total_shards), workers)):
        shard_indices = indices.tolist()
        tasks.append(
            _WorkerTask(
                worker_id=worker_id,
                shards=[(index, shard_paths[index]) for index in shard_indices],
                output_split_dir=output_split_dir,
                total_shards=total_shards,
                model_root=model_root,
                context_path=context_path,
                dropout_table_path=dropout_table,
                config=config,
                batch_size=batch_size,
                seed=seed,
            )
        )

    t0 = time.perf_counter()
    logger.info("Starting {} workers for {} shards", workers, total_shards)
    with Pool(workers) as pool:
        results = pool.map(_process_worker, tasks)

    total_stats: Counter[str] = Counter()
    for worker_stats in results:
        total_stats.update(worker_stats)

    elapsed = time.perf_counter() - t0
    logger.info("Done in {:.0f}s ({:.1f}s/shard)", elapsed, elapsed / total_shards)
    logger.info("Stats: {}", dict(total_stats))

    status_counts = {key: value for key, value in total_stats.items() if key != "eligible"}
    total_rows = sum(status_counts.values())
    eligible = total_stats.get("eligible", 0)
    unchanged = status_counts.get("unchanged_original", 0) + status_counts.get("unchanged_tryptic", 0)
    outcomes_for_eligible = total_rows - unchanged
    if eligible != outcomes_for_eligible:
        raise RuntimeError(
            f"Eligible rows ({eligible:,}) do not match their recorded outcomes "
            f"({outcomes_for_eligible:,}); the status counters are inconsistent."
        )
    summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "input_split_name": input_split_name,
        "output_split_name": output_split_name,
        "total_rows": total_rows,
        "eligible_rows": eligible,
        "output_shards": total_shards,
        "status_counts": status_counts,
        "dropout_table": str(dropout_table),
        "seed": seed,
        "workers": workers,
        "elapsed_seconds": round(elapsed, 1),
    }

    info_path = input_root / "dataset_info.json"
    if info_path.exists():
        dataset_info = json.loads(info_path.read_text())
    else:
        dataset_info = {"splits": {}}
    dataset_info.setdefault("splits", {})
    dataset_info["splits"][output_split_name] = {
        "name": output_split_name,
        "num_bytes": sum(path.stat().st_size for path in output_split_dir.glob("*.arrow")),
        "num_examples": total_rows,
        "dataset_name": None,
    }
    (output_root / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2))
    (output_root / "dataset_dict.json").write_text(
        json.dumps(
            {"splits": {s: {"num_examples": int(m["num_examples"])} for s, m in dataset_info["splits"].items()}},
            indent=2,
        )
    )

    if input_root.resolve() != output_root.resolve():
        for split_dir in input_root.iterdir():
            if not split_dir.is_dir() or split_dir.name in {input_split_name, output_split_name}:
                continue
            if any(split_dir.glob("data-*-of-*.arrow")):
                target = output_root / split_dir.name
                if not target.exists() and not target.is_symlink():
                    target.symlink_to(split_dir.resolve())

    summary_path = output_root / f"peptdeep_backbone_summary_{output_split_name}.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    logger.info("Wrote {}", summary_path)
    return summary


if __name__ == "__main__":
    typer.run(build_peptdeep_backbone_dataset)
