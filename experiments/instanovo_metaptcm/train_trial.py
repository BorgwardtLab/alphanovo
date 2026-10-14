"""Measure bounded, from-scratch InstaNovo training with its native trainer."""

import glob
import hashlib
import importlib.metadata
import json
import logging
import math
import multiprocessing
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated, Any

import instanovo
import numpy as np
import pyarrow.parquet as pq
import torch
import typer
from accelerate.utils import set_seed
from experiments.instanovo_metaptcm.native_schema import native_boolean_schema
from instanovo.constants import MAX_SEQUENCE_LENGTH
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.transformer.train import TransformerTrainer
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.residues import ResidueSet
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.nn import functional

CONFIG_PATH = Path(__file__).parent / "config" / "trial.yaml"
REQUIRED_COLUMNS = ("sequence", "precursor_mz", "precursor_charge", "mz_array", "intensity_array")
app = typer.Typer(pretty_exceptions_enable=False)


def expand_paths(source: str | list[str] | dict[str, Any]) -> list[Path]:
    """Resolve a bounded collection of Parquet files."""
    sources = list(source.values()) if isinstance(source, dict) else source
    sources = sources if isinstance(sources, list) else [sources]
    paths = sorted(
        {Path(path).resolve() for pattern in sources for path in glob.glob(str(pattern))}
    )
    if not paths:
        raise ValueError(f"No Parquet files matched {source}")
    if any(path.suffix != ".parquet" for path in paths):
        raise ValueError("The trial requires converted native Parquet shards")
    return paths


def file_receipt(path: Path) -> dict[str, Any]:
    """Bind measurement inputs to their bytes and filesystem metadata."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for _ in range((path.stat().st_size // (8 * 1024 * 1024)) + 1):
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def configure(config_path: Path, overrides: dict[str, Any]) -> DictConfig:
    """Load explicit settings without inheriting private upstream dataset paths."""
    config = OmegaConf.load(config_path)
    for key, value in overrides.items():
        if value is not None:
            OmegaConf.update(config, key, value, merge=False)
    config.residues = OmegaConf.load(config.trial.residues_path)
    target_steps = config.trial.warmup_steps + config.trial.measure_steps
    config.training_steps = target_steps + config.trial.max_skipped_steps
    config.validation_interval = config.training_steps + 1
    config.checkpoint_interval = config.training_steps + 1
    config.model_save_folder_path = str(Path(config.trial.output_dir) / "checkpoints")
    config.tb_summarywriter = str(Path(config.trial.output_dir) / "tensorboard") + "/"
    if config.grad_accumulation != 1:
        raise ValueError(
            "This trial counts one optimizer update per successful batch; accumulation must be one"
        )
    if config.resume_checkpoint_path is not None or config.resume_accelerator_state is not None:
        raise ValueError("The trial must start from scratch")
    if config.trial.measure_steps < 2 or config.trial.warmup_steps < 0:
        raise ValueError("At least two measured steps and nonnegative warmup are required")
    if config.training_steps < 2 or config.trial.max_train_seconds <= 0:
        raise ValueError("Training attempts and wall-clock limits must be positive")
    if config.model.max_charge != config.max_charge:
        raise ValueError("Model and dataset charge limits must agree")
    if config.use_neptune:
        raise ValueError("Only local TensorBoard and file logging are permitted")
    forbidden_environment = {"S3_ENDPOINT", "AICHOR_LOGS_PATH", "AICHOR_OUTPUT_PATH"} & set(
        os.environ
    )
    if forbidden_environment:
        raise ValueError(
            f"Remote logging environment must be removed: {sorted(forbidden_environment)}"
        )
    return config


def validation_groups(paths: list[Path]) -> dict[str, str]:
    """Require each validation shard to identify one held-out species."""
    groups = {}
    for path in paths:
        table = pq.read_table(path, columns=["validation_group"])
        values = set(table.column("validation_group").to_pylist())
        if len(values) != 1 or not next(iter(values)):
            raise ValueError(f"Expected one nonempty validation group in {path}")
        group = next(iter(values))
        if group in groups:
            raise ValueError(
                f"Multiple shards for {group}; supply a single validation shard per group"
            )
        groups[group] = str(path)
    return groups


def check_row(
    row: dict[str, Any],
    residue_set: ResidueSet,
    processor: TransformerDataProcessor,
    config: DictConfig,
) -> tuple[int, int, str | None]:
    """Validate labels and preserve native handling of spectra emptied by filters."""
    tokens = residue_set.tokenize(row["sequence"])
    if not tokens or "".join(tokens) != row["sequence"]:
        raise ValueError(f"Tokenizer did not preserve sequence {row['sequence']}")
    if len(tokens) + 2 > MAX_SEQUENCE_LENGTH:
        raise ValueError(f"Sequence exceeds native positional capacity: {len(tokens)} tokens")
    unsupported = set(tokens) - set(residue_set.vocab)
    if unsupported:
        raise ValueError(f"Unsupported tokens {unsupported}")
    if not 1 <= row["precursor_charge"] <= config.max_charge:
        raise ValueError(f"Invalid precursor charge {row['precursor_charge']}")
    if not math.isfinite(row["precursor_mz"]) or row["precursor_mz"] <= 0:
        raise ValueError("Invalid precursor m/z")
    mz = np.asarray(row["mz_array"])
    intensity = np.asarray(row["intensity_array"])
    if mz.ndim != 1 or intensity.ndim != 1 or mz.shape != intensity.shape:
        raise ValueError("Expected matching one-dimensional spectral arrays")
    if not np.isfinite(mz).all() or not np.isfinite(intensity).all():
        raise ValueError("Nonfinite spectral values")
    if len(intensity) and (
        intensity.min() < 0 or not np.isclose(intensity.max(), 1.0, rtol=1e-5, atol=1e-6)
    ):
        raise ValueError("Expected nonnegative max-normalized linear intensities")
    processed = processor.process_row(row)["spectra"]
    if not torch.isfinite(processed).all():
        raise ValueError("Native processing produced nonfinite spectral values")
    reason = dummy_reason(row, config) if (processed[:, 0] == 0).all() else None
    return len(tokens), len(processed), reason


def dummy_reason(row: dict[str, Any], config: DictConfig) -> str:
    """Identify the unchanged native filter that emptied a valid raw spectrum."""
    if len(row["mz_array"]) == 0 and len(row["intensity_array"]) == 0:
        return "empty_input"
    mz = torch.tensor(row["mz_array"])
    intensity = torch.tensor(row["intensity_array"])
    selected = (mz >= config.model.min_mz) & (mz <= config.model.max_mz)
    if not selected.any():
        return "empty_after_mz_range"
    selected &= torch.abs(mz - row["precursor_mz"]) > config.model.remove_precursor_tol
    if not selected.any():
        return "empty_after_precursor_removal"
    selected &= intensity >= config.model.min_intensity
    if not selected.any():
        return "empty_after_intensity_filter"
    return "other_native_dummy"


def record_processing(
    processing: dict[str, Any],
    row: dict[str, Any],
    path: Path,
    file_row: int,
    peaks: int,
    reason: str | None,
) -> None:
    """Count retained processed spectra and bind native dummy cases to source IDs."""
    processing["processed_peak_histogram"][str(peaks)] += 1
    if reason is None:
        return
    processing["native_dummy_count"] += 1
    processing["native_dummy_reason_histogram"][reason] += 1
    identity = {"converted_file": str(path), "converted_row": file_row, "reason": reason}
    for column in (
        "spectrum_id",
        "source_shard",
        "source_row",
        "source_spec_idx",
        "validation_group",
    ):
        if column in row:
            identity[column] = row[column]
    processing["native_dummy_spectra"].append(identity)


def check_shard(path: Path, config_values: dict[str, Any]) -> dict[str, Any]:
    """Audit one shard with bounded CPU threads and inherited network restrictions."""
    torch.set_num_threads(1)
    config = OmegaConf.create(config_values)
    residue_set = ResidueSet(dict(config.residues.residues))
    processor = TransformerDataProcessor(
        residue_set,
        n_peaks=config.model.n_peaks,
        min_mz=config.model.min_mz,
        max_mz=config.model.max_mz,
        min_intensity=config.model.min_intensity,
        remove_precursor_tol=config.model.remove_precursor_tol,
        use_spectrum_utils=False,
    )
    rows, max_tokens, min_peaks, max_peaks = 0, 0, config.model.n_peaks, 0
    processing = {
        "processed_peak_histogram": Counter(),
        "native_dummy_count": 0,
        "native_dummy_reason_histogram": Counter(),
        "native_dummy_spectra": [],
    }
    parquet = pq.ParquetFile(path)
    missing = set(REQUIRED_COLUMNS) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing columns {missing} in {path}")
    with native_boolean_schema():
        SpectrumDataFrame._get_unified_schema([str(path)])
    provenance = {
        "spectrum_id",
        "source_shard",
        "source_row",
        "source_spec_idx",
        "validation_group",
    }
    columns = list(REQUIRED_COLUMNS) + sorted(provenance & set(parquet.schema_arrow.names))
    for batch in parquet.iter_batches(batch_size=2048, columns=columns):
        for row in batch.to_pylist():
            try:
                tokens, peaks, reason = check_row(row, residue_set, processor, config)
            except ValueError as error:
                raise ValueError(f"{path}, row {rows}: {error}") from error
            record_processing(processing, row, path, rows, peaks, reason)
            rows += 1
            max_tokens, min_peaks, max_peaks = (
                max(max_tokens, tokens),
                min(min_peaks, peaks),
                max(max_peaks, peaks),
            )
    return {
        "rows": rows,
        "max_sequence_tokens": max_tokens,
        "min_processed_peaks": min_peaks,
        "max_processed_peaks": max_peaks,
        "files": [file_receipt(path)],
        **processing,
    }


def check_shards(paths: list[Path], config: DictConfig) -> dict[str, Any]:
    """Inspect independent shards concurrently and aggregate deterministic receipts."""
    workers = min(config.num_workers, len(paths), len(os.sched_getaffinity(0)))
    values = OmegaConf.to_container(config, resolve=True)
    started = time.perf_counter()
    # Fork preserves the local-only audit hook installed before scientific imports.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(check_shard, paths, [values] * len(paths)))
    processing = {
        "processed_peak_histogram": Counter(),
        "native_dummy_count": 0,
        "native_dummy_reason_histogram": Counter(),
        "native_dummy_spectra": [],
    }
    receipts = []
    for result in results:
        processing["processed_peak_histogram"].update(result["processed_peak_histogram"])
        processing["native_dummy_reason_histogram"].update(result["native_dummy_reason_histogram"])
        processing["native_dummy_count"] += result["native_dummy_count"]
        processing["native_dummy_spectra"].extend(result["native_dummy_spectra"])
        receipts.extend(result["files"])
    rows = sum(result["rows"] for result in results)
    if rows < config.train_batch_size:
        raise ValueError("Selected rows must fill at least one training batch")
    elapsed = time.perf_counter() - started
    return {
        "rows": rows,
        "max_sequence_tokens": max(result["max_sequence_tokens"] for result in results),
        "min_processed_peaks": min(result["min_processed_peaks"] for result in results),
        "max_processed_peaks": max(result["max_processed_peaks"] for result in results),
        "files": receipts,
        "audit_workers": workers,
        "audit_wall_seconds": elapsed,
        "audit_rows_per_second": rows / elapsed,
        "full_training_audit_wall_hours": config.trial.full_training_rows / (rows / elapsed) / 3600,
        **processing,
    }


def config_fingerprint(config: DictConfig) -> str:
    """Identify settings that define vocabulary coverage and spectral processing."""
    content = {
        "model": OmegaConf.to_container(config.model),
        "max_charge": config.max_charge,
        "residues": OmegaConf.to_container(config.residues),
        "version": config.trial.instanovo_version,
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def selected_paths(config: DictConfig) -> tuple[list[Path], list[Path]]:
    """Expand paths while allowing scalar, list, and grouped YAML values."""
    train_source = config.dataset.train_path
    valid_source = config.dataset.valid_path
    train_source = (
        OmegaConf.to_container(train_source) if OmegaConf.is_config(train_source) else train_source
    )
    valid_source = (
        OmegaConf.to_container(valid_source) if OmegaConf.is_config(valid_source) else valid_source
    )
    return expand_paths(train_source), expand_paths(valid_source)


def preflight(config: DictConfig) -> dict[str, Any]:
    """Validate input identity, vocabulary coverage, and native processing."""
    if instanovo.__version__ != config.trial.instanovo_version:
        raise ValueError(
            f"Expected InstaNovo {config.trial.instanovo_version}, got {instanovo.__version__}"
        )
    train_paths, valid_paths = selected_paths(config)
    if set(train_paths) & set(valid_paths):
        raise ValueError("Training and validation inputs overlap")
    config.dataset.valid_path = validation_groups(valid_paths)
    config.dataset.train_path = [str(path) for path in train_paths]
    started = time.perf_counter()
    result = {
        "training": check_shards(train_paths, config),
        "validation": check_shards(valid_paths, config),
        "residues": file_receipt(Path(config.trial.residues_path)),
        "preprocessing": "max-normalized linear inputs; native InstaNovo torch processor",
        "instanovo_version": instanovo.__version__,
        "instanovo_source": instanovo.__file__,
        "config_fingerprint": config_fingerprint(config),
    }
    result["wall_seconds"] = time.perf_counter() - started
    result["validation_groups"] = dict(config.dataset.valid_path)
    return result


def load_preflight(path: Path, config: DictConfig) -> dict[str, Any]:
    """Reuse CPU processing checks only after verifying inputs and settings."""
    receipt = json.loads(path.read_text())
    if config_fingerprint(config) != receipt["config_fingerprint"]:
        raise ValueError("Preflight settings no longer match the vocabulary and processor")
    if instanovo.__version__ != receipt["instanovo_version"]:
        raise ValueError("Preflight package version changed")
    train_paths, valid_paths = selected_paths(config)
    for split, paths in (("training", train_paths), ("validation", valid_paths)):
        if [str(path) for path in paths] != [item["path"] for item in receipt[split]["files"]]:
            raise ValueError(f"Preflight {split} input paths changed")
        for expected in receipt[split]["files"]:
            if file_receipt(Path(expected["path"])) != expected:
                raise ValueError(f"Preflight input changed: {expected['path']}")
    if file_receipt(Path(config.trial.residues_path)) != receipt["residues"]:
        raise ValueError("Preflight residue vocabulary changed")
    if receipt["training"]["rows"] < config.train_batch_size:
        raise ValueError("Cached training inputs cannot fill the requested batch")
    config.dataset.train_path = [str(path) for path in train_paths]
    config.dataset.valid_path = receipt["validation_groups"]
    return receipt


def synchronize(device: torch.device) -> None:
    """Synchronize only phase boundaries, preserving normal asynchronous execution."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def throughput_windows(
    observations: list[dict[str, Any]], started_seconds: float
) -> dict[str, Any]:
    """Expose throughput variability across bounded successful-update windows."""
    successes = [item for item in observations if item["optimizer_update_applied"]]
    windows = []
    window_size = 25
    for first in range(0, len(successes), window_size):
        updates = successes[first : first + window_size]
        finished = updates[-1]["update_wall_seconds"]
        elapsed = finished - started_seconds
        if elapsed <= 0:
            raise RuntimeError("A training timing window has nonpositive duration")
        examples = sum(item["examples"] for item in updates)
        windows.append(
            {
                "optimizer_updates": len(updates),
                "seconds": elapsed,
                "examples_per_second": examples / elapsed,
            }
        )
        started_seconds = finished
    rates = [item["examples_per_second"] for item in windows]
    if not rates:
        raise RuntimeError("No successful optimizer steps were measured")
    return {
        "windows": windows,
        "examples_per_second_mean": statistics.mean(rates),
        "examples_per_second_std": statistics.stdev(rates) if len(rates) > 1 else 0.0,
    }


class TrialTrainer(TransformerTrainer):
    """Keep native optimization while measuring successful optimizer updates."""

    def __init__(self, config: DictConfig) -> None:
        self.observations = []
        self.successful_updates = 0
        self.measured_start = None
        self.measured_end = None
        self.training_start = None
        self.checkpoint_seconds = 0.0
        self.warmup_peak_allocated = 0
        self.warmup_peak_reserved = 0
        super().__init__(config)
        if self.accelerator.num_processes != 1:
            raise ValueError("Measured compute projections require a single GPU")

    def load_datasets(self) -> tuple[Any, Any, int, int]:
        """Preserve the converter's species column without adding it twice."""
        grouped_paths = self.config.dataset.valid_path
        self.config.dataset.valid_path = list(grouped_paths.values())
        try:
            with native_boolean_schema():
                result = super().load_datasets()
        finally:
            self.config.dataset.valid_path = grouped_paths
        self.using_validation_groups = True
        return result

    def setup_optimizer(self) -> torch.optim.Optimizer:
        """Count actual Adam updates, excluding mixed-precision scaler skips."""
        optimizer = super().setup_optimizer()
        optimizer.register_step_post_hook(self.record_optimizer_step)
        return optimizer

    def record_optimizer_step(
        self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        """Stop the native loop after the requested successful update count."""
        self.successful_updates += 1
        self.observations[-1]["optimizer_update_applied"] = True
        target = self.config.trial.warmup_steps + self.config.trial.measure_steps
        if self.successful_updates == self.config.trial.warmup_steps:
            self.begin_measurement()
        if self.successful_updates == target:
            synchronize(self.accelerator.device)
            self.measured_end = time.perf_counter()
            self.total_steps = self.global_step + 1
            self.steps_per_checkpoint = self.total_steps
        completed = self.measured_end if self.successful_updates == target else time.perf_counter()
        self.observations[-1]["update_wall_seconds"] = completed - self.training_start
        if (
            self.successful_updates % self.config.trial.progress_interval == 0
            or self.successful_updates == target
        ):
            record = {
                "optimizer_updates": self.successful_updates,
                "attempted_batches": self.global_step + 1,
                "train_loss": self.observations[-1]["loss"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": time.perf_counter() - self.training_start,
                "gpu_allocated_bytes": torch.cuda.memory_allocated(),
                "gpu_reserved_bytes": torch.cuda.memory_reserved(),
            }
            with (Path(self.config.trial.output_dir) / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")

    def forward(self, batch: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Record training losses while preserving the native forward pass."""
        training = torch.is_grad_enabled() and self.model.training
        if (
            training
            and time.perf_counter() - self.training_start > self.config.trial.max_train_seconds
        ):
            raise TimeoutError("Training exceeded the configured wall-clock limit")
        entered = time.perf_counter()
        loss, components = super().forward(batch)
        if training:
            self.observations.append(
                {
                    "attempt": self.global_step + 1,
                    "loss": float(loss.detach()),
                    "examples": len(batch["spectra"]),
                    "successful_updates_before": self.successful_updates,
                    "optimizer_update_applied": False,
                    "wall_seconds": entered - self.training_start,
                }
            )
        return loss, components

    def begin_measurement(self) -> None:
        """Include the first measured batch's loading after completed optimizer warmup."""
        if self.measured_start is not None:
            raise RuntimeError("Training throughput measurement already started")
        synchronize(self.accelerator.device)
        self.warmup_peak_allocated = torch.cuda.max_memory_allocated(self.accelerator.device)
        self.warmup_peak_reserved = torch.cuda.max_memory_reserved(self.accelerator.device)
        torch.cuda.reset_peak_memory_stats(self.accelerator.device)
        self.measured_start = time.perf_counter()

    def save_model(self, is_best_checkpoint: bool = False) -> None:
        """Measure serialization separately from training throughput."""
        synchronize(self.accelerator.device)
        started = time.perf_counter()
        super().save_model(is_best_checkpoint)
        self.checkpoint_seconds += time.perf_counter() - started

    def run_training(self) -> dict[str, Any]:
        """Execute the authentic bounded native training loop."""
        if self.accelerator.device.type != "cuda":
            raise ValueError("Throughput measurement requires a CUDA accelerator")
        synchronize(self.accelerator.device)
        torch.cuda.reset_peak_memory_stats(self.accelerator.device)
        initial_head = self.accelerator.unwrap_model(self.model).head.weight.detach().clone()
        self.training_start = time.perf_counter()
        if self.config.trial.warmup_steps == 0:
            self.begin_measurement()
        super().train()
        synchronize(self.accelerator.device)
        finished = time.perf_counter()
        target = self.config.trial.warmup_steps + self.config.trial.measure_steps
        if (
            self.successful_updates != target
            or self.measured_start is None
            or self.measured_end is None
        ):
            raise RuntimeError(
                f"Only {self.successful_updates}/{target} successful optimizer updates completed"
            )
        update_norm = float(
            torch.linalg.vector_norm(
                self.accelerator.unwrap_model(self.model).head.weight.detach() - initial_head
            )
        )
        if not math.isfinite(update_norm) or update_norm <= 0:
            raise RuntimeError("Model parameters did not receive finite optimizer updates")
        measured = [
            item
            for item in self.observations
            if item["successful_updates_before"] >= self.config.trial.warmup_steps
        ]
        seconds = self.measured_end - self.measured_start
        examples = sum(item["examples"] for item in measured if item["optimizer_update_applied"])
        losses = [item["loss"] for item in self.observations]
        window = min(25, len(losses) // 2)
        return {
            "attempted_batches": self.global_step,
            "successful_optimizer_updates": self.successful_updates,
            "skipped_optimizer_updates": self.global_step - self.successful_updates,
            "warmup_optimizer_updates": self.config.trial.warmup_steps,
            "measured_optimizer_updates": self.config.trial.measure_steps,
            "measured_examples": examples,
            "measured_attempted_batches": len(measured),
            "measured_processed_examples": sum(item["examples"] for item in measured),
            "measured_seconds_including_checkpoint": finished - self.measured_start,
            "measured_training_seconds": seconds,
            "examples_per_second": examples / seconds,
            "training_wall_seconds": finished - self.training_start,
            "training_epilogue_seconds": finished - self.measured_end,
            "checkpoint_seconds": self.checkpoint_seconds,
            "head_parameter_update_l2": update_norm,
            "loss_first_window_mean": statistics.mean(losses[:window]),
            "loss_last_window_mean": statistics.mean(losses[-window:]),
            "loss_window_batches": window,
            "losses_finite": all(math.isfinite(loss) for loss in losses),
            "observations": self.observations,
            "throughput_windows": throughput_windows(
                measured, self.measured_start - self.training_start
            ),
            "peak_allocated_bytes": max(
                self.warmup_peak_allocated, torch.cuda.max_memory_allocated()
            ),
            "peak_reserved_bytes": max(self.warmup_peak_reserved, torch.cuda.max_memory_reserved()),
        }


def validate_loss(trainer: TrialTrainer) -> dict[str, Any]:
    """Measure held-out token loss per species without autoregressive decoding."""
    trainer.model.eval()
    sums, token_counts, batch_counts = defaultdict(float), defaultdict(int), defaultdict(int)
    group_names = set(trainer.config.dataset.valid_path)
    limit = trainer.config.trial.validation_batches_per_group
    synchronize(trainer.accelerator.device)
    started = time.perf_counter()
    with torch.no_grad(), trainer.accelerator.autocast():
        for batch in trainer.valid_dataloader:
            groups = batch["validation_group"]
            active = {group for group in groups if batch_counts[group] < limit}
            if active:
                logits = trainer.model(
                    x=batch["spectra"],
                    p=batch["precursors"],
                    y=batch["peptides"],
                    x_mask=batch["spectra_mask"],
                    y_mask=batch["peptides_mask"],
                )[:, :-1]
                losses = functional.cross_entropy(
                    logits.transpose(1, 2),
                    batch["peptides"],
                    ignore_index=trainer.residue_set.PAD_INDEX,
                    reduction="none",
                )
                for group in active:
                    selected = torch.tensor(
                        [name == group for name in groups], device=logits.device
                    )
                    sums[group] += float(losses[selected].sum())
                    token_counts[group] += int(
                        (batch["peptides"][selected] != trainer.residue_set.PAD_INDEX).sum()
                    )
                    batch_counts[group] += 1
            if all(batch_counts[group] >= limit for group in group_names):
                break
    synchronize(trainer.accelerator.device)
    if any(token_counts[group] == 0 for group in group_names):
        raise RuntimeError("At least one validation group produced no loss observations")
    result = {
        group: {
            "loss": sums[group] / token_counts[group],
            "tokens": token_counts[group],
            "batches": batch_counts[group],
        }
        for group in sorted(group_names)
    }
    if not all(math.isfinite(record["loss"]) for record in result.values()):
        raise RuntimeError("Validation loss is not finite")
    return {"groups": result, "wall_seconds": time.perf_counter() - started}


def compute_budget(training: dict[str, Any], config: DictConfig) -> dict[str, Any]:
    """Project single-GPU training time from measured example throughput."""
    rate = training["examples_per_second"]
    rows = config.trial.full_training_rows
    if rate <= 0 or rows <= 0:
        raise ValueError("Positive throughput and corpus size are required")
    return {
        "scope": "one GPU; training only; validation, checkpointing, and scaling excluded",
        "full_training_rows": rows,
        "hours_per_epoch": rows / rate / 3600,
        "hours_for_5_epochs": 5 * rows / rate / 3600,
        "hours_for_10_epochs": 10 * rows / rate / 3600,
        "stock_schedule_steps": config.trial.stock_training_steps,
        "stock_schedule_batch_size": config.trial.stock_batch_size,
        "stock_schedule_hours": config.trial.stock_training_steps
        * config.trial.stock_batch_size
        / rate
        / 3600,
    }


def write_json(path: Path, content: dict[str, Any]) -> None:
    """Persist a readable receipt using strict JSON numeric values."""
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def run_trial(config: DictConfig, receipt: dict[str, Any]) -> dict[str, Any]:
    """Time setup, held-out validation, optimization, and checkpoint output."""
    if not torch.cuda.is_available():
        raise RuntimeError("GPU training requires CUDA; use --preflight-only on the login node")
    set_seed(config.seed, device_specific=False)
    (Path(config.trial.output_dir) / "progress.jsonl").write_text("")
    started = time.perf_counter()
    trainer = TrialTrainer(config)
    setup_seconds = time.perf_counter() - started
    expected_train = receipt["training"]["rows"]
    expected_valid = receipt["validation"]["rows"]
    if len(trainer._train_sdf) != expected_train or len(trainer.valid_dataset) != expected_valid:
        raise RuntimeError("Upstream silently changed the selected dataset row counts")
    try:
        before = validate_loss(trainer)
        training = trainer.run_training()
        after = validate_loss(trainer)
        checkpoint = Path(config.model_save_folder_path) / "model_latest.ckpt"
        if not checkpoint.is_file():
            raise RuntimeError("Native final checkpoint was not saved")
        return {
            "status": "complete",
            "initialization_seconds": setup_seconds,
            "validation_before": before,
            "validation_after": after,
            "training": training,
            "compute_budget": compute_budget(training, config),
            "checkpoint": file_receipt(checkpoint),
            "gpu": torch.cuda.get_device_name(trainer.accelerator.device),
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(
                trainer.accelerator.device
            ).total_memory,
            "train_batch_size": config.train_batch_size,
            "selected_training_rows": expected_train,
            "selected_validation_rows": expected_valid,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "package_versions": {
                name: importlib.metadata.version(name)
                for name in ("instanovo", "accelerate", "datasets", "numpy")
            },
        }
    finally:
        if trainer.sw is not None:
            trainer.sw.flush()
            trainer.sw.close()
        trainer.accelerator.end_training()


@app.command()
def main(
    config_path: Annotated[Path, typer.Option("--config", exists=True)] = CONFIG_PATH,
    train_path: Annotated[str | None, typer.Option()] = None,
    valid_path: Annotated[str | None, typer.Option()] = None,
    residues_path: Annotated[Path | None, typer.Option(exists=True)] = None,
    output_dir: Annotated[Path | None, typer.Option()] = None,
    batch_size: Annotated[int | None, typer.Option(min=1)] = None,
    warmup_steps: Annotated[int | None, typer.Option(min=0)] = None,
    measure_steps: Annotated[int | None, typer.Option(min=2)] = None,
    num_workers: Annotated[int | None, typer.Option(min=1)] = None,
    max_train_seconds: Annotated[float | None, typer.Option(min=1)] = None,
    preflight_receipt: Annotated[Path | None, typer.Option(exists=True)] = None,
    preflight_only: Annotated[bool, typer.Option()] = False,
) -> None:
    """Validate native inputs or run a measured single-GPU scratch trial."""
    started = time.perf_counter()
    overrides = {
        "dataset.train_path": train_path,
        "dataset.valid_path": valid_path,
        "trial.residues_path": str(residues_path) if residues_path is not None else None,
        "trial.output_dir": str(output_dir) if output_dir is not None else None,
        "train_batch_size": batch_size,
        "trial.warmup_steps": warmup_steps,
        "trial.measure_steps": measure_steps,
        "num_workers": num_workers,
        "trial.max_train_seconds": max_train_seconds,
    }
    config = configure(config_path, overrides)
    output = Path(config.trial.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    logger.add(output / "trial.log", level="INFO")
    logging.getLogger("numba").setLevel(logging.WARNING)
    logger.info("Checking pinned package, spectral inputs, and PTM coverage")
    receipt = (
        preflight(config)
        if preflight_receipt is None
        else load_preflight(preflight_receipt, config)
    )
    write_json(output / "preflight.json", receipt)
    OmegaConf.save(config, output / "resolved_config.yaml")
    logger.info(
        "Preflight passed: {} training rows and {} validation rows",
        receipt["training"]["rows"],
        receipt["validation"]["rows"],
    )
    if preflight_only:
        return
    summary = {
        "status": "failed",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "preflight": receipt,
        "command": sys.argv,
    }
    try:
        summary.update(run_trial(config, receipt))
        logger.info(
            "Measured throughput: {:.2f} examples/s", summary["training"]["examples_per_second"]
        )
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary["total_wall_seconds"] = time.perf_counter() - started
        write_json(output / "summary.json", summary)


if __name__ == "__main__":
    app()
