"""Batch orchestration for direct full-model pseudo-label fine-tuning."""

import itertools
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from omegaconf import OmegaConf

from alphanovo.fasta import FastaIndex
from alphanovo.runtime import ModelController
from alphanovo.tto.batch import (
    BatchManifest,
    _balanced_injection_batches,
    _cached_adaptation_batches,
    _change_metrics,
    _export_adapted_speclib,
)
from alphanovo.tto.full_finetune import (
    FullFineTuneConfig,
    FullFineTuneResult,
    fine_tune_full_model,
    load_full_finetune_state,
)
from alphanovo.tto.workflow import (
    _decode_top_predictions,
    _fasta_map_stats,
    _json_dump,
    _load_prediction_speclib_baseline,
    _log_sink,
    _resolve_config,
)

FULL_FINETUNE_RATE_PAIRS = ((1e-6, 3e-7), (1e-5, 3e-6), (1e-4, 3e-5))
FULL_FINETUNE_UPDATES = (10, 30, 100)
FULL_FINETUNE_LOSSES = ("ce_composition", "full")
FULL_FINETUNE_EPOCH_CHECKPOINTS = (0.5, 1.0, 2.0, 5.0)


def full_finetune_pilot_configs() -> list[FullFineTuneConfig]:
    """Return the fixed 18-configuration full-fine-tuning grid.

    Returns
    -------
    list[FullFineTuneConfig]
        Paired-rate, update-budget, and loss cross product.
    """
    return [
        FullFineTuneConfig(
            muon_learning_rate=muon_lr,
            adamw_learning_rate=adamw_lr,
            updates=updates,
            loss_variant=loss_variant,
        )
        for (muon_lr, adamw_lr), updates, loss_variant in itertools.product(
            FULL_FINETUNE_RATE_PAIRS,
            FULL_FINETUNE_UPDATES,
            FULL_FINETUNE_LOSSES,
        )
    ]


def write_full_finetune_grid(path: Path) -> None:
    """Write the resolved 18-arm screen grid.

    Parameters
    ----------
    path : pathlib.Path
        Destination CSV path.
    """
    rows = [
        {"index": index, "name": f"config_{index:02d}", **config.to_dict()}
        for index, config in enumerate(full_finetune_pilot_configs())
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _pilot_config(index: int) -> FullFineTuneConfig:
    configs = full_finetune_pilot_configs()
    if index < 0 or index >= len(configs):
        raise IndexError(f"Configuration index must be in [0, {len(configs) - 1}], got {index}.")
    return configs[index]


def _load_model_and_data(
    manifest: BatchManifest,
    input_path: Path,
) -> tuple[Any, ModelController, Any, torch.device]:
    config = _resolve_config(manifest.checkpoint, input_path, list(manifest.overrides))
    controller = ModelController(config)
    controller.initialize_model(load_weights=True)
    controller.initialize_data_module(test_paths=str(input_path))
    controller.datamodule.setup(stage="test")
    model = controller.model
    device = torch.device("cuda" if config.compute.accelerator == "gpu" and torch.cuda.is_available() else "cpu")
    model.to(device)
    return config, controller, model, device


def _full_finetune_batches(  # noqa: PLR0913
    manifest: BatchManifest,
    cache_dir: Path,
    model: Any,
    collate_fn: Any,
    config: FullFineTuneConfig,
    *,
    held_out_name: str | None,
) -> tuple[dict[str, list[tuple[dict, torch.Tensor]]], list[tuple[dict, torch.Tensor]]]:
    per_injection = {
        injection.name: _cached_adaptation_batches(
            cache_dir / injection.name / "support_examples.pt",
            model,
            collate_fn,
            config.micro_batch_size,
            score_threshold=0.9,
            max_spectra_per_peptide=5,
            drop_last=True,
        )
        for injection in manifest.injections
        if injection.name != held_out_name
    }
    return per_injection, _balanced_injection_batches(per_injection)


def _optimization_metrics(result: FullFineTuneResult) -> dict:
    return asdict(result)


def _screen_output_dir(
    output_root: Path,
    held_out_name: str,
    config_index: int,
) -> Path:
    return output_root / "folds" / f"held_out_{held_out_name}" / f"config_{config_index:02d}"


def run_cached_full_finetune_config(
    manifest: BatchManifest,
    held_out_name: str,
    output_root: Path,
    cache_dir: Path,
    config_index: int,
) -> dict:
    """Fine-tune a fresh checkpoint and evaluate one held-out condition.

    Screening never writes a model or optimizer state. Every invocation creates
    a new controller and loads checkpoint weights before any update.

    Parameters
    ----------
    manifest : BatchManifest
        Checkpoint, FASTA, and injection inputs.
    held_out_name : str
        Injection excluded from pseudo-label fitting.
    output_root : pathlib.Path
        Root for held-out screen artifacts.
    cache_dir : pathlib.Path
        Existing broad support cache.
    config_index : int
        Fixed 18-arm grid index.
    Returns
    -------
    dict
        Predictions, optimization diagnostics, and FASTA-map metrics.
    """
    injection_by_name = {injection.name: injection for injection in manifest.injections}
    if held_out_name not in injection_by_name:
        raise KeyError(f"Unknown held-out injection {held_out_name!r}.")
    pilot_config = _pilot_config(config_index)
    held_out = injection_by_name[held_out_name]
    output_dir = _screen_output_dir(output_root, held_out_name, config_index)
    output_dir.mkdir(parents=True, exist_ok=True)

    with _log_sink(output_dir / "full_finetune.log"):
        started = time.perf_counter()
        resolved, controller, model, _device = _load_model_and_data(
            manifest,
            held_out.source_hdf,
        )
        dataset = controller.datamodule.test_dataset
        loader = controller.datamodule.predict_dataloader()
        baseline, baseline_bags = _load_prediction_speclib_baseline(
            model.alphabet,
            held_out.self_label_speclib,
            dataset,
            score_override_path=held_out.self_label_speclib.parent / "adapted_predictions.csv",
        )
        per_injection, balanced_batches = _full_finetune_batches(
            manifest,
            cache_dir,
            model,
            controller.datamodule.collate_fn,
            pilot_config,
            held_out_name=held_out_name,
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        optimization = fine_tune_full_model(model, balanced_batches, pilot_config)
        adapted = _decode_top_predictions(model, loader, None, collect_spectra=False)

        pd.DataFrame(baseline.rows).to_csv(output_dir / "baseline_predictions.csv", index=False)
        pd.DataFrame(adapted.rows).to_csv(output_dir / "adapted_predictions.csv", index=False)
        adapted_bags = _export_adapted_speclib(output_dir, model, dataset, adapted)
        fasta_index = FastaIndex.from_path(manifest.fasta)
        held_out_summary = json.loads((cache_dir / held_out_name / "summary.json").read_text(encoding="utf-8"))
        metrics = {
            "index": config_index,
            "mode": "held_out_full_finetune",
            "held_out": held_out_name,
            "checkpoint": str(manifest.checkpoint),
            "training_injections": list(per_injection),
            "support_score_threshold": 0.9,
            "max_spectra_per_peptide": 5,
            "pif_filter": None,
            "parameter_count": parameter_count,
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            "balanced_micro_batches": len(balanced_batches),
            "per_injection_micro_batches": {name: len(batches) for name, batches in per_injection.items()},
            "fine_tuning": pilot_config.to_dict(),
            "optimization": _optimization_metrics(optimization),
            "runtime_seconds": time.perf_counter() - started,
            "held_out_support_count": held_out_summary["support_count"],
            "held_out_support_peptide_count": held_out_summary["support_peptide_count"],
            "prediction_changes": _change_metrics(baseline, adapted),
            "baseline_fasta_map": _fasta_map_stats(
                baseline.rows,
                baseline.predictions,
                baseline_bags,
                fasta_index,
                model.alphabet,
            ),
            "adapted_fasta_map": _fasta_map_stats(
                adapted.rows,
                adapted.predictions,
                adapted_bags,
                fasta_index,
                model.alphabet,
            ),
        }
        _json_dump(output_dir / "metrics.json", metrics)
        _json_dump(output_dir / "pilot_config.json", pilot_config.to_dict())
        (output_dir / "resolved_config.yaml").write_text(
            OmegaConf.to_yaml(resolved, resolve=True),
            encoding="utf-8",
        )
        return metrics


def full_finetune_epoch_updates(
    balanced_micro_batches: int,
    gradient_accumulation_steps: int = 1,
) -> dict[float, int]:
    """Map fixed epoch checkpoints to optimizer update counts.

    Parameters
    ----------
    balanced_micro_batches : int
        Full micro-batches in one injection-balanced support traversal.
    gradient_accumulation_steps : int
        Micro-batches consumed by each optimizer update.

    Returns
    -------
    dict[float, int]
        Epoch checkpoints mapped to cumulative one-based optimizer updates.
    """
    if balanced_micro_batches <= 0:
        raise ValueError("balanced_micro_batches must be positive.")
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive.")
    return {
        epochs: math.ceil(epochs * balanced_micro_batches / gradient_accumulation_steps)
        for epochs in FULL_FINETUNE_EPOCH_CHECKPOINTS
    }


def fit_cached_full_finetune_epochs(
    manifest: BatchManifest,
    held_out_name: str,
    output_root: Path,
    cache_dir: Path,
) -> dict:
    """Fit one continuous lower-rate trajectory and save epoch snapshots.

    The eligible support cache, injection balancing, loss, and seed match
    configuration 10. This function performs no held-out decoding.

    Parameters
    ----------
    manifest : BatchManifest
        Checkpoint, FASTA, and injection inputs.
    held_out_name : str
        Injection excluded from pseudo-label fitting.
    output_root : pathlib.Path
        Root for epoch-scaling artifacts.
    cache_dir : pathlib.Path
        Existing broad support cache.

    Returns
    -------
    dict
        Fit metadata and one saved model state per epoch checkpoint.
    """
    injection_by_name = {injection.name: injection for injection in manifest.injections}
    if held_out_name not in injection_by_name:
        raise KeyError(f"Unknown held-out injection {held_out_name!r}.")
    held_out = injection_by_name[held_out_name]
    trajectory_root = output_root / "folds" / f"held_out_{held_out_name}"
    trajectory_root.mkdir(parents=True, exist_ok=True)

    with _log_sink(trajectory_root / "full_finetune_epoch_fit.log"):
        started = time.perf_counter()
        resolved, controller, model, _device = _load_model_and_data(
            manifest,
            held_out.source_hdf,
        )
        base_config = _pilot_config(10)
        per_injection, balanced_batches = _full_finetune_batches(
            manifest,
            cache_dir,
            model,
            controller.datamodule.collate_fn,
            base_config,
            held_out_name=held_out_name,
        )
        updates_by_epoch = full_finetune_epoch_updates(
            len(balanced_batches),
            base_config.gradient_accumulation_steps,
        )
        checkpoint_updates = tuple(updates_by_epoch.values())
        if len(checkpoint_updates) != len(set(checkpoint_updates)):
            raise ValueError("Epoch checkpoints collapse to duplicate update counts.")
        trajectory_config = replace(base_config, updates=checkpoint_updates[-1])
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameter_count = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        epoch_by_update = {updates: epochs for epochs, updates in updates_by_epoch.items()}
        snapshots: list[dict] = []

        def save_checkpoint(completed_updates: int, optimization: FullFineTuneResult) -> None:
            epochs = epoch_by_update[completed_updates]
            epoch_label = f"{epochs:g}".replace(".", "p")
            output_dir = trajectory_root / f"config_10_epoch_{epoch_label}"
            output_dir.mkdir(parents=True, exist_ok=True)
            state_path = output_dir / "model_state.ckpt"
            state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
            torch.save({"state_dict": state}, state_path)
            checkpoint_config = replace(trajectory_config, updates=completed_updates)
            metrics = {
                "index": 10,
                "name": output_dir.name,
                "mode": "held_out_full_finetune_epoch_snapshot",
                "held_out": held_out_name,
                "checkpoint": str(manifest.checkpoint),
                "training_injections": list(per_injection),
                "support_score_threshold": 0.9,
                "max_spectra_per_peptide": 5,
                "pif_filter": None,
                "target_epochs": epochs,
                "completed_epochs": (
                    optimization.optimizer_updates
                    * checkpoint_config.gradient_accumulation_steps
                    / len(balanced_batches)
                ),
                "updates_per_epoch": len(balanced_batches),
                "checkpoint_updates": completed_updates,
                "trajectory_max_epochs": FULL_FINETUNE_EPOCH_CHECKPOINTS[-1],
                "parameter_count": parameter_count,
                "trainable_parameter_count": trainable_parameter_count,
                "balanced_micro_batches": len(balanced_batches),
                "per_injection_micro_batches": {name: len(batches) for name, batches in per_injection.items()},
                "fine_tuning": checkpoint_config.to_dict(),
                "optimization": _optimization_metrics(optimization),
                "fit_runtime_seconds": time.perf_counter() - started,
                "state_path": str(state_path),
            }
            _json_dump(output_dir / "fit_metrics.json", metrics)
            _json_dump(output_dir / "pilot_config.json", checkpoint_config.to_dict())
            (output_dir / "fit_resolved_config.yaml").write_text(
                OmegaConf.to_yaml(resolved, resolve=True),
                encoding="utf-8",
            )
            snapshots.append(metrics)

        optimization = fine_tune_full_model(
            model,
            balanced_batches,
            trajectory_config,
            checkpoint_updates=checkpoint_updates,
            checkpoint_writer=save_checkpoint,
        )
        summary = {
            "mode": "held_out_full_finetune_epoch_fit",
            "held_out": held_out_name,
            "checkpoint": str(manifest.checkpoint),
            "epochs": list(FULL_FINETUNE_EPOCH_CHECKPOINTS),
            "updates_by_epoch": {str(epoch): updates for epoch, updates in updates_by_epoch.items()},
            "balanced_micro_batches": len(balanced_batches),
            "per_injection_micro_batches": {name: len(batches) for name, batches in per_injection.items()},
            "fine_tuning": trajectory_config.to_dict(),
            "optimization": _optimization_metrics(optimization),
            "fit_runtime_seconds": time.perf_counter() - started,
            "snapshots": snapshots,
        }
        _json_dump(trajectory_root / "epoch_fit_summary.json", summary)
        return summary


def finalize_full_finetune_epoch_inference(
    output_dir: Path,
    result_name: str,
) -> None:
    """Expose standard inference outputs through the TTO screen contract.

    Parameters
    ----------
    output_dir : pathlib.Path
        Checkpoint directory populated by the standard inference entry point.
    result_name : str
        Standard inference result name derived from the input HDF stem.
    """
    predictions_path = output_dir / f"{result_name}_predictions.csv"
    speclib_path = output_dir / f"{result_name}.hdf"
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Standard inference predictions do not exist: {predictions_path}")
    if not speclib_path.is_file():
        raise FileNotFoundError(f"Standard inference spectral library does not exist: {speclib_path}")

    predictions = pd.read_csv(predictions_path)
    predictions["sequence"] = predictions["peptide_prediction_detokenized_unmodified"]
    predictions.to_csv(output_dir / "adapted_predictions.csv", index=False)

    adapted_speclib = output_dir / "adapted_speclib.hdf"
    adapted_speclib.unlink(missing_ok=True)
    adapted_speclib.symlink_to(speclib_path.name)


def run_full_finetune_smoke(
    manifest: BatchManifest,
    held_out_name: str,
    output_root: Path,
    cache_dir: Path,
    config: FullFineTuneConfig,
) -> dict:
    """Run adaptation-only GPU smoke diagnostics without held-out inference.

    Parameters
    ----------
    manifest : BatchManifest
        Checkpoint, FASTA, and injection inputs.
    held_out_name : str
        Injection excluded from pseudo-label fitting.
    output_root : pathlib.Path
        Root for the ``smoke`` artifact directory.
    cache_dir : pathlib.Path
        Existing broad support cache.
    config : FullFineTuneConfig
        One-update effective-batch-64 smoke configuration.

    Returns
    -------
    dict
        Optimization diagnostics and resolved configuration. No prediction or
        model-state artifacts are produced.
    """
    injection_by_name = {injection.name: injection for injection in manifest.injections}
    if held_out_name not in injection_by_name:
        raise KeyError(f"Unknown held-out injection {held_out_name!r}.")
    held_out = injection_by_name[held_out_name]
    output_dir = output_root / "smoke"
    output_dir.mkdir(parents=True, exist_ok=True)

    with _log_sink(output_dir / "full_finetune.log"):
        started = time.perf_counter()
        resolved, controller, model, _device = _load_model_and_data(
            manifest,
            held_out.source_hdf,
        )
        per_injection, balanced_batches = _full_finetune_batches(
            manifest,
            cache_dir,
            model,
            controller.datamodule.collate_fn,
            config,
            held_out_name=held_out_name,
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        optimization = fine_tune_full_model(model, balanced_batches, config)
        metrics = {
            "index": -1,
            "mode": "full_finetune_smoke",
            "held_out": held_out_name,
            "checkpoint": str(manifest.checkpoint),
            "training_injections": list(per_injection),
            "support_score_threshold": 0.9,
            "max_spectra_per_peptide": 5,
            "pif_filter": None,
            "parameter_count": parameter_count,
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            "balanced_micro_batches": len(balanced_batches),
            "per_injection_micro_batches": {name: len(batches) for name, batches in per_injection.items()},
            "fine_tuning": config.to_dict(),
            "optimization": _optimization_metrics(optimization),
            "runtime_seconds": time.perf_counter() - started,
        }
        _json_dump(output_dir / "metrics.json", metrics)
        _json_dump(output_dir / "pilot_config.json", config.to_dict())
        (output_dir / "resolved_config.yaml").write_text(
            OmegaConf.to_yaml(resolved, resolve=True),
            encoding="utf-8",
        )
        return metrics


def fit_full_finetune_production(
    manifest: BatchManifest,
    output_root: Path,
    cache_dir: Path,
    config_index: int,
) -> dict:
    """Fit one promoted full model on pseudo-labels from all injections.

    Parameters
    ----------
    manifest : BatchManifest
        Checkpoint, FASTA, and injection inputs.
    output_root : pathlib.Path
        Production artifact root.
    cache_dir : pathlib.Path
        Existing broad support cache.
    config_index : int
        Promoted screen configuration index.

    Returns
    -------
    dict
        Fit diagnostics and saved-state provenance.
    """
    pilot_config = _pilot_config(config_index)
    output_dir = output_root / f"config_{config_index:02d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    first = manifest.injections[0]

    with _log_sink(output_dir / "full_finetune_fit.log"):
        started = time.perf_counter()
        resolved, controller, model, _device = _load_model_and_data(
            manifest,
            first.source_hdf,
        )
        per_injection, balanced_batches = _full_finetune_batches(
            manifest,
            cache_dir,
            model,
            controller.datamodule.collate_fn,
            pilot_config,
            held_out_name=None,
        )
        optimization = fine_tune_full_model(model, balanced_batches, pilot_config)
        state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
        torch.save(state, output_dir / "model_state.pt")
        metrics = {
            "index": config_index,
            "mode": "all_injection_full_finetune",
            "checkpoint": str(manifest.checkpoint),
            "training_injections": list(per_injection),
            "support_score_threshold": 0.9,
            "max_spectra_per_peptide": 5,
            "pif_filter": None,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "balanced_micro_batches": len(balanced_batches),
            "per_injection_micro_batches": {name: len(batches) for name, batches in per_injection.items()},
            "fine_tuning": pilot_config.to_dict(),
            "optimization": _optimization_metrics(optimization),
            "runtime_seconds": time.perf_counter() - started,
            "state_path": str(output_dir / "model_state.pt"),
        }
        _json_dump(output_dir / "metrics.json", metrics)
        _json_dump(output_dir / "pilot_config.json", pilot_config.to_dict())
        (output_dir / "resolved_config.yaml").write_text(
            OmegaConf.to_yaml(resolved, resolve=True),
            encoding="utf-8",
        )
        return metrics


def run_full_finetune_production_inference(
    manifest: BatchManifest,
    output_root: Path,
    config_index: int,
    injection_name: str,
) -> dict:
    """Strict-load the promoted full state and decode one injection.

    Parameters
    ----------
    manifest : BatchManifest
        Checkpoint, FASTA, and injection inputs.
    output_root : pathlib.Path
        Root containing the fitted full state.
    config_index : int
        Promoted screen configuration index.
    injection_name : str
        Production injection to decode.

    Returns
    -------
    dict
        Prediction churn and FASTA-map diagnostics.
    """
    injection_by_name = {injection.name: injection for injection in manifest.injections}
    if injection_name not in injection_by_name:
        raise KeyError(f"Unknown production injection {injection_name!r}.")
    injection = injection_by_name[injection_name]
    config_dir = output_root / f"config_{config_index:02d}"
    state_path = config_dir / "model_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Production full-model state does not exist: {state_path}")
    injection_dir = config_dir / "injections" / injection_name
    injection_dir.mkdir(parents=True, exist_ok=True)

    with _log_sink(injection_dir / "full_finetune_inference.log"):
        resolved, controller, model, device = _load_model_and_data(
            manifest,
            injection.source_hdf,
        )
        dataset = controller.datamodule.test_dataset
        baseline, baseline_bags = _load_prediction_speclib_baseline(
            model.alphabet,
            injection.self_label_speclib,
            dataset,
            score_override_path=injection.self_label_speclib.parent / "adapted_predictions.csv",
        )
        load_full_finetune_state(model, state_path, device)
        adapted = _decode_top_predictions(
            model,
            controller.datamodule.predict_dataloader(),
            None,
            collect_spectra=False,
        )
        pd.DataFrame(baseline.rows).to_csv(
            injection_dir / "baseline_predictions.csv",
            index=False,
        )
        pd.DataFrame(adapted.rows).to_csv(
            injection_dir / "adapted_predictions.csv",
            index=False,
        )
        adapted_bags = _export_adapted_speclib(injection_dir, model, dataset, adapted)
        fasta_index = FastaIndex.from_path(manifest.fasta)
        metrics = {
            "name": injection.name,
            "sample": injection.sample,
            "config_index": config_index,
            "strict_state_load": True,
            "prediction_changes": _change_metrics(baseline, adapted),
            "baseline_fasta_map": _fasta_map_stats(
                baseline.rows,
                baseline.predictions,
                baseline_bags,
                fasta_index,
                model.alphabet,
            ),
            "adapted_fasta_map": _fasta_map_stats(
                adapted.rows,
                adapted.predictions,
                adapted_bags,
                fasta_index,
                model.alphabet,
            ),
        }
        _json_dump(injection_dir / "metrics.json", metrics)
        (injection_dir / "resolved_config.yaml").write_text(
            OmegaConf.to_yaml(resolved, resolve=True),
            encoding="utf-8",
        )
        return metrics
