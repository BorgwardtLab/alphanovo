"""Batch-wide leave-one-injection-out test-time optimization."""

import itertools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.fasta import FastaIndex
from alphanovo.model.run_adapter import RunAdapter
from alphanovo.runtime import ModelController
from alphanovo.tto.optimization import AdaptationConfig, adapt_run
from alphanovo.tto.support import select_support
from alphanovo.tto.workflow import (
    InferencePass,
    _build_adaptation_batches,
    _build_adaptation_examples,
    _decode_top_predictions,
    _fasta_map_stats,
    _json_dump,
    _load_prediction_speclib_baseline,
    _log_sink,
    _prepare_support,
    _resolve_config,
    _to_device,
)
from alphanovo.utils.data import Results
from alphanovo.utils.prediction_speclib_writer import export_predictions_as_speclib


@dataclass(frozen=True)
class BatchInjection:
    """One DDA injection and its current-checkpoint self-label library."""

    name: str
    sample: str
    source_hdf: Path
    self_label_speclib: Path
    dia_raws: tuple[Path, ...]


@dataclass(frozen=True)
class BatchManifest:
    """Resolved paths and model settings for one batch-wide TTO pilot."""

    checkpoint: Path
    fasta: Path
    output_dir: Path
    overrides: tuple[str, ...]
    injections: tuple[BatchInjection, ...]


@dataclass
class _HeldOutState:
    baseline: InferencePass
    bags: dict[int, str]
    loader: Any
    dataset: Any
    match_artifact: list[dict]
    support_count: int
    support_peptide_count: int


@dataclass(frozen=True)
class BatchPilotConfig:
    """One compact batch-pilot configuration."""

    learning_rate: float
    support_epochs: int
    loss_variant: str
    l2_coefficient: float = 1e-3
    batch_size: int = 64
    seed: int = 0
    gradient_clip_norm: float = 1.0


def batch_pilot_configs() -> list[BatchPilotConfig]:
    """Return the fixed 12-config batch pilot grid."""
    return [
        BatchPilotConfig(learning_rate, support_epochs, loss_variant)
        for learning_rate, support_epochs, loss_variant in itertools.product(
            (1e-2, 2.5e-2, 5e-2),
            (1, 5),
            ("ce_composition", "full"),
        )
    ]


def load_batch_manifest(path: Path, *, require_self_labels: bool = True) -> BatchManifest:
    """Load and validate a batch TTO manifest.

    Parameters
    ----------
    path : pathlib.Path
        YAML manifest path.
    require_self_labels : bool, default=True
        Whether generated current-checkpoint self-label libraries must exist.

    Returns
    -------
    BatchManifest
        Resolved and validated batch settings.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = path.parent

    def resolve(value: str) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    injections = tuple(
        BatchInjection(
            name=str(item["name"]),
            sample=str(item["sample"]),
            source_hdf=resolve(item["source_hdf"]),
            self_label_speclib=resolve(item["self_label_speclib"]),
            dia_raws=tuple(resolve(value) for value in item["dia_raws"]),
        )
        for item in raw["injections"]
    )
    manifest = BatchManifest(
        checkpoint=resolve(raw["checkpoint"]),
        fasta=resolve(raw["fasta"]),
        output_dir=resolve(raw["output_dir"]),
        overrides=tuple(str(value) for value in raw["overrides"]),
        injections=injections,
    )
    names = [injection.name for injection in injections]
    if len(names) != len(set(names)):
        raise ValueError("Batch manifest injection names must be unique.")
    if len(injections) < 2:
        raise ValueError("Batch TTO requires at least two injections.")
    required = [manifest.checkpoint, manifest.fasta]
    required.extend(injection.source_hdf for injection in injections)
    required.extend(raw_path for injection in injections for raw_path in injection.dia_raws)
    if require_self_labels:
        required.extend(injection.self_label_speclib for injection in injections)
    missing = [str(required_path) for required_path in required if not required_path.is_file()]
    if missing:
        raise FileNotFoundError(f"Batch manifest inputs do not exist: {missing}")
    return manifest


def _balanced_injection_batches(per_injection: dict[str, list[tuple[dict, torch.Tensor]]]) -> list:
    """Round-robin batches so every injection has exactly equal weight."""
    empty = [name for name, batches in per_injection.items() if not batches]
    if empty:
        raise ValueError(f"Training injections contain no qualifying support batches: {empty}")
    longest = max(len(batches) for batches in per_injection.values())
    return [
        per_injection[name][batch_index % len(per_injection[name])]
        for batch_index in range(longest)
        for name in per_injection
    ]


def _change_metrics(baseline: InferencePass, adapted: InferencePass, threshold: float = 0.9) -> dict:
    """Summarize prediction churn and confidence-threshold crossings."""
    baseline_by_idx = {row["spec_idx"]: row for row in baseline.rows}
    adapted_by_idx = {row["spec_idx"]: row for row in adapted.rows}
    if baseline_by_idx.keys() != adapted_by_idx.keys():
        raise ValueError("Baseline and adapted predictions contain different spectrum indices.")
    changed = 0
    crossed_up = 0
    crossed_down = 0
    for spec_idx, before in baseline_by_idx.items():
        after = adapted_by_idx[spec_idx]
        if (before["sequence"], before["mods"], before["mod_sites"]) != (
            after["sequence"],
            after["mods"],
            after["mod_sites"],
        ):
            changed += 1
        crossed_up += before["score"] < threshold <= after["score"]
        crossed_down += after["score"] < threshold <= before["score"]
    total = len(baseline_by_idx)
    return {
        "total": total,
        "changed": changed,
        "changed_rate": changed / total if total else 0.0,
        "score_threshold": threshold,
        "crossed_up": crossed_up,
        "crossed_down": crossed_down,
    }


def _export_adapted_speclib(output_dir: Path, model: Any, dataset: Any, adapted: InferencePass) -> dict[int, str]:
    prediction_rows = [
        {
            "spec_idx": row["spec_idx"],
            "score": row["score"],
            "peptide_prediction": adapted.predictions[row["spec_idx"]],
        }
        for row in adapted.rows
    ]
    try:
        _path, library = export_predictions_as_speclib(
            results=Results(metrics=None, predictions=pd.DataFrame(prediction_rows), name="batch_tto_adapted"),
            alphabet=model.alphabet,
            dataset=dataset,
            output_path=output_dir / "adapted_speclib.hdf",
        )
    except ValueError as error:
        logger.warning(f"Adapted spectral library not saved; adapted matching runs without bags: {error}")
        return {}
    if library is None or "spec_idx" not in library.precursor_df.columns:
        return {}
    return library.precursor_df.set_index("spec_idx")["sequence_with_bags"].to_dict()


def _support_cache_dir(manifest: BatchManifest) -> Path:
    return manifest.output_dir.parent / "support_cache"


def prepare_batch_cache(
    manifest: BatchManifest,
    *,
    cache_dir: Path | None = None,
    score_threshold: float = 0.9,
    max_spectra_per_peptide: int = 5,
) -> None:
    """Prepare FASTA-resolved support examples once for all split configurations."""
    cache_dir = cache_dir or _support_cache_dir(manifest)
    cache_dir.mkdir(parents=True, exist_ok=True)
    first = manifest.injections[0]
    config = _resolve_config(manifest.checkpoint, first.source_hdf, list(manifest.overrides))
    controller = ModelController(config)
    controller.initialize_model(load_weights=True)
    model = controller.model
    device = torch.device("cuda" if config.compute.accelerator == "gpu" and torch.cuda.is_available() else "cpu")
    model.to(device)
    fasta_index = FastaIndex.from_path(manifest.fasta)
    summaries: list[dict] = []
    with _log_sink(cache_dir / "prepare.log"):
        for injection in manifest.injections:
            logger.info(f"Caching support for {injection.name}")
            controller.initialize_data_module(test_paths=str(injection.source_hdf))
            controller.datamodule.setup(stage="test")
            dataset = controller.datamodule.test_dataset
            baseline, bags = _load_prediction_speclib_baseline(
                model.alphabet,
                injection.self_label_speclib,
                dataset,
                score_override_path=injection.self_label_speclib.parent / "adapted_predictions.csv",
            )
            candidates, _default_support, matches = _prepare_support(
                baseline,
                bags,
                dataset,
                model,
                config,
                fasta_index,
            )
            support = select_support(
                candidates,
                score_threshold=score_threshold,
                max_spectra_per_peptide=max_spectra_per_peptide,
            )
            examples = _build_adaptation_examples(
                support,
                dataset,
                float(config.inference.precursor_mass_tol),
            )
            injection_dir = cache_dir / injection.name
            injection_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "examples": examples,
                    "scores": [candidate.score for candidate in support],
                    "references": [candidate.match.reference for candidate in support],
                },
                injection_dir / "support_examples.pt",
            )
            _json_dump(injection_dir / "fasta_matches.json", matches)
            _json_dump(
                injection_dir / "support_membership.json",
                [
                    {
                        "spec_idx": candidate.spec_idx,
                        "score": candidate.score,
                        "reference": candidate.match.reference,
                        "label": asdict(candidate.label),
                    }
                    for candidate in support
                ],
            )
            summary = {
                "name": injection.name,
                "sample": injection.sample,
                "candidate_count": len(candidates),
                "support_count": len(support),
                "support_peptide_count": len({candidate.match.reference for candidate in support}),
                "score_threshold": score_threshold,
                "max_spectra_per_peptide": max_spectra_per_peptide,
                "anchor_patterns": sum(bool(row["query"].get("anchor_pattern")) for row in matches),
                "unique_anchor_bag_matches": sum(
                    row["status"] == "matched"
                    and bool(row["candidates"])
                    and row["candidates"][0]["match_type"] == "anchor_bag"
                    for row in matches
                ),
            }
            summaries.append(summary)
            _json_dump(injection_dir / "summary.json", summary)
        _json_dump(cache_dir / "summary.json", summaries)
        (cache_dir / "resolved_config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True), encoding="utf-8")


def _cached_adaptation_batches(  # noqa: PLR0913
    cache_path: Path,
    model: Any,
    collate_fn: Any,
    batch_size: int,
    *,
    score_threshold: float = 0.9,
    max_spectra_per_peptide: int = 5,
    drop_last: bool = False,
) -> list[tuple[dict, torch.Tensor]]:
    cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    examples = cached["examples"]
    scores = cached["scores"]
    references = cached.get("references")
    if len(examples) != len(scores):
        raise ValueError(f"Cached examples and scores have different lengths in {cache_path}.")
    if references is not None:
        counts: dict[str, int] = {}
        selected_indices: list[int] = []
        for index, (score, reference) in enumerate(zip(scores, references, strict=True)):
            if score < score_threshold or counts.get(reference, 0) >= max_spectra_per_peptide:
                continue
            selected_indices.append(index)
            counts[reference] = counts.get(reference, 0) + 1
        examples = [examples[index] for index in selected_indices]
        scores = [scores[index] for index in selected_indices]
    elif score_threshold != 0.9 or max_spectra_per_peptide != 5:
        raise ValueError(f"Cache lacks references required for custom support selection: {cache_path}")
    stop = len(examples) - len(examples) % batch_size if drop_last else len(examples)
    return [
        (
            _to_device(collate_fn(examples[start : start + batch_size]), model.device),
            torch.tensor(scores[start : start + batch_size], device=model.device),
        )
        for start in range(0, stop, batch_size)
    ]


def run_cached_batch_config(  # noqa: PLR0913
    manifest: BatchManifest,
    held_out_name: str,
    config_index: int,
    *,
    pilot_config_override: BatchPilotConfig | None = None,
    output_dir_override: Path | None = None,
    cache_dir_override: Path | None = None,
    score_threshold: float = 0.9,
    max_spectra_per_peptide: int = 5,
) -> dict:
    """Run one split batch configuration using the shared support cache."""
    pilot_configs = batch_pilot_configs()
    if pilot_config_override is None and (config_index < 0 or config_index >= len(pilot_configs)):
        raise IndexError(f"Configuration index must be in [0, {len(pilot_configs) - 1}], got {config_index}.")
    injection_by_name = {injection.name: injection for injection in manifest.injections}
    if held_out_name not in injection_by_name:
        raise KeyError(f"Unknown held-out injection {held_out_name!r}.")
    held_out_spec = injection_by_name[held_out_name]
    output_dir = output_dir_override or (
        manifest.output_dir / f"held_out_{held_out_name}" / f"config_{config_index:02d}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = cache_dir_override or _support_cache_dir(manifest)
    with _log_sink(output_dir / "batch_tto.log"):
        started = time.perf_counter()
        config = _resolve_config(manifest.checkpoint, held_out_spec.source_hdf, list(manifest.overrides))
        controller = ModelController(config)
        controller.initialize_model(load_weights=True)
        controller.initialize_data_module(test_paths=str(held_out_spec.source_hdf))
        controller.datamodule.setup(stage="test")
        model = controller.model
        device = torch.device("cuda" if config.compute.accelerator == "gpu" and torch.cuda.is_available() else "cpu")
        model.to(device)
        dataset = controller.datamodule.test_dataset
        loader = controller.datamodule.predict_dataloader()
        baseline, baseline_bags = _load_prediction_speclib_baseline(
            model.alphabet,
            held_out_spec.self_label_speclib,
            dataset,
            score_override_path=held_out_spec.self_label_speclib.parent / "adapted_predictions.csv",
        )
        per_injection_batches = {
            injection.name: _cached_adaptation_batches(
                cache_dir / injection.name / "support_examples.pt",
                model,
                controller.datamodule.collate_fn,
                64,
                score_threshold=score_threshold,
                max_spectra_per_peptide=max_spectra_per_peptide,
            )
            for injection in manifest.injections
            if injection.name != held_out_name
        }
        balanced_batches = _balanced_injection_batches(per_injection_batches)
        pilot_config = pilot_config_override or pilot_configs[config_index]
        adaptation_config = AdaptationConfig(
            learning_rate=pilot_config.learning_rate,
            steps=pilot_config.support_epochs * len(balanced_batches),
            l2_coefficient=pilot_config.l2_coefficient,
            batch_size=pilot_config.batch_size,
            loss_variant=pilot_config.loss_variant,
            seed=pilot_config.seed,
            gradient_clip_norm=pilot_config.gradient_clip_norm,
        )
        adapter = RunAdapter(model.dim_model)
        adaptation = adapt_run(model, adapter, balanced_batches, adaptation_config)
        adapted = _decode_top_predictions(model, loader, adapter, collect_spectra=False)
        pd.DataFrame(baseline.rows).to_csv(output_dir / "baseline_predictions.csv", index=False)
        pd.DataFrame(adapted.rows).to_csv(output_dir / "adapted_predictions.csv", index=False)
        adapted_bags = _export_adapted_speclib(output_dir, model, dataset, adapted)
        torch.save(adapter.state_dict(), output_dir / "adapter.pt")
        held_out_summary = json.loads((cache_dir / held_out_name / "summary.json").read_text(encoding="utf-8"))
        fasta_index = FastaIndex.from_path(manifest.fasta)
        metrics = {
            "index": config_index,
            "held_out": held_out_name,
            "training_injections": list(per_injection_batches),
            "support_epochs": pilot_config.support_epochs,
            "support_score_threshold": score_threshold,
            "max_spectra_per_peptide": max_spectra_per_peptide,
            "balanced_batches_per_epoch": len(balanced_batches),
            "per_injection_batches_per_epoch": len(balanced_batches) // len(per_injection_batches),
            "adaptation": adaptation_config.to_dict(),
            "adaptation_skipped": adaptation.skipped,
            "skip_reason": adaptation.reason,
            "encoder_adapter_norm": adaptation.encoder_norm,
            "decoder_adapter_norm": adaptation.decoder_norm,
            "final_loss": adaptation.losses[-1] if adaptation.losses else None,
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
        _json_dump(output_dir / "pilot_config.json", asdict(pilot_config))
        (output_dir / "resolved_config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True), encoding="utf-8")
        return metrics


def fit_production_adapter(
    manifest: BatchManifest,
    output_root: Path,
    config_index: int,
) -> dict:
    """Fit one production adapter on support from every injection.

    Parameters
    ----------
    manifest : BatchManifest
        Batch inputs and current-checkpoint self-label provenance.
    output_root : pathlib.Path
        Root of the three-arm production comparison.
    config_index : int
        Frozen pilot configuration index.

    Returns
    -------
    dict
        Adaptation metrics for the shared production adapter.
    """
    pilot_configs = batch_pilot_configs()
    if config_index < 0 or config_index >= len(pilot_configs):
        raise IndexError(f"Configuration index must be in [0, {len(pilot_configs) - 1}], got {config_index}.")
    output_dir = output_root / f"config_{config_index:02d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = _support_cache_dir(manifest)
    first = manifest.injections[0]
    with _log_sink(output_dir / "production_tto.log"):
        started = time.perf_counter()
        config = _resolve_config(manifest.checkpoint, first.source_hdf, list(manifest.overrides))
        controller = ModelController(config)
        controller.initialize_model(load_weights=True)
        model = controller.model
        device = torch.device("cuda" if config.compute.accelerator == "gpu" and torch.cuda.is_available() else "cpu")
        model.to(device)
        controller.initialize_data_module(test_paths=str(first.source_hdf))
        per_injection_batches = {
            injection.name: _cached_adaptation_batches(
                cache_dir / injection.name / "support_examples.pt",
                model,
                controller.datamodule.collate_fn,
                64,
            )
            for injection in manifest.injections
        }
        balanced_batches = _balanced_injection_batches(per_injection_batches)
        pilot_config = pilot_configs[config_index]
        adaptation_config = AdaptationConfig(
            learning_rate=pilot_config.learning_rate,
            steps=pilot_config.support_epochs * len(balanced_batches),
            l2_coefficient=pilot_config.l2_coefficient,
            batch_size=pilot_config.batch_size,
            loss_variant=pilot_config.loss_variant,
            seed=pilot_config.seed,
            gradient_clip_norm=pilot_config.gradient_clip_norm,
        )
        adapter = RunAdapter(model.dim_model)
        adaptation = adapt_run(model, adapter, balanced_batches, adaptation_config)
        torch.save(adapter.state_dict(), output_dir / "adapter.pt")
        metrics = {
            "index": config_index,
            "mode": "all_condition_production",
            "training_injections": list(per_injection_batches),
            "support_epochs": pilot_config.support_epochs,
            "balanced_batches_per_epoch": len(balanced_batches),
            "per_injection_batches_per_epoch": len(balanced_batches) // len(per_injection_batches),
            "adaptation": adaptation_config.to_dict(),
            "adaptation_skipped": adaptation.skipped,
            "skip_reason": adaptation.reason,
            "encoder_adapter_norm": adaptation.encoder_norm,
            "decoder_adapter_norm": adaptation.decoder_norm,
            "final_loss": adaptation.losses[-1] if adaptation.losses else None,
            "runtime_seconds": time.perf_counter() - started,
        }
        _json_dump(output_dir / "metrics.json", metrics)
        _json_dump(output_dir / "pilot_config.json", asdict(pilot_config))
        (output_dir / "resolved_config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True), encoding="utf-8")
        return metrics


def run_production_inference(
    manifest: BatchManifest,
    output_root: Path,
    config_index: int,
    injection_name: str,
) -> dict:
    """Apply one fitted production adapter to one batch injection.

    Parameters
    ----------
    manifest : BatchManifest
        Batch inputs and current-checkpoint baseline provenance.
    output_root : pathlib.Path
        Root containing the fitted production adapter.
    config_index : int
        Frozen pilot configuration index.
    injection_name : str
        Manifest injection to decode.

    Returns
    -------
    dict
        Baseline-versus-adapted diagnostics for the injection.
    """
    pilot_configs = batch_pilot_configs()
    if config_index < 0 or config_index >= len(pilot_configs):
        raise IndexError(f"Configuration index must be in [0, {len(pilot_configs) - 1}], got {config_index}.")
    injection_by_name = {injection.name: injection for injection in manifest.injections}
    if injection_name not in injection_by_name:
        raise KeyError(f"Unknown production injection {injection_name!r}.")
    injection = injection_by_name[injection_name]
    output_dir = output_root / f"config_{config_index:02d}"
    adapter_path = output_dir / "adapter.pt"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Production adapter does not exist: {adapter_path}")
    injection_dir = output_dir / "injections" / injection.name
    injection_dir.mkdir(parents=True, exist_ok=True)
    with _log_sink(injection_dir / "production_inference.log"):
        config = _resolve_config(manifest.checkpoint, injection.source_hdf, list(manifest.overrides))
        controller = ModelController(config)
        controller.initialize_model(load_weights=True)
        controller.initialize_data_module(test_paths=str(injection.source_hdf))
        controller.datamodule.setup(stage="test")
        model = controller.model
        device = torch.device("cuda" if config.compute.accelerator == "gpu" and torch.cuda.is_available() else "cpu")
        model.to(device)
        dataset = controller.datamodule.test_dataset
        baseline, baseline_bags = _load_prediction_speclib_baseline(
            model.alphabet,
            injection.self_label_speclib,
            dataset,
            score_override_path=injection.self_label_speclib.parent / "adapted_predictions.csv",
        )
        adapter = RunAdapter(model.dim_model)
        adapter.load_state_dict(torch.load(adapter_path, map_location=device, weights_only=True))
        adapter.to(device)
        fit_metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
        adapted = _decode_top_predictions(
            model,
            controller.datamodule.predict_dataloader(),
            None if fit_metrics["adaptation_skipped"] else adapter,
            collect_spectra=False,
        )
        pd.DataFrame(baseline.rows).to_csv(injection_dir / "baseline_predictions.csv", index=False)
        pd.DataFrame(adapted.rows).to_csv(injection_dir / "adapted_predictions.csv", index=False)
        adapted_bags = _export_adapted_speclib(injection_dir, model, dataset, adapted)
        fasta_index = FastaIndex.from_path(manifest.fasta)
        metrics = {
            "name": injection.name,
            "sample": injection.sample,
            "config_index": config_index,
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
        return metrics


def run_production_config(
    manifest: BatchManifest,
    output_root: Path,
    config_index: int,
) -> dict:
    """Fit and sequentially decode one all-injection production configuration."""
    metrics = fit_production_adapter(manifest, output_root, config_index)
    for injection in manifest.injections:
        run_production_inference(manifest, output_root, config_index, injection.name)
    return metrics


def run_batch_fold(manifest: BatchManifest, held_out_name: str) -> list[dict]:  # noqa: PLR0915
    """Train on all other injections and evaluate the fixed grid on one held-out injection."""
    injection_by_name = {injection.name: injection for injection in manifest.injections}
    if held_out_name not in injection_by_name:
        raise KeyError(f"Unknown held-out injection {held_out_name!r}.")
    held_out_spec = injection_by_name[held_out_name]
    fold_dir = manifest.output_dir / f"held_out_{held_out_name}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    with _log_sink(fold_dir / "batch_tto.log"):
        config = _resolve_config(manifest.checkpoint, held_out_spec.source_hdf, list(manifest.overrides))
        controller = ModelController(config)
        controller.initialize_model(load_weights=True)
        model = controller.model
        device = torch.device("cuda" if config.compute.accelerator == "gpu" and torch.cuda.is_available() else "cpu")
        model.to(device)
        fasta_index = FastaIndex.from_path(manifest.fasta)
        per_injection_batches: dict[str, list[tuple[dict, torch.Tensor]]] = {}
        preparation_summary: list[dict] = []
        held_out: _HeldOutState | None = None

        load_order = [item for item in manifest.injections if item.name != held_out_name] + [held_out_spec]
        for injection in load_order:
            logger.info(f"Preparing batch injection {injection.name} from {injection.self_label_speclib}")
            controller.initialize_data_module(test_paths=str(injection.source_hdf))
            controller.datamodule.setup(stage="test")
            dataset = controller.datamodule.test_dataset
            baseline, bags = _load_prediction_speclib_baseline(
                model.alphabet,
                injection.self_label_speclib,
                dataset,
                score_override_path=injection.self_label_speclib.parent / "adapted_predictions.csv",
            )
            candidates, support, matches = _prepare_support(
                baseline,
                bags,
                dataset,
                model,
                config,
                fasta_index,
            )
            support_peptides = len({candidate.match.reference for candidate in support})
            preparation_summary.append(
                {
                    "name": injection.name,
                    "sample": injection.sample,
                    "candidate_count": len(candidates),
                    "support_count": len(support),
                    "support_peptide_count": support_peptides,
                    "held_out": injection.name == held_out_name,
                }
            )
            injection_dir = fold_dir / "injections" / injection.name
            injection_dir.mkdir(parents=True, exist_ok=True)
            _json_dump(injection_dir / "fasta_matches.json", matches)
            _json_dump(
                injection_dir / "support_membership.json",
                [
                    {
                        "spec_idx": candidate.spec_idx,
                        "score": candidate.score,
                        "reference": candidate.match.reference,
                        "label": asdict(candidate.label),
                    }
                    for candidate in support
                ],
            )
            if injection.name == held_out_name:
                held_out = _HeldOutState(
                    baseline=baseline,
                    bags=bags,
                    loader=controller.datamodule.predict_dataloader(),
                    dataset=dataset,
                    match_artifact=matches,
                    support_count=len(support),
                    support_peptide_count=support_peptides,
                )
                continue
            examples = _build_adaptation_examples(
                support,
                dataset,
                float(config.inference.precursor_mass_tol),
            )
            per_injection_batches[injection.name] = _build_adaptation_batches(
                model,
                support,
                examples,
                controller.datamodule.collate_fn,
                64,
            )

        if held_out is None:
            raise RuntimeError("Held-out injection was not prepared.")
        balanced_batches = _balanced_injection_batches(per_injection_batches)
        _json_dump(fold_dir / "preparation_summary.json", preparation_summary)
        pd.DataFrame(held_out.baseline.rows).to_csv(fold_dir / "baseline_predictions.csv", index=False)
        (fold_dir / "resolved_config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True), encoding="utf-8")

        results: list[dict] = []
        for index, pilot_config in enumerate(batch_pilot_configs()):
            started = time.perf_counter()
            output_dir = fold_dir / f"config_{index:02d}"
            output_dir.mkdir(parents=True, exist_ok=True)
            adaptation_config = AdaptationConfig(
                learning_rate=pilot_config.learning_rate,
                steps=pilot_config.support_epochs * len(balanced_batches),
                l2_coefficient=pilot_config.l2_coefficient,
                batch_size=pilot_config.batch_size,
                loss_variant=pilot_config.loss_variant,
                seed=pilot_config.seed,
                gradient_clip_norm=pilot_config.gradient_clip_norm,
            )
            adapter = RunAdapter(model.dim_model)
            adaptation = adapt_run(model, adapter, balanced_batches, adaptation_config)
            adapted = _decode_top_predictions(model, held_out.loader, adapter, collect_spectra=False)
            pd.DataFrame(adapted.rows).to_csv(output_dir / "adapted_predictions.csv", index=False)
            adapted_bags = _export_adapted_speclib(output_dir, model, held_out.dataset, adapted)
            torch.save(adapter.state_dict(), output_dir / "adapter.pt")
            metrics = {
                "index": index,
                "held_out": held_out_name,
                "training_injections": list(per_injection_batches),
                "support_epochs": pilot_config.support_epochs,
                "balanced_batches_per_epoch": len(balanced_batches),
                "per_injection_batches_per_epoch": len(balanced_batches) // len(per_injection_batches),
                "adaptation": adaptation_config.to_dict(),
                "adaptation_skipped": adaptation.skipped,
                "skip_reason": adaptation.reason,
                "encoder_adapter_norm": adaptation.encoder_norm,
                "decoder_adapter_norm": adaptation.decoder_norm,
                "final_loss": adaptation.losses[-1] if adaptation.losses else None,
                "runtime_seconds": time.perf_counter() - started,
                "held_out_support_count": held_out.support_count,
                "held_out_support_peptide_count": held_out.support_peptide_count,
                "prediction_changes": _change_metrics(held_out.baseline, adapted),
                "baseline_fasta_map": _fasta_map_stats(
                    held_out.baseline.rows,
                    held_out.baseline.predictions,
                    held_out.bags,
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
            _json_dump(output_dir / "pilot_config.json", asdict(pilot_config))
            results.append(metrics)
        pd.json_normalize(results).to_csv(fold_dir / "fold_results.csv", index=False)
        return results
