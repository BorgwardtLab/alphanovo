"""End-to-end episodic test-time optimization workflow."""

import json
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.run_adapter import RunAdapter
from alphanovo.runtime import ModelController
from alphanovo.tto.fragments import annotate_projected_spectrum
from alphanovo.tto.matching import (
    match_prediction,
    project_modifications,
    validate_projected_label,
)
from alphanovo.tto.metrics import partition_metrics
from alphanovo.tto.optimization import AdaptationConfig, adapt_run
from alphanovo.tto.support import SupportCandidate, select_support
from alphanovo.utils.fasta_mapping import parse_fasta


def _json_dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


@contextmanager
def _log_sink(log_path: Path) -> Iterator[None]:
    """Attach a per-run loguru file sink and remove it on exit.

    The sink is scoped so repeated ``run_workflow`` calls in one process (for
    example a sweep) neither accumulate handlers nor bleed one run's log lines
    into another run's file.
    """
    handler = logger.add(log_path)
    try:
        yield
    finally:
        logger.remove(handler)


def _to_device(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


@dataclass
class InferencePass:
    """Token and artifact representations retained from one inference pass."""

    rows: list[dict]
    predictions: dict[int, torch.Tensor]
    targets: dict[int, torch.Tensor]
    spectrum_batches: dict[int, dict]


def _decode_top_predictions(
    model: AlphaNovo,
    loader: Iterable[dict],
    adapter: RunAdapter | None,
    *,
    collect_targets: bool = False,
) -> InferencePass:
    rows: list[dict] = []
    prediction_tokens: dict[int, torch.Tensor] = {}
    target_tokens: dict[int, torch.Tensor] = {}
    spectrum_batches: dict[int, dict] = {}
    model.eval()
    with torch.inference_mode():
        for cpu_batch in loader:
            clean_batch = dict(cpu_batch)
            clean_batch["gt_tokens"] = None
            device_batch = _to_device(clean_batch, model.device)
            output = model.inference_step(device_batch, prediction_method=model.prediction_method, run_adapter=adapter)
            predictions = output.prediction.detach().cpu()
            confidences = output.conf.detach().cpu()
            if predictions.ndim == 2:
                predictions = predictions.unsqueeze(1)
                confidences = confidences.unsqueeze(1)
            for index, spec_idx_tensor in enumerate(cpu_batch["spec_idx"]):
                spec_idx = int(spec_idx_tensor)
                best = int(torch.argmax(confidences[index]))
                best_tokens = predictions[index, best].clone()
                prediction_tokens[spec_idx] = best_tokens
                sequence, mods, mod_sites = model.alphabet.tokens_to_mod_annotations(best_tokens)
                if collect_targets:
                    if cpu_batch["gt_tokens"] is None:
                        raise ValueError("Ground-truth tokens are required to compute TTO benchmark metrics.")
                    target_tokens[spec_idx] = cpu_batch["gt_tokens"][index].detach().cpu().clone()
                rows.append(
                    {
                        "spec_idx": spec_idx,
                        "sequence": sequence,
                        "mods": mods,
                        "mod_sites": mod_sites,
                        "score": float(confidences[index, best]),
                    }
                )
                spectrum_batches[spec_idx] = {
                    key: value[index : index + 1].detach().cpu()
                    for key, value in cpu_batch.items()
                    if isinstance(value, torch.Tensor) and key != "gt_tokens"
                }
    return InferencePass(rows, prediction_tokens, target_tokens, spectrum_batches)


def _build_adaptation_batches(  # noqa: PLR0913
    model: AlphaNovo,
    support: list[SupportCandidate],
    dataset: Any,
    collate_fn: Callable[[list[dict]], dict],
    tolerance: float,
    batch_size: int,
) -> list[tuple[dict, torch.Tensor]]:
    if batch_size <= 0:
        raise ValueError(f"Adaptation batch_size must be positive, got {batch_size}.")

    precursor_df = dataset.speclib_flat.precursor_df
    dataset_indices = {int(spec_idx): index for index, spec_idx in enumerate(precursor_df["spec_idx"])}
    examples: list[dict] = []
    confidences: list[float] = []
    for candidate in support:
        item = dict(dataset[dataset_indices[candidate.spec_idx]])
        item["sequence"] = candidate.label.sequence
        item["mods"] = candidate.label.mods
        item["mod_sites"] = candidate.label.mod_sites
        annotation = annotate_projected_spectrum(
            item["mzs"],
            candidate.label.sequence,
            candidate.label.mods,
            candidate.label.mod_sites,
            precursor_charge=int(item["charge"]),
            mass_error_ppm=tolerance,
        )
        for name in ("fragment_types", "fragment_charges", "fragment_numbers"):
            item[name] = annotation[name]
        examples.append(item)
        confidences.append(candidate.score)

    return [
        (
            _to_device(collate_fn(examples[start : start + batch_size]), model.device),
            torch.tensor(confidences[start : start + batch_size], device=model.device),
        )
        for start in range(0, len(examples), batch_size)
    ]


def _resolve_config(checkpoint: Path, hdf: Path, overrides: list[str]) -> DictConfig:
    with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
        config = compose(config_name="inference", overrides=overrides)
    config.inference.model.checkpoint = str(checkpoint)
    config.inference.peak_path = str(hdf)
    config.data.dataset_type = "in_memory"
    configured_devices = config.compute.devices
    if (isinstance(configured_devices, int) and configured_devices != 1) or (
        isinstance(configured_devices, (list, tuple)) and len(configured_devices) != 1
    ):
        raise ValueError("TTO MVP supports exactly one accelerator process.")
    if int(config.compute.num_nodes) != 1:
        raise ValueError("TTO MVP supports exactly one node and one accelerator process.")
    config.compute.devices = 1
    config.compute.num_nodes = 1
    config.logs.csv.enable = False
    config.logs.tb.enable = False
    config.logs.wandb.enable = False
    config.logs.comet.enable = False
    return config


def run_workflow(  # noqa: PLR0913
    checkpoint: Path,
    hdf: Path,
    fasta_path: Path,
    output_dir: Path,
    *,
    overrides: list[str],
    adaptation_config: AdaptationConfig = AdaptationConfig(),
) -> dict:
    """Run baseline inference, episodic adaptation, and adapted inference."""
    if hdf.suffix.lower() != ".hdf" or not hdf.is_file():
        raise ValueError("TTO MVP requires exactly one HDF file; Arrow and streaming inputs are unsupported.")

    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "tto.log"
    with _log_sink(log_path):
        config = _resolve_config(checkpoint, hdf, overrides)
        controller = ModelController(config)
        controller.initialize_model(load_weights=True)
        controller.initialize_data_module(test_paths=str(hdf))
        controller.datamodule.setup(stage="test")
        model = controller.model
        device = torch.device("cuda" if config.compute.accelerator == "gpu" and torch.cuda.is_available() else "cpu")
        model.to(device)
        loader = controller.datamodule.predict_dataloader()

        baseline = _decode_top_predictions(model, loader, None)
        fasta = parse_fasta(fasta_path)
        candidates: list[SupportCandidate] = []
        match_artifact: list[dict] = []
        for row in baseline.rows:
            match = match_prediction(row["sequence"], fasta)
            match_artifact.append(
                {
                    "spec_idx": row["spec_idx"],
                    "score": row["score"],
                    "match": None if match is None else match.to_dict(),
                }
            )
            if match is None:
                continue
            label = project_modifications(
                row["sequence"], match.reference, row["mods"], row["mod_sites"], match.transformation
            )
            precursor = baseline.spectrum_batches[row["spec_idx"]]["precursors"][0]
            if not validate_projected_label(
                label,
                model.alphabet,
                float(precursor[2]),
                int(precursor[1]),
                precursor_mass_tol=float(config.inference.precursor_mass_tol),
                isotope_error_range=tuple(config.inference.isotope_error_range),
                max_length=model.max_length,
            ):
                continue
            candidates.append(SupportCandidate(row["spec_idx"], row["score"], match, label))

        support = select_support(candidates)
        adaptation_batches = _build_adaptation_batches(
            model,
            support,
            controller.datamodule.test_dataset,
            controller.datamodule.collate_fn,
            float(config.inference.precursor_mass_tol),
            adaptation_config.batch_size,
        )
        adapter = RunAdapter(model.dim_model)
        adaptation = adapt_run(model, adapter, adaptation_batches, adaptation_config)
        adapted = _decode_top_predictions(
            model,
            loader,
            None if adaptation.skipped else adapter,
            collect_targets=True,
        )

        pd.DataFrame(baseline.rows).to_csv(output_dir / "baseline_predictions.csv", index=False)
        pd.DataFrame(adapted.rows).to_csv(output_dir / "adapted_predictions.csv", index=False)
        _json_dump(output_dir / "fasta_matches.json", match_artifact)
        _json_dump(
            output_dir / "support_membership.json",
            [{"spec_idx": item.spec_idx, "score": item.score, "reference": item.match.reference} for item in support],
        )
        _json_dump(
            output_dir / "projected_labels.json",
            [{"spec_idx": item.spec_idx, **asdict(item.label)} for item in support],
        )
        torch.save(adapter.state_dict(), output_dir / "adapter.pt")
        (output_dir / "resolved_config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True), encoding="utf-8")

        eligible_pool = {candidate.spec_idx for candidate in candidates}
        support_indices = {candidate.spec_idx for candidate in support}

        metrics = {
            "baseline": partition_metrics(
                baseline.rows,
                baseline.predictions,
                adapted.targets,
                eligible_pool,
                support_indices,
                model.alphabet,
            ),
            "adapted": partition_metrics(
                adapted.rows,
                adapted.predictions,
                adapted.targets,
                eligible_pool,
                support_indices,
                model.alphabet,
            ),
            "support_count": len(support),
            "support_peptide_count": len({item.match.reference for item in support}),
            "adaptation_skipped": adaptation.skipped,
            "skip_reason": adaptation.reason,
            "encoder_adapter_norm": adaptation.encoder_norm,
            "decoder_adapter_norm": adaptation.decoder_norm,
            "fragment_tolerance_ppm": float(config.inference.precursor_mass_tol),
            "runtime_seconds": time.perf_counter() - started,
            "adaptation": adaptation_config.to_dict(),
        }
        _json_dump(output_dir / "metrics.json", metrics)
        return metrics
