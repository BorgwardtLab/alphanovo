#!/usr/bin/env python3
"""Run precursor matching ablations for isolation-window scoring."""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
import torch
from loguru import logger
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.model.distributed import gather_all_predictions, teardown_distributed
from alphanovo.model.outputs import InferenceOutput
from alphanovo.runtime import ModelController
from alphanovo.utils.data import Results
from alphanovo.utils.isolation_windows import ISOLATION_WINDOW_COLUMNS, validate_precursor_match_mode


def _resolve_peak_paths(config: DictConfig) -> list[Path]:
    peak_path = Path(config.inference.peak_path)
    if not peak_path.is_dir():
        return [peak_path]

    hdf_files = sorted(peak_path.glob("*.hdf"))
    if hdf_files:
        return hdf_files
    return sorted(peak_path.glob("**/*.hdf"))


def _clone_config(config: DictConfig) -> DictConfig:
    return OmegaConf.create(OmegaConf.to_container(config, resolve=False))


def _ablation_output_dir(config: DictConfig) -> Path:
    configured = config.isolation_window_ablation.output_dir
    if configured is not None:
        return Path(configured)
    if config.inference.output_path is None:
        raise ValueError(
            "Set inference.output_path or isolation_window_ablation.output_dir before running the ablation."
        )
    return Path(config.inference.output_path) / "isolation_window_ablation"


def _mode_list(config: DictConfig) -> list[str]:
    modes = config.isolation_window_ablation.modes
    if not isinstance(modes, (list, ListConfig)) or len(modes) == 0:
        raise ValueError("isolation_window_ablation.modes must contain at least one mode.")
    return [validate_precursor_match_mode(str(mode)) for mode in modes]


def _configure_for_mode(
    config: DictConfig,
    mode: str,
    *,
    output_dir: Path,
    section: str,
) -> DictConfig:
    mode_config = _clone_config(config)
    section_config = config.isolation_window_ablation[section]
    with open_dict(mode_config):
        mode_config.inference.precursor_match_mode = mode
        mode_config.inference.output_path = str(output_dir)
        mode_config.model.prediction_method = section_config.prediction_method
        mode_config.model.use_constraints = bool(section_config.use_constraints)
        mode_config.model.n_beams = int(section_config.n_beams)
        mode_config.model.num_return_sequences = int(section_config.num_return_sequences)
    return mode_config


def _run_evaluation(config: DictConfig, *, name: str) -> Results | None:
    controller = ModelController(config)
    try:
        results = controller.evaluate(_resolve_peak_paths(config), name=name)
    finally:
        teardown_distributed()
    return results


def _predict_raw(config: DictConfig) -> tuple[ModelController, InferenceOutput, timedelta] | None:
    controller = ModelController(config)
    controller.initialize_trainer()
    controller.initialize_model(load_weights=True)
    controller.initialize_data_module(test_paths=_resolve_peak_paths(config))
    controller.datamodule.setup(stage="test", annotated=True)

    tic = time.time()
    predictions = controller.trainer.predict(controller.model, controller.datamodule)
    toc = time.time()
    predictions = gather_all_predictions(predictions)
    if not predictions:
        teardown_distributed()
        return None

    output = InferenceOutput.concat(predictions, controller.model.alphabet)
    return controller, output, timedelta(seconds=toc - tic)


def _as_beam_tensor(output: InferenceOutput) -> tuple[torch.Tensor, torch.Tensor]:
    if output.prediction is None:
        raise ValueError("Inference output does not contain predictions.")
    if output.conf is None:
        raise ValueError("Inference output does not contain confidence scores; reranking requires scores.")

    predictions = output.prediction
    scores = output.conf
    if predictions.dim() == 2:
        predictions = predictions.unsqueeze(1)
    if scores.dim() == 1:
        scores = scores.unsqueeze(1)
    return predictions, scores


def _strip_special_tokens(tokens: list[int], controller: ModelController) -> list[int]:
    special = {
        controller.model.alphabet.padding_idx,
        controller.model.alphabet.cls_idx,
        controller.model.alphabet.eos_idx,
    }
    return [int(token) for token in tokens if int(token) not in special]


def _candidate_rows(controller: ModelController, output: InferenceOutput) -> pd.DataFrame:
    predictions, scores = _as_beam_tensor(output)
    if output.precursors is None or output.spec_idx is None:
        raise ValueError("Inference output must contain precursors and spec_idx for ablation scoring.")

    rows: list[dict[str, Any]] = []
    batch_size, num_candidates, _ = predictions.shape
    for spectrum_row in range(batch_size):
        precursor = output.precursors[spectrum_row]
        charge = int(precursor[1].item())
        truth_tokens = output.gt_tokens[spectrum_row].tolist() if output.gt_tokens is not None else None
        stripped_truth = _strip_special_tokens(truth_tokens, controller) if truth_tokens is not None else None
        isolation_values = (
            output.isolation_windows[spectrum_row].tolist()
            if output.isolation_windows is not None
            else [None, None, None]
        )
        for candidate_rank in range(num_candidates):
            token_ids = [int(token) for token in predictions[spectrum_row, candidate_rank].tolist()]
            stripped_prediction = _strip_special_tokens(token_ids, controller)
            rows.append(
                {
                    "spectrum_row": spectrum_row,
                    "spec_idx": int(output.spec_idx[spectrum_row].item()),
                    "candidate_rank": candidate_rank,
                    "raw_score": float(scores[spectrum_row, candidate_rank].item()),
                    "truth": truth_tokens,
                    "peptide_prediction": token_ids,
                    "is_correct": stripped_truth == stripped_prediction if stripped_truth is not None else None,
                    "prec_charge": charge,
                    "prec_mz": float(precursor[2].item()),
                    "predicted_mz": controller.model.alphabet.get_sequence_mass(token_ids, charge),
                    ISOLATION_WINDOW_COLUMNS[0]: isolation_values[0],
                    ISOLATION_WINDOW_COLUMNS[1]: isolation_values[1],
                    ISOLATION_WINDOW_COLUMNS[2]: isolation_values[2],
                }
            )
    return pd.DataFrame(rows)


def _score_candidates(
    controller: ModelController,
    output: InferenceOutput,
    candidates: pd.DataFrame,
    modes: list[str],
) -> pd.DataFrame:
    predictions, scores = _as_beam_tensor(output)
    if output.precursors is None:
        raise ValueError("Inference output must contain precursors for ablation scoring.")

    scored_frames = []
    previous_mode = controller.model.precursor_match_mode
    try:
        for mode in modes:
            controller.model.precursor_match_mode = mode
            matches = controller.model._compute_precursor_match_mask(
                predictions,
                output.precursors,
                output.isolation_windows,
            )
            scored = candidates.copy()
            scored["ablation_mode"] = mode
            scored["matches_precursor"] = matches.reshape(-1).detach().cpu().numpy()
            adjusted = scores - (~matches).to(dtype=scores.dtype)
            scored["adjusted_score"] = adjusted.reshape(-1).detach().cpu().numpy()
            scored_frames.append(scored)
    finally:
        controller.model.precursor_match_mode = previous_mode

    return pd.concat(scored_frames, ignore_index=True)


def _top1(scored: pd.DataFrame) -> pd.DataFrame:
    return (
        scored.sort_values(
            ["ablation_mode", "spectrum_row", "adjusted_score", "candidate_rank"],
            ascending=[True, True, False, True],
        )
        .groupby(["ablation_mode", "spectrum_row"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )


def _summarize_reranking(scored: pd.DataFrame, top1: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode, group in scored.groupby("ablation_mode", sort=False):
        mode_top1 = top1[top1["ablation_mode"] == mode]
        summary = {
            "ablation_mode": mode,
            "n_spectra": int(group["spectrum_row"].nunique()),
            "n_candidates": len(group),
            "candidate_match_rate": float(group["matches_precursor"].mean()),
            "top1_match_rate": float(mode_top1["matches_precursor"].mean()),
            "mean_top1_score": float(mode_top1["adjusted_score"].mean()),
        }
        if group["is_correct"].notna().any():
            summary["top1_exact_match_rate"] = float(mode_top1["is_correct"].mean())
            summary["oracle_topk_exact_match_rate"] = float(group.groupby("spectrum_row")["is_correct"].max().mean())
        rows.append(summary)
    return pd.DataFrame(rows)


def _run_full_decoding(config: DictConfig, output_dir: Path, modes: list[str]) -> None:
    rows = []
    for mode in modes:
        logger.info(f"Running full decoding ablation mode: {mode}")
        mode_dir = output_dir / "full_decoding" / mode
        mode_config = _configure_for_mode(config, mode, output_dir=mode_dir, section="full_decoding")
        results = _run_evaluation(mode_config, name=mode)
        if results is None:
            continue
        results.save(mode_dir)
        row = {
            "ablation_mode": mode,
            "runtime_seconds": results.runtime.total_seconds() if results.runtime is not None else None,
            "predictions_path": str(mode_dir / f"{mode}_predictions.csv"),
            "metrics_path": str(mode_dir / f"{mode}_metrics.csv") if results.metrics_df is not None else None,
        }
        if results.metrics:
            row.update(results.metrics)
        pd.DataFrame([row]).to_csv(mode_dir / f"{mode}_summary.csv", index=False)
        rows.append(row)
    if len(rows) > 1:
        summary = pd.DataFrame(rows)
        summary.to_csv(output_dir / "full_decoding_summary.csv", index=False)


def _run_offline_reranking(config: DictConfig, output_dir: Path, modes: list[str]) -> None:
    candidate_mode = validate_precursor_match_mode(str(config.isolation_window_ablation.offline_rerank.candidate_mode))
    if candidate_mode != "none":
        raise ValueError("offline_rerank.candidate_mode must be 'none' so reranking starts from unpenalized scores.")
    logger.info(f"Generating offline reranking candidates with mode: {candidate_mode}")
    candidate_dir = output_dir / "offline_rerank" / "candidate_generation"
    candidate_config = _configure_for_mode(config, candidate_mode, output_dir=candidate_dir, section="offline_rerank")
    raw = _predict_raw(candidate_config)
    if raw is None:
        return
    controller, output, runtime = raw
    try:
        rerank_dir = output_dir / "offline_rerank"
        rerank_dir.mkdir(parents=True, exist_ok=True)
        candidates = _candidate_rows(controller, output)
        scored = _score_candidates(controller, output, candidates, modes)
        top1 = _top1(scored)
        summary = _summarize_reranking(scored, top1)
        summary["candidate_generation_mode"] = candidate_mode
        summary["candidate_generation_runtime_seconds"] = runtime.total_seconds()

        candidates.to_csv(rerank_dir / "candidates.csv", index=False)
        scored.to_csv(rerank_dir / "scored_candidates.csv", index=False)
        top1.to_csv(rerank_dir / "reranked_top1.csv", index=False)
        summary.to_csv(rerank_dir / "rerank_summary.csv", index=False)
    finally:
        teardown_distributed()


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="config")
def main(config: DictConfig) -> None:
    """Run configured isolation-window ablation."""
    if "isolation_window_ablation" not in config:
        raise ValueError("Load the experiment config with +isolation_window_ablation=default.")
    if config.inference.model.checkpoint is None:
        raise ValueError("Set inference.model.checkpoint before running the ablation.")
    if config.inference.peak_path is None:
        raise ValueError("Set inference.peak_path before running the ablation.")

    logger.info(f"Config: {OmegaConf.to_yaml(config)}")
    output_dir = _ablation_output_dir(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    modes = _mode_list(config)

    if config.isolation_window_ablation.full_decoding.enabled:
        _run_full_decoding(config, output_dir, modes)
    if config.isolation_window_ablation.offline_rerank.enabled:
        _run_offline_reranking(config, output_dir, modes)


if __name__ == "__main__":
    main()
