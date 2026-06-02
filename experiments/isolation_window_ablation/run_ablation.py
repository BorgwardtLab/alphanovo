#!/usr/bin/env python3
"""Run precursor matching ablations for isolation-window scoring."""

from __future__ import annotations

from pathlib import Path

import hydra
import pandas as pd
from loguru import logger
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.model.distributed import teardown_distributed
from alphanovo.runtime import ModelController
from alphanovo.utils.data import Results
from alphanovo.utils.isolation_windows import validate_precursor_match_mode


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


if __name__ == "__main__":
    main()
