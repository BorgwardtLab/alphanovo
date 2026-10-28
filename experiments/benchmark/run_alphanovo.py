"""Naming-agnostic AlphaNovo benchmark entry point.

Globs all *.hdf files in ``inference.species_data_root`` and evaluates each
one sequentially, bypassing the species-name reconstruction in
nine_species_benchmark.py that breaks for filenames with underscores.
"""

from pathlib import Path

import hydra
import pandas as pd
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401
from alphanovo.runtime import ModelController
from alphanovo.utils.benchmark_inputs import validate_hdf


def _validate_inputs(hdf_paths: list[Path], output_dir: Path, precursor_match_mode: str) -> None:
    for hdf_path in hdf_paths:
        validate_hdf(hdf_path, precursor_match_mode=precursor_match_mode)
        prediction_path = output_dir / hdf_path.stem / f"{hdf_path.stem}_predictions.csv"
        if prediction_path.exists() or prediction_path.is_symlink():
            raise FileExistsError(f"use a fresh AlphaNovo prediction path: {prediction_path}")


@hydra.main(
    version_base="1.3",
    config_path=str(here() / "config"),
    config_name="train",
)
def main(config: DictConfig) -> None:
    """Evaluate AlphaNovo on every HDF file found in ``inference.species_data_root``.

    Validates required config keys, globs HDF files from the data root (naming-agnostic),
    evaluates each sequentially, saves per-species results, and writes an aggregated CSV.

    Parameters
    ----------
    config : DictConfig
        Hydra configuration object. Must contain:
        - ``inference.model.checkpoint`` — path to AlphaNovo checkpoint
        - ``inference.species_data_root`` — directory containing ``*.hdf`` files
        - ``inference.results.path`` — output directory
        - ``inference.results.filename`` — aggregated CSV filename

    Raises
    ------
    ValueError
        If the checkpoint path is missing or does not exist, if ``species_data_root``
        is not set, or if no HDF files are found in ``species_data_root``.
    """
    logger.info(f"Config:\n{OmegaConf.to_yaml(config)}")

    checkpoint_path = config.inference.model.checkpoint
    if not checkpoint_path or not Path(checkpoint_path).exists():
        raise ValueError(f"Invalid model checkpoint path: {checkpoint_path}")

    species_data_root = config.inference.species_data_root
    if not species_data_root:
        raise ValueError("inference.species_data_root must be set to a non-empty path")

    root_path = Path(species_data_root)
    if root_path.is_file():
        hdf_paths = [root_path]
    else:
        hdf_paths = sorted(root_path.glob("*.hdf"))
    if not hdf_paths:
        raise ValueError(f"No HDF files found in species_data_root: {species_data_root}")

    _validate_inputs(hdf_paths, Path(config.inference.results.path), config.inference.precursor_match_mode)

    model_controller = ModelController(config)
    results_by_species = []

    for hdf_path in hdf_paths:
        logger.info(f"Evaluating: {hdf_path.name}")
        if config.inference.compute_metrics:
            config.inference.references = [
                {"path": str(hdf_path.resolve()), "dataset": "benchmark", "species": hdf_path.stem}
            ]
        result = model_controller.evaluate([hdf_path], name=hdf_path.stem)
        if result is None:
            logger.warning(f"Skipping {hdf_path.stem}: evaluate returned None (non-rank-0 in DDP)")
            continue
        if result.metrics_df is not None:
            result.log_results()
        destination = Path(config.inference.results.path) / hdf_path.stem
        result.save(destination)
        result.predictions = pd.DataFrame()
        results_by_species.append(result)

    frames = []
    for result in results_by_species:
        metrics = result.metrics_df["value"].to_dict() if result.metrics_df is not None else {}
        row = {"name": result.name, "runtime": result.runtime, "timestamp": result.timestamp, **metrics}
        frames.append(pd.DataFrame([row]))
    df_all = pd.concat(frames, ignore_index=True)

    output_path = Path(config.inference.results.path) / Path(config.inference.results.filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(output_path, index=False)
    logger.info(f"Results from all species saved to: {output_path}")


if __name__ == "__main__":
    main()
