"""Benchmark the model's performance across nine species datasets."""

import time
from pathlib import Path

import hydra
import pandas as pd
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here
from tqdm import tqdm

from alphapeptseq.model.runner import ModelRunner


def load_species_config() -> DictConfig:
    """Load the nine species configuration."""
    config_path = (
        here() / "experiments/species_benchmark" / "nine_species_benchmark.yaml"
    )
    return OmegaConf.load(config_path)


def setup_model(config: DictConfig, checkpoint_path: str) -> ModelRunner:
    """Initialize the model with the given checkpoint.

    Parameters
    ----------
    config : DictConfig
        The model configuration
    checkpoint_path : str
        Path to the model checkpoint

    Returns
    -------
    ModelRunner
        Initialized model runner
    """
    logger.info(f"Loading model from checkpoint: {checkpoint_path}")
    return ModelRunner(config, model_filename=checkpoint_path)


@hydra.main(
    version_base="1.3", config_path=str(here() / "config"), config_name="config"
)
def main(config: DictConfig) -> None:
    """Main function to run the nine species benchmark."""
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")

    species_config = load_species_config()

    checkpoint_path = config.model_checkpoint_path
    if not checkpoint_path or not Path(checkpoint_path).exists():
        raise ValueError(f"Invalid model checkpoint path: {checkpoint_path}")

    model_runner = setup_model(config, checkpoint_path)

    results_by_species = {}

    for species_name, species_info in tqdm(
        list(species_config.species.items())[:2]
    ):
        logger.info(f"Evaluating species: {species_name}")

        species_data_path = Path(species_config.species_data_root) / (
            species_name.replace("_", "-") + ".hdf"
        )

        if not species_data_path.exists():
            logger.warning(
                f"Data path not found for {species_name}: {species_data_path}"
            )
            continue

        # Evaluate and store metrics
        metrics = model_runner.evaluate(species_data_path)

        # Add timestamp and species info
        metrics["species"] = species_name
        metrics["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

        results_by_species[species_name] = metrics

        logger.info(f"Metrics for {species_name}:")
        for metric_name, value in metrics.items():
            logger.info(f"  {metric_name}: {value}")

    # Convert results to DataFrame for easier analysis
    results_df = pd.DataFrame.from_dict(results_by_species, orient="index")

    # Save results
    output_path = Path(species_config.output_dir) / Path(
        f"scaling_n_layers_{config.model.n_layers}_inference_metrics.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path)
    logger.info(f"Results saved to: {output_path}")

    return results_df


if __name__ == "__main__":
    main()
