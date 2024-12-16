"""Benchmark the model's performance across nine species datasets."""

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
from pyprojroot import here
import pandas as pd
import time

from alphapeptseq.model.model_runner import ModelRunner


def load_species_config() -> DictConfig:
    """Load the nine species configuration."""
    config_path = here() / "experiments/species_benchmark" / "nine_species_benchmark.yaml"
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
    # Load species config
    species_config = load_species_config()

    # Setup model
    checkpoint_path = species_config.model_checkpoint_path
    if not checkpoint_path or not Path(checkpoint_path).exists():
        raise ValueError(f"Invalid model checkpoint path: {checkpoint_path}")

    model_runner = setup_model(config, checkpoint_path)

    # Store results for each species
    results_by_species = {}

    # Evaluate each species
    for species_name, species_info in species_config.species.items():
        logger.info(f"Evaluating species: {species_name}")

        # Construct path to HDF file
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
    output_path = (
        Path(species_config.output_dir)
        / Path(species_config.filename)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path)
    logger.info(f"Results saved to: {output_path}")

    return results_df


if __name__ == "__main__":
    main()
