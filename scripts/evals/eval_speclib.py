#!/usr/bin/env python3
"""
Script for evaluating a model on a spectral library file.
"""

import time
from pathlib import Path

import hydra
import pandas as pd
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here
from tqdm import tqdm
from alphapeptseq.model.runner import ModelRunner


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
    version_base="1.3",
    config_path=str(here() / "config" / "eval"),
    config_name="eval_speclib_config",
)
def main(eval_config: DictConfig) -> dict:
    """
    Main function to evaluate a model on a specified spectral library file.
    """
    logger.info(f"Effective configuration: {OmegaConf.to_yaml(eval_config)}")

    checkpoint_path_str = eval_config.get("model_checkpoint_path")
    if not checkpoint_path_str:
        raise ValueError(
            "Model checkpoint path ('model_checkpoint_path') is not defined in the configuration. "
            "Please set it in 'eval_speclib_config.yaml' or the main 'config.yaml'."
        )
    
    checkpoint_path = Path(checkpoint_path_str)
    if not checkpoint_path.exists():
        raise ValueError(f"Invalid model checkpoint path: {checkpoint_path_str}")
    logger.info(f"Using model checkpoint: {checkpoint_path}")

    model_runner = setup_model(eval_config, checkpoint_path_str)
    logger.info("Model setup complete.")

    data_file_path_str = eval_config.get("data_file_path")
    if not data_file_path_str:
        raise ValueError(
            "Data file path ('data_file_path') not specified in 'eval_speclib_config.yaml'."
        )

    data_file_path = Path(data_file_path_str)
    if not data_file_path.exists():
        logger.error(f"Data file not found: {data_file_path}")
        raise FileNotFoundError(f"Data file not found: {data_file_path}")

    logger.info(f"Evaluating data file: {data_file_path.name}")

    metrics = model_runner.evaluate(data_file_path)
    logger.info("Evaluation complete.")

    metrics["data_file"] = data_file_path.name
    metrics["model_checkpoint"] = str(checkpoint_path)
    metrics["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

    results_df = pd.DataFrame([metrics])

    output_dir_str = eval_config.get("output_dir", "./eval_speclib_results")
    output_dir = Path(output_dir_str)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_filename_override = eval_config.get("output_filename")
    if output_filename_override:
        output_filename = output_filename_override
    else:
        base_filename = data_file_path.stem
        output_filename = f"{base_filename}_eval_results.csv"
    
    output_path = output_dir / output_filename
    results_df.to_csv(output_path, index=False)
    logger.info(f"Results saved to: {output_path}")

    return {"evaluation_metrics": metrics, "results_path": str(output_path)}


if __name__ == "__main__":
    main()
