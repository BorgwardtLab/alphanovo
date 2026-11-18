"""Benchmark the model's performance across nine species datasets."""

from pathlib import Path
from typing import Any

import hydra
import pandas as pd
import submitit
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here
from tqdm import tqdm

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.runtime import ModelController
from alphanovo.utils.data import Results


def setup_executor(config: DictConfig) -> submitit.AutoExecutor:
    """Setup the executor for the nine species benchmark."""
    executor = submitit.AutoExecutor(folder=config.inference.compute.submitit.folder)
    executor.update_parameters(
        slurm_array_parallelism=config.inference.compute.submitit.array_parallelism,
        cpus_per_task=config.inference.compute.submitit.cpus_per_task,
        mem_gb=config.inference.compute.submitit.mem_gb,
        timeout_min=config.inference.compute.submitit.timeout_min,
        slurm_job_name=config.inference.compute.submitit.job_name,
        slurm_partition=config.inference.compute.submitit.partition,
        slurm_gres=config.inference.compute.submitit.gres,
    )
    return executor


def evaluate_species(
    species_name: str, config: DictConfig, model_controller: ModelController, results_by_species: list[Results]
) -> Results | dict[str, Any]:
    logger.info(f"Evaluating species: {species_name}")
    species_data_path = Path(config.inference.species_data_root) / (species_name.replace("_", "-") + ".hdf")

    if not species_data_path.exists():
        logger.warning(f"Data path not found for {species_name}: {species_data_path}")
        return {"path_not_found": species_data_path}

    results = model_controller.evaluate(species_data_path, name=species_name, include_fdr=False)
    results.log_results()

    results.save(Path(config.inference.results.path) / species_name)
    results.predictions = pd.DataFrame()  # type: ignore[assignment]

    return results


def save_results(results_by_species: list[Results], config: DictConfig) -> None:
    df_all = pd.DataFrame()
    for result in results_by_species:
        df = result.metrics_df.reset_index()
        df["name"] = result.name
        df["runtime"] = result.runtime
        df["timestamp"] = result.timestamp
        df_all = pd.concat([df_all, df])

    output_path = Path(config.inference.results.path) / Path(config.inference.results.filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(output_path)
    logger.info(f"Results from all species saved to: {output_path}")


@hydra.main(
    version_base="1.3",
    config_path=str(here() / "config"),
    config_name="train",
)
def main(config: DictConfig) -> None:
    """Main function to run the nine species benchmark."""
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")

    checkpoint_path = config.inference.model.checkpoint

    if not checkpoint_path or not Path(checkpoint_path).exists():
        raise ValueError(f"Invalid model checkpoint path: {checkpoint_path}")

    model_controller = ModelController(config)
    executor = setup_executor(config)
    results_by_species = {}

    with executor.batch():
        jobs = []
        for species_name, _species_info in tqdm(list(config.inference.species.items())):
            job = executor.submit(
                evaluate_species,
                species_name,
                config,
                model_controller,
                results_by_species,
            )
            jobs.append(job)

    results_by_species = [job.result() for job in jobs]

    save_results(results_by_species, config)


if __name__ == "__main__":
    main()
