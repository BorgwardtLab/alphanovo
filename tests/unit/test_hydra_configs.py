"""Composition tests for repository Hydra presets."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from pyprojroot import here


def test_v083_data_and_two_gpu_overrides_compose() -> None:
    """Production data composes with resource overrides on a queue preset."""
    with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
        cfg = compose(
            config_name="train",
            overrides=[
                "data=dais_metaptcm_v083_hf",
                "hydra/launcher=slurm_dais_h200_gpu1",
                "hydra.launcher.cpus_per_task=8",
                "hydra.launcher.tasks_per_node=2",
                "hydra.launcher.mem_gb=480",
                "~hydra.launcher.gpus_per_node",
                "~hydra.launcher.gpus_per_task",
                "hydra.launcher.additional_parameters.gres=gpu:h200:2",
            ],
            return_hydra_config=True,
        )

    assert cfg.data.version == "v0.8.3_holdout10"
    assert cfg.data.training_data_path.endswith("/v0.8.3_holdout10/train_peptdeep_bootstrap_5")
    assert cfg.data.validation_data_path.endswith(
        "/v0.8.3_holdout10/validation_deleaked_by_species/Monodelphis_domestica"
    )
    assert cfg.hydra.launcher.tasks_per_node == 2
    assert cfg.hydra.launcher.additional_parameters.gres == "gpu:h200:2"


def test_only_canonical_augmentation_presets_exist() -> None:
    names = {path.name for path in (Path(here()) / "config" / "augmentation").glob("*.yaml")}

    assert names == {"default.yaml", "none.yaml"}


def test_only_shared_inference_presets_exist_in_config() -> None:
    names = {path.name for path in (here() / "config/inference").iterdir()}

    assert names == {"default.yaml", "test.yaml"}


@pytest.mark.parametrize("config_name", ["train", "inference"])
def test_nine_sp_filtered_composes_from_experiments(hydra_config, config_name: str) -> None:
    cfg = hydra_config(config_name=config_name, overrides=["inference=nine_sp_filtered"])

    assert cfg.inference.results.filename == "nine_sp_filtered_metaptcm_massive_hdf_results.csv"
