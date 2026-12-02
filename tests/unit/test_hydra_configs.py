"""Composition tests for repository Hydra presets."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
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


CARDS = sorted(path.stem for path in here("config/hardware").glob("*.yaml"))


def preset_settings(card: str) -> dict[str, object]:
    preset = OmegaConf.load(here("config/hardware") / f"{card}.yaml")
    return {f"{group}.{key}": value for group, settings in preset.items() for key, value in settings.items()}


@pytest.mark.parametrize("card", CARDS)
def test_inference_applies_hardware_preset(hydra_config, card: str) -> None:
    cfg = hydra_config(config_name="inference", overrides=[f"hardware={card}"])

    for key, value in preset_settings(card).items():
        assert OmegaConf.select(cfg, key) == value


@pytest.mark.parametrize("card", CARDS)
def test_training_batch_sizes_come_from_train_root(hydra_config, card: str) -> None:
    cfg = hydra_config(config_name="train", overrides=[f"hardware={card}"])
    train_root = OmegaConf.load(here("config/train.yaml"))

    assert cfg.loaders.train_batch_size == train_root.loaders.train_batch_size
    assert cfg.loaders.val_batch_size == train_root.loaders.val_batch_size
    for key, value in preset_settings(card).items():
        if not key.startswith("loaders."):
            assert OmegaConf.select(cfg, key) == value


def test_loader_selection_overrides_hardware(hydra_config) -> None:
    cfg = hydra_config(config_name="inference", overrides=["hardware=h100", "loaders=test"])
    fixture = OmegaConf.load(here("config/loaders/test.yaml"))

    assert cfg.loaders.train_batch_size == fixture.train_batch_size
    assert cfg.loaders.val_batch_size == fixture.val_batch_size


@pytest.mark.parametrize("root", ["train", "inference", "confidence_head"])
def test_cli_batch_size_overrides_hardware(hydra_config, root: str) -> None:
    cfg = hydra_config(config_name=root, overrides=["hardware=rtx5000", "loaders.val_batch_size=7"])
    assert cfg.loaders.val_batch_size == 7
    assert cfg.model.varlen is False


@pytest.mark.parametrize("card", CARDS)
def test_confidence_head_applies_hardware_preset(hydra_config, card: str) -> None:
    cfg = hydra_config(config_name="confidence_head", overrides=[f"hardware={card}"])

    for key, value in preset_settings(card).items():
        assert OmegaConf.select(cfg, key) == value


def test_test_root_keeps_fixture_batch_sizes(hydra_config) -> None:
    cfg = hydra_config(config_name="test")
    assert cfg.loaders.train_batch_size == cfg.loaders.val_batch_size == 8


def test_only_canonical_augmentation_presets_exist() -> None:
    names = {path.name for path in (Path(here()) / "config" / "augmentation").glob("*.yaml")}

    assert names == {"default.yaml", "none.yaml"}


def test_only_shared_inference_presets_exist_in_config() -> None:
    names = {path.name for path in (here() / "config/inference").iterdir()}

    assert names == {"default.yaml", "test.yaml"}


@pytest.mark.parametrize("config_name", ["train", "inference", "confidence_head"])
def test_nine_sp_filtered_composes_from_experiments(hydra_config, config_name: str) -> None:
    cfg = hydra_config(config_name=config_name, overrides=["inference=nine_sp_filtered"])

    assert cfg.inference.results.filename == "nine_sp_filtered_metaptcm_massive_hdf_results.csv"
