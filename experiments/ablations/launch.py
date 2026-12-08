"""Launch configured ablation tasks through Hydra and Submitit."""

import hydra
from hydra.utils import call
from omegaconf import DictConfig


@hydra.main(version_base="1.3", config_path=".", config_name="launch")
def main(config: DictConfig) -> None:
    """Execute one configured task in the selected Hydra launcher."""
    call(config.task)


if __name__ == "__main__":
    main()
