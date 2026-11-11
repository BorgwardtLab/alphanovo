"""Select each species' entrapment candidates at a 5% pseudo-FDR.

The cross-species panels take their candidates from the AlphaNovo predictions of each target
species' DDA run. ``alphanovo.cli.pseudo_fdr`` searches that run against the species' proteome
and the contaminant FASTAs, labels the spectra the search identifies and sets the lowest score at
which at least 95% of the labelled predictions above it agree with their label, as for the
Figure 5 metaproteome. Predictions above that cutoff that contradict their label are dropped.
The panel build reads the accepted predictions and the cutoff.

Outputs go to ``<panel-root>/<species>/pseudo_fdr_selection/``: the search and pseudo-FDR
configurations, the reference-only search under ``reference_search/`` and the cutoff and
accepted predictions under ``pseudo_fdr/``. One SLURM job per species runs the search and then
the selection.

Run from the repository root::

    uv run python -m experiments.entrapment.selection
"""

import json
from pathlib import Path

import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.cli import pseudo_fdr
from alphanovo.entrapment.panels import (
    MASS_EQUIV_MAX_SUBSTITUTIONS,
    SELECTION_DIRECTORY,
    _prediction_path,
    _proteome_path,
)
from experiments.entrapment.build import DEFAULT_CONTAMINANT_FASTAS, DEFAULT_PROTEOME_DIR, PATHS
from experiments.entrapment.dia import PAIRS

TARGETS = [target for target, _ in PAIRS]
DEFAULT_PANEL_ROOT = PATHS["panel_root"]


def _search_config(directory: Path, cpu_partition: str) -> DictConfig:
    overrides = {
        "paths.output_dir": str(directory / "reference_search"),
        "workflow.hardware.cpu_partition": cpu_partition,
        "workflow.executor.folder": str(directory / "logs" / "%j"),
    }
    with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
        return compose(
            config_name="dda_search", overrides=[f"{key}={json.dumps(value)}" for key, value in overrides.items()]
        )


def main(
    species: list[str] = typer.Option(TARGETS, help="Target species to select candidates for."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
    proteome_dir: Path = typer.Option(DEFAULT_PROTEOME_DIR),
    contaminant_fastas: list[Path] = typer.Option(list(DEFAULT_CONTAMINANT_FASTAS)),
    cpu_partition: str = typer.Option("p.hpcl93"),
) -> None:
    """Submit the reference-only search and pseudo-FDR selection of each species."""
    for name in species:
        directory = panel_root / name / SELECTION_DIRECTORY
        directory.mkdir(exist_ok=False)
        (mzml,) = (panel_root / name / "mzML").glob("*_DDA.mzML")
        prediction = _prediction_path(name, panel_root)
        if prediction.name != f"{mzml.stem}_predictions.csv":
            raise ValueError(f"{prediction} does not belong to {mzml}")

        OmegaConf.save(_search_config(directory, cpu_partition), directory / "search.yaml", resolve=True)
        references = [_proteome_path(name, proteome_dir), *contaminant_fastas]
        OmegaConf.save(
            OmegaConf.create(
                {
                    "paths": {"output_dir": str(directory / "pseudo_fdr")},
                    "acquisitions": {mzml.stem: str(prediction)},
                    "search": {
                        "config": str(directory / "search.yaml"),
                        "reference_fastas": [str(path) for path in references],
                        "spectra": [str(mzml)],
                    },
                    "mass_equiv_max_substitutions": MASS_EQUIV_MAX_SUBSTITUTIONS,
                }
            ),
            directory / "pseudo_fdr.yaml",
        )
        pseudo_fdr.main(directory / "pseudo_fdr.yaml")
        logger.info("Submitted the selection of {}", name)


if __name__ == "__main__":
    typer.run(main)
