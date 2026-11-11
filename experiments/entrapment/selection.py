"""Select each species' entrapment candidates at a 5% pseudo-FDR.

The cross-species panels take their candidates from the AlphaNovo predictions of each target
species' DDA run. A reference-only FragPipe search of that run, against the species' proteome
and the contaminant FASTAs, labels the spectra it identifies. ``alphanovo.cli.pseudo_fdr`` then
sets the lowest score at which at least 95% of the labelled predictions above it agree with
their label, as for the Figure 5 metaproteome, and drops predictions above that cutoff that
contradict their label. The panel build reads the selected predictions and the cutoff.

Commands
--------
label    write the search and pseudo-FDR configurations of each target species and submit one
         SLURM job per species that runs the search and then the selection
export   write each species' selected predictions with the columns of its prediction CSV

Outputs go to ``<panel-root>/<species>/pseudo_fdr_selection/``: the search inputs and
configurations, the search under ``search/``, the cutoff and accepted predictions under
``pseudo_fdr/`` and the selected predictions under ``predictions/``.

Run from the repository root::

    uv run python -m experiments.entrapment.selection label
    uv run python -m experiments.entrapment.selection export
"""

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.cli import dda_search, pseudo_fdr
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

app = typer.Typer(add_completion=False, help=__doc__)


def _write_reference(proteome: Path, contaminant_fastas: Sequence[Path], destination: Path) -> None:
    with destination.open("x", encoding="utf-8") as handle:
        for path in (proteome, *contaminant_fastas):
            handle.write(path.read_text(encoding="utf-8").rstrip("\n") + "\n")


def _search_config(directory: Path, cpu_partition: str) -> DictConfig:
    overrides = {
        "paths.target_decoy_fasta": str(directory / "target_decoy.faa"),
        "paths.fragpipe_workflow": str(directory / "search.workflow"),
        "paths.fragpipe_manifest": str(directory / "search.fp-manifest"),
        "paths.output_dir": str(directory / "search"),
        "workflow.hardware.cpu_partition": cpu_partition,
        "workflow.executor.folder": str(directory / "logs" / "%j"),
    }
    with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
        return compose(
            config_name="dda_search", overrides=[f"{key}={json.dumps(value)}" for key, value in overrides.items()]
        )


@app.command()
def label(
    species: list[str] = typer.Option(TARGETS, help="Target species to label and select."),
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

        _write_reference(_proteome_path(name, proteome_dir), contaminant_fastas, directory / "reference.fasta")
        dda_search.prepare_target_decoys(directory / "reference.fasta", directory / "target_decoy.faa")
        search_config = _search_config(directory, cpu_partition)
        (directory / "search.fp-manifest").write_text(
            f"{mzml}\t{search_config.msfragger.experiment}\t\tDDA\n", encoding="utf-8"
        )
        dda_search.prepare_fragpipe_workflow(
            search_config, directory / "target_decoy.faa", directory / "search.workflow"
        )
        OmegaConf.save(search_config, directory / "search.yaml", resolve=True)
        OmegaConf.save(
            OmegaConf.create(
                {
                    "paths": {"output_dir": str(directory / "pseudo_fdr")},
                    "acquisitions": {mzml.stem: str(prediction)},
                    "search": str(directory / "search.yaml"),
                    "mass_equiv_max_substitutions": MASS_EQUIV_MAX_SUBSTITUTIONS,
                }
            ),
            directory / "pseudo_fdr.yaml",
        )
        pseudo_fdr.main(directory / "pseudo_fdr.yaml")
        logger.info("Submitted the selection of {}", name)


@app.command()
def export(
    species: list[str] = typer.Option(TARGETS, help="Target species whose selection is exported."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
) -> None:
    """Write the selected rows of each species' prediction CSV for the panel build."""
    for name in species:
        directory = panel_root / name / SELECTION_DIRECTORY
        prediction = _prediction_path(name, panel_root)
        accepted = pd.read_csv(directory / "pseudo_fdr" / "accepted_predictions.csv", usecols=["spec_idx"])
        predictions = pd.read_csv(prediction)
        selected = predictions[predictions["spec_idx"].isin(accepted["spec_idx"])]
        if len(selected) != len(accepted):
            raise ValueError(f"{len(accepted)} accepted predictions match {len(selected)} rows of {prediction}")
        destination = directory / "predictions" / prediction.name
        destination.parent.mkdir(exist_ok=False)
        selected.to_csv(destination, index=False)
        logger.info("{}: selected {} of {} predictions", name, len(selected), len(predictions))


if __name__ == "__main__":
    app()
