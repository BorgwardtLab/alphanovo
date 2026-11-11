"""Build the cross-species entrapment panels from the configured prediction and proteome directories."""

from collections.abc import Sequence
from pathlib import Path

import typer
from omegaconf import OmegaConf

from alphanovo.entrapment.panels import build_foreign_panel, build_shuffled_panel

PATHS = {
    name: Path(value)
    for name, value in OmegaConf.to_container(
        OmegaConf.load(Path(__file__).with_name("paths.yaml")), resolve=True
    ).items()
}
DEFAULT_PREDICTION_ROOT = PATHS["prediction_root"]
DEFAULT_OUTPUT_ROOT = PATHS["output_root"]
SCREENED_PANEL_PREFIX = "pseudo_fdr_screened"
INTACT_PANEL_PREFIX = "pseudo_fdr_intact"
DEFAULT_PROTEOME_DIR = PATHS["proteome_dir"]
CONTAMINANT_DIR = Path(__file__).resolve().parent / "contaminants"
DEFAULT_CONTAMINANT_FASTAS = (CONTAMINANT_DIR / "crap_ccp.fasta", CONTAMINANT_DIR / "haogroup_universal.fasta")
app = typer.Typer(add_completion=False)


@app.command()
def foreign(  # noqa: PLR0913
    target: str = typer.Option(...),
    entrap: str = typer.Option(...),
    out_dir: Path = typer.Option(...),
    prediction_root: Path = typer.Option(DEFAULT_PREDICTION_ROOT),
    proteome_dir: Path = typer.Option(DEFAULT_PROTEOME_DIR),
    contaminant_fastas: list[Path] = typer.Option(list(DEFAULT_CONTAMINANT_FASTAS)),
    universe_root: Path = typer.Option(
        None, help="Root holding the unselected predictions when admitted rows are a narrowed selection."
    ),
    universe_subdir: str = typer.Option("raw_beam10", help="Sub-directory of the unselected predictions."),
) -> None:
    """Build one contaminant-screened foreign-entrapment panel."""
    build_foreign_panel(
        target,
        entrap,
        out_dir,
        prediction_root,
        proteome_dir,
        contaminant_fastas,
        universe_root,
        universe_subdir,
    )


def build_panel(  # noqa: PLR0913
    target: str,
    entrap: str,
    out_dir: Path,
    prediction_root: Path = DEFAULT_PREDICTION_ROOT,
    proteome_dir: Path = DEFAULT_PROTEOME_DIR,
    contaminant_fastas: Sequence[Path] = DEFAULT_CONTAMINANT_FASTAS,
) -> None:
    """Build one panel of either arm.

    Lives here rather than beside the orchestration so that a process pool can
    pickle it by reference when the workflow module itself is ``__main__``.

    Parameters
    ----------
    target : str
        Species whose spectra and reference proteome are searched.
    entrap : str
        Donor species, or ``shuffled`` for the paired control.
    out_dir : pathlib.Path
        Fresh destination for the receipt and augmented FASTA files.
    prediction_root : pathlib.Path
        Root containing each species' prediction CSV.
    proteome_dir : pathlib.Path
        Directory containing the reference proteome FASTA files.
    contaminant_fastas : Sequence[pathlib.Path]
        Contaminant FASTAs screened against during filtering.
    """
    if entrap == "shuffled":
        build_shuffled_panel(target, out_dir, prediction_root, proteome_dir, contaminant_fastas)
    else:
        build_foreign_panel(target, entrap, out_dir, prediction_root, proteome_dir, contaminant_fastas)


@app.command()
def shuffled(  # noqa: PLR0913
    target: str = typer.Option(...),
    out_dir: Path = typer.Option(...),
    prediction_root: Path = typer.Option(DEFAULT_PREDICTION_ROOT),
    proteome_dir: Path = typer.Option(DEFAULT_PROTEOME_DIR),
    contaminant_fastas: list[Path] = typer.Option(list(DEFAULT_CONTAMINANT_FASTAS)),
    universe_root: Path = typer.Option(
        None, help="Root holding the unselected predictions when admitted rows are a narrowed selection."
    ),
    universe_subdir: str = typer.Option("raw_beam10", help="Sub-directory of the unselected predictions."),
) -> None:
    """Build one contaminant-screened shuffled-entrapment panel."""
    build_shuffled_panel(
        target,
        out_dir,
        prediction_root,
        proteome_dir,
        contaminant_fastas,
        universe_root,
        universe_subdir,
    )


if __name__ == "__main__":
    app()
