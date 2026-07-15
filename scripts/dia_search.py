"""Run the configured AlphaNovo DIA search workflow steps."""

import os
import subprocess
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from alphanovo.cli.dia_search import (
    DiaSearchStep,
    analyze_diann_report,
    extend_reference_fasta,
    load_dia_search_config,
    run_diann_search,
    submit_dia_search_pipeline,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)
Config = Annotated[Path, typer.Option(exists=True, readable=True, help="DIA search YAML configuration.")]
Overrides = Annotated[
    list[str] | None,
    typer.Option(
        "--set",
        metavar="KEY=VALUE",
        help="Override a DIA-NN orchestrator config key, winning over the YAML. Repeatable.",
    ),
]


def _parse_overrides(values: list[str] | None) -> dict[str, str]:
    """Parse repeated ``--set KEY=VALUE`` options into a mapping.

    Parameters
    ----------
    values : list[str] | None
        Raw ``KEY=VALUE`` strings.

    Returns
    -------
    dict[str, str]
        Parsed overrides, later values winning on a repeated key.

    Raises
    ------
    typer.BadParameter
        If an entry has no ``=``.
    """
    overrides = {}
    for item in values or []:
        key, separator, value = item.partition("=")
        if not separator:
            raise typer.BadParameter(f"--set expects KEY=VALUE, got {item!r}.")
        overrides[key.strip()] = value
    return overrides


@app.command("submit")
def submit(
    config: Config,
    skip_to: Annotated[
        DiaSearchStep,
        typer.Option("--skip-to", case_sensitive=False, help="First workflow step to submit."),
    ] = DiaSearchStep.INFERENCE,
    overrides: Overrides = None,
) -> None:
    """Submit the complete dependency-chained SLURM workflow.

    Parameters
    ----------
    config : pathlib.Path
        DIA search YAML configuration.
    skip_to : DiaSearchStep
        First workflow step to submit. Earlier steps are skipped.
    overrides : list[str] | None
        ``KEY=VALUE`` DIA-NN config overrides forwarded to the search job.
    """
    submit_dia_search_pipeline(config, Path(__file__).resolve().parents[1], skip_to, _parse_overrides(overrides))


@app.command("extend-fasta")
def extend_fasta(
    config: Config,
    predictions: Annotated[
        list[str] | None,
        typer.Option("--predictions", help="Override configured prediction CSV paths or glob patterns."),
    ] = None,
) -> None:
    """Build the configured extended FASTA.

    Parameters
    ----------
    config : pathlib.Path
        DIA search YAML configuration.
    predictions : list[str] | None
        Prediction CSV paths or glob patterns overriding the YAML value.
    """
    extend_reference_fasta(load_dia_search_config(config), predictions)


@app.command("generate-speclib")
def generate_speclib(config: Config) -> None:
    """Generate the configured DIA spectral library.

    Parameters
    ----------
    config : pathlib.Path
        DIA search YAML configuration.
    """
    settings = load_dia_search_config(config)
    script = Path(__file__).with_name("dia_search") / "generate_speclib.py"
    command = [
        "uv",
        "run",
        "--script",
        str(script),
        "--fasta",
        str(settings.output_dir / "extended.fasta"),
        "--output-dir",
        str(settings.output_dir),
        "--output-name",
        "speclib.tsv",
        "--mode",
        str(settings.speclib_mode),
        "--hla-threshold",
        str(settings.hla_threshold),
        "--missed-cleavages",
        str(settings.missed_cleavages),
        "--var-mods",
        ",".join(settings.var_mods),
        "--max-var-mods",
        str(settings.max_var_mods),
        "--min-len",
        str(settings.min_len),
        "--max-len",
        str(settings.max_len),
        "--charge-min",
        str(settings.charge_min),
        "--charge-max",
        str(settings.charge_max),
    ]
    if settings.binding_model is not None:
        command.extend(("--binding-model", str(settings.binding_model)))
    logger.info("Generating DIA spectral library.")
    # generate_speclib.py declares its peptdeep + CUDA-torch dependencies via PEP 723 metadata;
    # `uv run --script` provisions that locked environment independently of the repository
    # environment. VIRTUAL_ENV is dropped so the inner uv builds the script environment instead of
    # reusing the active project venv.
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    subprocess.run(command, check=True, env=env)  # noqa: S603


@app.command("search")
def search(
    config: Config,
    skip_first_search: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--skip-first-search/--no-skip-first-search", help="Reuse existing first-pass quantification."),
    ] = False,
    overrides: Overrides = None,
) -> None:
    """Run the configured DIA-NN search.

    Parameters
    ----------
    config : pathlib.Path
        DIA search YAML configuration.
    skip_first_search : bool
        Whether existing first-pass quantification is reused.
    overrides : list[str] | None
        ``KEY=VALUE`` DIA-NN config overrides, winning over the YAML.
    """
    search_dir = run_diann_search(
        load_dia_search_config(config),
        skip_first_search=skip_first_search,
        overrides=_parse_overrides(overrides),
    )
    logger.info("DIA-NN results are available in {}.", search_dir)


@app.command("analyze")
def analyze(config: Config) -> None:
    """Write the configured DIA search report.

    Parameters
    ----------
    config : pathlib.Path
        DIA search YAML configuration.
    """
    settings = load_dia_search_config(config)
    search_dir = settings.output_dir / f"search_{settings.dia_files.stem}_diann"
    analyze_diann_report(
        search_dir, settings.output_dir / "extended.fasta", settings.output_dir / "dia_search_report.txt"
    )


if __name__ == "__main__":
    app()
