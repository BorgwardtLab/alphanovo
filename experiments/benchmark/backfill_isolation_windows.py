"""Submit species isolation-window backfills in the prepared AlphaRaw environment.

Each Submitit array task runs ``backfill_five_species_cell.py SPECIES`` from its
Pixi project so the extraction script can import its adjacent ``iso_extract.py``.
CPU resources come from the isolation-backfill compute configuration; the target
partition must be supplied explicitly.
"""

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from alphanovo.utils.submitit import SlurmCommand, submitit_executor

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
app = typer.Typer(add_completion=False)


@app.command(help="Submit one isolation-window backfill per configured species.")
def submit(
    rawiso: Annotated[Path, typer.Argument(exists=True, file_okay=False, resolve_path=True)],
    log_dir: Annotated[Path, typer.Argument(help="Submitit log directory on shared storage.")],
    override: Annotated[list[str] | None, typer.Option(help="Hydra override; repeat for multiple values.")] = None,
    *,
    dry_run: Annotated[bool, typer.Option(help="Print resources and commands without submitting.")] = False,
) -> None:
    """Submit one isolation-window backfill per configured species.

    Parameters
    ----------
    rawiso : Path
        Prepared Pixi project containing the extraction script and environment.
    log_dir : Path
        Directory for Submitit task logs and serialized commands.
    override : list[str] or None
        Hydra overrides for the compute launcher and species selection.
    dry_run : bool
        Print the resolved submission without creating logs or submitting jobs.
    """
    python = rawiso / ".pixi/envs/default/bin/python"
    for path in (python, rawiso / "backfill_five_species_cell.py", rawiso / "iso_extract.py"):
        if not path.is_file():
            raise typer.BadParameter(f"prepared AlphaRaw environment lacks {path}")
    with initialize_config_dir(version_base="1.3", config_dir=str(REPOSITORY_ROOT / "config")):
        config = compose(config_name="isolation_backfill", overrides=override or [])
    species = list(config.species)
    if not species or any(not isinstance(name, str) or not name for name in species):
        raise typer.BadParameter("species must be a nonempty list of names")
    if len(set(species)) != len(species):
        raise typer.BadParameter("species names must be unique")
    launcher = config.compute.submitit
    if not launcher.partition:
        raise typer.BadParameter("set compute.submitit.partition explicitly to the target CPU partition")
    assert launcher.nodes == launcher.tasks_per_node == 1, (
        "each species backfill must run once, in a single task on one node"
    )
    launcher.submitit_folder = str(log_dir.resolve() / "%j")
    parameters = OmegaConf.to_container(launcher, resolve=True, throw_on_missing=True)
    commands = [
        SlurmCommand([str(python), "backfill_five_species_cell.py", name], rawiso, index)
        for index, name in enumerate(species)
    ]
    if dry_run:
        typer.echo(
            json.dumps(
                {
                    "parameters": parameters,
                    "commands": [{"argv": command.argv, "cwd": str(command.cwd)} for command in commands],
                },
                indent=2,
            )
        )
        return
    executor = submitit_executor(launcher, python=Path(sys.executable))
    with executor.batch():
        jobs = [executor.submit(command) for command in commands]
    typer.echo("Submitted species backfills: " + ", ".join(str(job.job_id) for job in jobs))


if __name__ == "__main__":
    app()
