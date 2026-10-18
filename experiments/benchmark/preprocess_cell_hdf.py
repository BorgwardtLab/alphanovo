"""Submit labelled species-MGF conversion to AlphaNovo reference HDFs.

The job runs the benchmark ``nine-species`` converter from this checkout in the
interpreter used to submit it. Existing HDFs are skipped; a conversion error
fails the job so the same command can be retried after correcting the input.
CPU resources come from the benchmark-preprocess compute configuration, with
an explicitly supplied target partition.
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


@app.command(help="Submit labelled species-MGF conversion to AlphaNovo HDFs.")
def submit(
    mgf_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False, resolve_path=True)],
    hdf_dir: Annotated[Path, typer.Argument(file_okay=False, resolve_path=True)],
    log_dir: Annotated[Path, typer.Argument(file_okay=False, resolve_path=True)],
    override: Annotated[list[str] | None, typer.Option(help="Hydra override; repeat for multiple values.")] = None,
    *,
    dry_run: Annotated[bool, typer.Option(help="Print resources and the command without submitting.")] = False,
) -> None:
    """Submit the serial MGF-to-HDF conversion workflow on a CPU partition.

    Parameters
    ----------
    mgf_dir : Path
        Source directory of labelled per-species MGF files.
    hdf_dir : Path
        Destination for matching ``<species>.hdf`` reference libraries.
    log_dir : Path
        Shared-storage directory for Submitit logs and the serialized command.
    override : list[str] or None
        Hydra overrides for the benchmark-preprocess compute configuration.
    dry_run : bool
        Print the submission without creating logs or submitting a job.
    """
    if not any(mgf_dir.glob("*.mgf")):
        raise typer.BadParameter(f"no .mgf files found in {mgf_dir}")
    with initialize_config_dir(version_base="1.3", config_dir=str(REPOSITORY_ROOT / "config")):
        config = compose(config_name="benchmark_preprocess", overrides=override or [])
    launcher = config.compute.submitit
    if not launcher.partition:
        raise typer.BadParameter("set compute.submitit.partition explicitly to the target CPU partition")
    assert launcher.nodes == launcher.tasks_per_node == 1, "conversion must run once, in one task on one node"
    launcher.submitit_folder = str(log_dir / "%j")
    command = SlurmCommand(
        [
            str(Path(sys.executable)),
            "-m",
            "experiments.benchmark.preprocess",
            "nine-species",
            str(mgf_dir),
            str(hdf_dir),
            "--skip-existing",
        ],
        REPOSITORY_ROOT,
        0,
    )
    if dry_run:
        typer.echo(
            json.dumps(
                {
                    "parameters": OmegaConf.to_container(launcher, resolve=True, throw_on_missing=True),
                    "commands": [{"argv": command.argv, "cwd": str(command.cwd)}],
                },
                indent=2,
            )
        )
        return
    executor = submitit_executor(launcher, python=Path(sys.executable))
    job = executor.submit(command)
    typer.echo(f"Submitted MGF conversion job: {job.job_id}")


if __name__ == "__main__":
    app()
