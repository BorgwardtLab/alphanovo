"""Launch one MN5 training rank inside the shared Singularity environment."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False, context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
PROJECT = Path(__file__).resolve().parents[2]
MN5_PROJECT = Path("/gpfs/projects/ehpc608")


@app.command()
def main(
    context: typer.Context,
    container: Annotated[Path, typer.Option(envvar="MN5_CONTAINER")] = MN5_PROJECT / "containers/python-3.12.sif",
    venv: Annotated[Path | None, typer.Option(envvar="MN5_VENV")] = None,
    checkpoint_root: Annotated[Path, typer.Option()] = MN5_PROJECT / "checkpoints",
) -> None:
    """Run training with literal Hydra overrides forwarded after ``--``."""
    environment = dict(os.environ)
    job_id = environment["SLURM_JOB_ID"]
    selected_venv = venv if venv is not None else MN5_PROJECT / environment["USER"] / "alphanovo_venv"
    interpreter = selected_venv / "bin/python"
    for required in (container, selected_venv):
        if not required.exists():
            raise FileNotFoundError(f"Required MN5 runtime is missing: {required}")
    data_prefix = MN5_PROJECT / "metaptcm"
    if not data_prefix.is_dir():
        raise FileNotFoundError(f"MN5 training data is missing: {data_prefix}")
    checkpoint = checkpoint_root / job_id
    checkpoint.mkdir(parents=True, exist_ok=True)
    log_directory = PROJECT / "logs/mn5"
    configure_logging(log_directory / f"train_{job_id}_{environment['SLURM_PROCID']}.log")
    command = [
        "singularity",
        "exec",
        "--nv",
        "--bind",
        "/gpfs:/gpfs",
        "--pwd",
        str(PROJECT),
        str(container),
        str(interpreter),
        "scripts/train.py",
        "+mn5=multinode",
        f"training.checkpoint.model_save_folder_path={checkpoint}",
        f"logs.prefix={log_directory}",
        *context.args,
    ]
    assert command.count("+mn5=multinode") == 1
    logger.info("Starting MN5 training rank {} for job {}", environment["SLURM_PROCID"], job_id)
    with TemporaryDirectory(prefix="mn5_", dir="/tmp") as temporary:
        environment.update(
            SINGULARITY_TMPDIR=temporary,
            SINGULARITYENV_TMPDIR=temporary,
            SINGULARITYENV_WANDB_MODE=environment.get("WANDB_MODE", "offline"),
            SINGULARITYENV_NCCL_DEBUG="INFO",
            SINGULARITYENV_NCCL_IB_DISABLE="0",
        )
        subprocess.run(command, cwd=PROJECT, env=environment, check=True)  # noqa: S603 - literal argv, no shell


if __name__ == "__main__":
    app()
