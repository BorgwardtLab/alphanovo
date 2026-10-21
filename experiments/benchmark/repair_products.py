"""Rebuild benchmark products from configured paths and ordered Python commands."""

import concurrent.futures
import os
import subprocess
import sys
from pathlib import Path

import typer
from loguru import logger
from omegaconf import OmegaConf

app = typer.Typer(add_completion=False)
ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path) -> dict:
    """Resolve configured paths against the configuration file's directory.

    Parameters
    ----------
    path : pathlib.Path
        YAML configuration containing paths, environment and phases.

    Returns
    -------
    dict
        Configuration with absolute paths and resolved interpolations.
    """
    path = path.resolve(strict=True)
    config = OmegaConf.load(path)
    for name in config.paths:
        value = Path(os.path.expandvars(str(config.paths[name]))).expanduser()
        config.paths[name] = str((path.parent / value).resolve())
    settings = OmegaConf.to_container(config, resolve=True)
    if not settings["phases"] or settings["workers"] < 1:
        raise ValueError("configure at least one phase and a positive worker count")
    for name, commands in settings["phases"].items():
        if not name or not commands:
            raise ValueError("each phase requires a name and at least one command")
        for command in commands:
            if not command["module"].startswith("experiments."):
                raise ValueError("benchmark commands must select an experiments Python module")
    return settings


def _execute(command: list[str], directory: Path, *, record_name: str | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    name = record_name if record_name is not None else "command"
    logger.info("Running {}", " ".join(command))
    with (directory / f"{name}.log").open("w") as log:
        subprocess.run(command, cwd=ROOT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603 - configured module argv, no shell


def _execute_parallel(commands: list[list[str]], directory: Path, workers: int) -> None:
    """Run independent commands concurrently and propagate their failures.

    Parameters
    ----------
    commands : list[list[str]]
        Argument lists with disjoint output destinations.
    directory : pathlib.Path
        Directory for each command's log.
    workers : int
        Maximum number of concurrent commands.
    """
    if workers < 1:
        raise ValueError("parallel command workers must be positive")
    if not commands:
        return

    def execute(indexed: tuple[int, list[str]]) -> None:
        index, command = indexed
        _execute(command, directory, record_name=f"{index:04d}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(commands))) as pool:
        list(pool.map(execute, enumerate(commands)))


@app.command()
def run(
    config: Path = typer.Option(..., exists=True),
    phase: str = typer.Option("all", help="One configured phase or all phases in configuration order."),
) -> None:
    """Execute configured producers, rebuilding selected phases on every invocation.

    Parameters
    ----------
    config : pathlib.Path
        YAML file selecting input, output and scientific configuration paths.
    phase : str
        One configured phase, or ``all`` for dependency-ordered execution.
    """
    settings = load_config(config)
    selected = list(settings["phases"]) if phase == "all" else [phase]
    if any(name not in settings["phases"] for name in selected):
        raise typer.BadParameter(f"phase must be all or one of {list(settings['phases'])}")
    output = Path(settings["paths"]["output"])
    output.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    sink = logger.add(output / "rebuild.log")
    environment = {key: str(value) for key, value in settings["environment"].items()}
    previous = {key: os.environ.get(key) for key in environment}
    try:
        os.environ.update(environment)
        for name in selected:
            commands = [
                [sys.executable, "-m", command["module"], *map(str, command["arguments"])]
                for command in settings["phases"][name]
            ]
            _execute_parallel(commands, output / "logs" / name, settings["workers"])
            logger.info("{}: complete", name)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        logger.remove(sink)


if __name__ == "__main__":
    app()
