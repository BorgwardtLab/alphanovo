"""Build native InstaNovo knapsacks inside the author's CPU environment."""

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import typer
from instanovo.constants import DEFAULT_INFERENCE_CONFIG_NAME, DEFAULT_INFERENCE_CONFIG_PATH
from instanovo.transformer.model import InstaNovo
from instanovo.transformer.predict import _setup_knapsack
from instanovo.utils.cli_utils import compose_config
from omegaconf import OmegaConf

from experiments.benchmark.artifacts import _write_json, file_identity
from experiments.benchmark.instanovo_knapsack import FILES, MODULE, _profile, _snapshot


def _config(profile: str) -> dict:
    _profile(profile)

    overrides = ["use_knapsack=true"]
    if profile == "instanovo-p":
        overrides.append("num_beams=5")
    config = compose_config(
        config_path=DEFAULT_INFERENCE_CONFIG_PATH,
        config_name=DEFAULT_INFERENCE_CONFIG_NAME if profile == "default" else profile,
        overrides=overrides,
    )
    return OmegaConf.to_container(config, resolve=True)


app = typer.Typer(help=__doc__, no_args_is_help=True, add_completion=False)


@app.command()
def describe(profile: str = typer.Option(...)) -> None:
    """Print native configuration without loading a model or constructing a chart.

    Parameters
    ----------
    profile : str
        Native inference profile, ``default`` or ``instanovo-p``.
    """
    typer.echo("KNAPSACK_CONFIG=" + json.dumps(_config(profile), sort_keys=True))


@app.command()
def generate(
    checkpoint: Path = typer.Option(..., exists=True, dir_okay=False),
    profile: str = typer.Option(..., help="default (InstaNovo and InstaNovo+) or instanovo-p"),
    destination: Path = typer.Option(..., help="New, never reused generation directory."),
) -> None:
    """Build a native CPU cache and publish after successful native generation.

    Parameters
    ----------
    checkpoint : pathlib.Path
        Native transformer checkpoint, never the refinement checkpoint.
    profile : str
        Native inference profile, ``default`` or ``instanovo-p``.
    destination : pathlib.Path
        New directory for generation evidence and immutable native artifacts.
    """
    _profile(profile)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise ValueError("run with CUDA_VISIBLE_DEVICES='' and python -B (no runtime bytecode writes)")
    checkpoint = checkpoint.resolve(strict=True)
    runtime = Path(sys.prefix).resolve(strict=True)
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    inputs = _snapshot(checkpoint, runtime)
    config = _config(profile)

    model, model_config = InstaNovo.load(
        str(checkpoint), override_config={"peak_embedding_dtype": "float32"} if config.get("mps", False) else None
    )
    if any(parameter.device.type != "cpu" for parameter in model.parameters()) or torch.cuda.is_initialized():
        raise ValueError("native knapsack production must remain CPU-only")
    if not Path(sys.modules[_setup_knapsack.__module__].__file__).resolve().is_relative_to(runtime):
        raise ValueError("native knapsack routine was imported outside the selected author runtime")
    model_metadata = {
        "model_config": OmegaConf.to_container(OmegaConf.create(model_config), resolve=True),
        "residue_masses": dict(model.residue_set.residue_masses),
        "residue_indices": dict(model.residue_set.residue_to_index),
    }
    started = {
        "schema_version": 1,
        "kind": "instanovo_native_knapsack_generation",
        "started_at": datetime.now(UTC).isoformat(),
        "profile": profile,
        "device": "cpu",
        "routine": "instanovo.transformer.predict._setup_knapsack",
        "command": [sys.executable, "-B", "-m", MODULE, *sys.argv[1:]],
        "config": config,
        "max_isotope_error": config.get("max_isotope_error", 1),
        "inputs": inputs,
        "transformer": model_metadata,
        "outputs": [str(destination / "knapsack" / name) for name in FILES],
    }
    generation = _write_json(destination / "generation.json", started)
    generation.chmod(0o444)
    generation_identity = file_identity(generation)

    knapsack = _setup_knapsack(model, config.get("max_isotope_error", 1))
    directory = destination / "knapsack"
    knapsack.save(str(directory))
    if torch.cuda.is_initialized():
        raise ValueError("native knapsack production initialized CUDA")
    for name in FILES:
        with (directory / name).open("rb") as handle:
            os.fsync(handle.fileno())
        (directory / name).chmod(0o444)
    directory.chmod(0o555)
    files = [file_identity(directory / name) for name in FILES]
    manifest = _write_json(
        destination / "manifest.json",
        {
            "schema_version": 1,
            "kind": "instanovo_native_knapsack",
            "state": "complete",
            "completed_at": datetime.now(UTC).isoformat(),
            "generation": generation_identity,
            "knapsack_path": str(directory),
            "files": files,
        },
    )
    manifest.chmod(0o444)
    destination.chmod(0o555)
    typer.echo(manifest)


if __name__ == "__main__":
    app()
