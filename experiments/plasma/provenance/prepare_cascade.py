"""Read cascade settings and size its CPU allocation."""

import re
from pathlib import Path

import typer

from experiments.plasma.provenance.provenance_common import load_config
from experiments.plasma.provenance.run_cascade import _validate_mmseqs_query_policy

app = typer.Typer(add_completion=False)


@app.command()
def main(config_path: Path) -> None:
    """Print the cascade CPU and memory requests from the selected configuration.

    Parameters
    ----------
    config_path : pathlib.Path
        Plasma configuration containing projection and provenance sections.
    """
    config = load_config(config_path, "provenance")
    projection = load_config(config_path, "projection")
    if Path(config["stage1_dir"]).resolve() != Path(projection["output_dir"]).resolve():
        raise ValueError("Projection output and cascade stage1_dir must identify the same directory")
    for path in (projection["output_dir"], config["airr_matching_dir"], config["output_dir"]):
        if Path(path).exists():
            raise FileExistsError(f"Choose a fresh output directory: {path}")
    for key in ("workers", "threads", "framework_workers"):
        if type(config[key]) is not int or not 1 <= config[key] <= 128:
            raise ValueError(f"{key} must be an integer from 1 to 128")
    _validate_mmseqs_query_policy(config)
    target_memory_gib = config["mmseqs_target_memory_gib"]
    if type(target_memory_gib) is not int or target_memory_gib < 1:
        raise ValueError("mmseqs_target_memory_gib must be a positive integer")
    match = re.fullmatch(r"([1-9][0-9]*)([MG])", config["memory_limit"])
    if match is None:
        raise ValueError("memory_limit must be an integer followed by M or G")
    memory_mib = int(match[1]) * (1024 if match[2] == "G" else 1)
    cpus = max(config["workers"], config["threads"], config["framework_workers"])
    typer.echo(f"{cpus} {memory_mib + target_memory_gib * 1024 + 16384}M")


if __name__ == "__main__":
    app()
