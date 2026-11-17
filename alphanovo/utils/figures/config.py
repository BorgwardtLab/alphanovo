"""Load figure inputs and settings without implicit configuration fallbacks."""

import os
from pathlib import Path

from omegaconf import OmegaConf


def load_config(path: Path, overrides: dict | None = None) -> dict:
    """Resolve interpolation and paths relative to the configuration file.

    Parameters
    ----------
    path : Path
        YAML configuration with explicit inputs, outputs and scientific settings.
    overrides : dict, optional
        Values merged over the file before interpolation, such as a level that its paths name.

    Returns
    -------
    dict
        Resolved configuration; input and output paths are absolute ``Path`` objects. A path
        may be a single value, a list, or a mapping of names to either. Symbolic links are
        kept, so files stored beside a link, such as a FASTA index, remain next to its path.
    """
    merged = OmegaConf.merge(OmegaConf.load(path), overrides or {})
    config = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    if not isinstance(config, dict):
        raise TypeError(f"Figure configuration must be a mapping: {path}")
    directory = path.resolve().parent
    for section in config.values():
        if not isinstance(section, dict):
            continue
        for name in ("inputs", "outputs"):
            section[name] = {key: _resolve(directory, value) for key, value in section[name].items()}
    config["layout"] = OmegaConf.to_container(
        OmegaConf.load(directory / config["layout"]), resolve=True, throw_on_missing=True
    )
    return config


def _resolve(directory: Path, value: str | list | dict) -> Path | list | dict:
    if isinstance(value, dict):
        return {key: _resolve(directory, item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve(directory, item) for item in value]
    return Path(os.path.normpath(directory / value))
