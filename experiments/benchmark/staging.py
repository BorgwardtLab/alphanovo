"""Locations and atomic output helpers shared by benchmark figures."""

import os
import tempfile
from pathlib import Path


def temporary_sibling(path: Path, *, suffix: str = ".tmp") -> Path:
    """Reserve a same-directory temporary file for an atomic output replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=suffix, dir=path.parent)
    os.close(descriptor)
    return Path(name)


def bench_root(runtag: str) -> Path:
    """Locate the benchmark suite used for a run.

    Parameters
    ----------
    runtag : str
        Run identifier used for local outputs.

    Returns
    -------
    pathlib.Path
        Resolved ``BENCHMARK_SUITE_ROOT`` or the local ``outputs/benchmark/suite_<runtag>`` directory.
    """
    selected = os.environ.get("BENCHMARK_SUITE_ROOT")
    return Path(selected).expanduser().resolve() if selected else Path("outputs/benchmark") / f"suite_{runtag}"


def normalize_species(filename: str) -> str:
    """Resolve known reference filenames to their benchmark species identifier."""
    name = Path(filename).name
    for extension in (".mgf", ".mztab", ".csv", ".tsv", ".hdf"):
        name = name.removesuffix(extension)
    for suffix in ("_predictions", "_reverse_false", "_default"):
        name = name.removesuffix(suffix)
    return name.lower().replace("-", "_")
