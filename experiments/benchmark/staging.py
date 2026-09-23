"""Canonical on-pool paths and species-name normalization for the suite."""

from __future__ import annotations

import os
import tempfile
from functools import cache
from pathlib import Path

from experiments.benchmark.registry import CFG, load_models

DEFAULT_BASE = Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite")


def temporary_sibling(path: Path, *, suffix: str = ".tmp") -> Path:
    """Reserve a same-directory temporary path for atomic publication.

    Parameters
    ----------
    path : pathlib.Path
        Final artifact path whose directory and filename seed the temporary.
    suffix : str, default=".tmp"
        Suffix appended to the reserved filename.

    Returns
    -------
    pathlib.Path
        Existing empty temporary file. The caller owns publication and cleanup.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=suffix, dir=path.parent)
    os.close(descriptor)
    return Path(name)


def bench_root(runtag: str, base: Path = DEFAULT_BASE) -> Path:
    """Root for one suite run, e.g. ``.../benchmarks/suite_<runtag>``.

    ``BENCHMARK_SUITE_ROOT`` selects an exact campaign wave root when set,
    overriding both ``runtag`` and ``base``. Every scoring/reporting caller
    therefore resolves predictions and derived products under the same wave.

    Parameters
    ----------
    runtag : str
        Tag identifier for the suite run.
    base : Path, optional
        Base directory path, by default DEFAULT_BASE.

    Returns
    -------
    Path
        Root directory for the suite run.
    """
    override = os.environ.get("BENCHMARK_SUITE_ROOT")
    return Path(override).expanduser().resolve() if override else Path(base) / f"suite_{runtag}"


@cache
def _configured_prediction_dirs(config: Path) -> dict[str, dict[str, str]]:
    return {
        name: dict(model.prediction_dirs)
        for name, model in load_models(config).items()
        if model.prediction_dirs is not None
    }


def prediction_dir(root: Path, model: str, cell: str) -> Path:
    """Where a model's raw per-species predictions for a cell are staged.

    An explicit product registry selects exact directories, including missing
    replacement outputs. It never searches for another available prediction.

    Parameters
    ----------
    root : Path
        Root benchmark directory.
    model : str
        Model name.
    cell : str
        Benchmark cell identifier.

    Returns
    -------
    Path
        Directory path for staged predictions.
    """
    configured = _configured_prediction_dirs(CFG / "models.yaml")
    if configured:
        return Path(configured[model][cell])
    return root / "predictions" / model / cell


def metrics_path(root: Path, cell: str) -> Path:
    """Per-cell scored-metrics CSV.

    Parameters
    ----------
    root : Path
        Root benchmark directory.
    cell : str
        Benchmark cell identifier.

    Returns
    -------
    Path
        Path to the metrics CSV file.
    """
    return root / "metrics" / f"{cell}.csv"


def normalize_species(filename: str) -> str:
    """Strip extension and known suffixes to a canonical bare species key.

    Mirrors ``external_model_evals.external_model_helpers.extract_species_name``.

    Suffixes are stripped first (on the original-case name), then the result is
    lowercased and hyphens are replaced with underscores so that names like
    ``Chromera-Velia`` and ``Chromera_Velia`` map to the same key
    (``chromera_velia``).

    Parameters
    ----------
    filename : str
        Filename to normalize, with or without a directory component.

    Returns
    -------
    str
        Canonical species key: lowercase, hyphens replaced by underscores.

    Examples
    --------
    >>> from experiments.benchmark.staging import normalize_species
    >>> normalize_species("Mus-musculus_predictions.mztab")
    'mus_musculus'
    >>> normalize_species("Chromera-Velia.mgf") == normalize_species("Chromera_Velia.hdf")
    True
    """
    name = os.path.basename(filename)
    # Strip only KNOWN extensions, not via splitext: a species name like "H.-sapiens"
    # has an embedded dot, and splitext("H.-sapiens") -> ("H", ".-sapiens") would mangle
    # the bare stem to "h" while "H.-sapiens.mgf" -> "h._sapiens", desyncing the two.
    for ext in (".mgf", ".mztab", ".csv", ".tsv", ".hdf"):
        name = name.removesuffix(ext)
    for suffix in ("_predictions", "_reverse_false", "_default"):
        name = name.removesuffix(suffix)
    return name.lower().replace("-", "_")


def count_mgf_spectra(path: Path) -> int:
    """Count ``BEGIN IONS`` records in one MGF.

    Parameters
    ----------
    path : Path
        MGF file to scan.

    Returns
    -------
    int
        Exact number of spectra in the file.
    """
    marker = b"\nBEGIN IONS"
    overlap = len(marker) - 1
    count = 0
    tail = b""
    starts_with_marker = False
    with Path(path).open("rb") as handle:
        first = True
        while chunk := handle.read(8 * 1024 * 1024):
            if first:
                starts_with_marker = chunk.startswith(b"BEGIN IONS")
                first = False
            data = tail + chunk
            count += data.count(marker)
            tail = data[-overlap:]
    return count + int(starts_with_marker)
