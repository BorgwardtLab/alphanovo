"""Populate the top-beam parquet cache for every benchmark's prediction directories.

A render reads each model's predictions through :func:`denovo_spectra.load_top_beam`, which caches its
normalised frame. Left to itself the first render after an inference campaign pays that cold cost
sequentially, one model at a time. Warming distributes that normalization across directories.

Path/schema-matched entries are reused without authenticating prediction contents.
Use --refresh after replacing predictions or saved alphabets, before refreshing figure data.
"""

import concurrent.futures
import os
import time
from dataclasses import dataclass
from functools import partial

import typer
from loguru import logger

from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"


app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class WarmResult:
    """Outcome of warming one prediction directory."""

    pred_dir: str
    rows: int
    seconds: float
    error: str | None


def prediction_dirs() -> list[tuple[str, str | None]]:
    """Registered available directories paired with their explicit native contract."""
    found = {}
    for benchmark in BENCHMARKS.values():
        for model, directory in benchmark.pred_dirs.items():
            if ds.has_predictions(directory):
                contract = benchmark.alphabet_contract(model)
                if directory in found and found[directory] != contract:
                    raise ValueError(f"prediction directory has conflicting alphabet contracts: {directory}")
                found[directory] = contract
    return sorted(found.items())


def warm_one(prediction: tuple[str, str | None], *, refresh: bool = False) -> WarmResult:
    """Warm one prediction directory and record its spectrum count and elapsed time.

    Parameters
    ----------
    prediction : tuple[str, str | None]
        Prediction directory and optional saved native alphabet.
    refresh : bool, optional
        Recompute normalization rather than reusing a schema-valid cache.

    Returns
    -------
    WarmResult
        Spectrum count and elapsed time, or the captured failure for this directory.
    """
    pred_dir, alphabet_contract = prediction
    started = time.time()
    try:
        rows = len(ds.load_top_beam(pred_dir, alphabet_contract=alphabet_contract, refresh=refresh))
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        return WarmResult(pred_dir, 0, time.time() - started, f"{type(exc).__name__}: {exc}")
    return WarmResult(pred_dir, rows, time.time() - started, None)


@app.command()
def main(
    workers: int = typer.Option(6, help="Directories warmed concurrently."),
    *,
    refresh: bool = typer.Option(default=False, help="Rebuild normalized predictions after input or alphabet changes."),
) -> None:
    """Warm the top-beam cache for every benchmark prediction directory."""
    dirs = prediction_dirs()
    if not dirs:
        raise FileNotFoundError("no registered prediction directories contain CSVs")
    logger.info(f"warming {len(dirs)} prediction directories with {workers} workers")

    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(partial(warm_one, refresh=refresh), dirs))

    failures = [r for r in results if r.error]
    for r in results:
        name = os.path.relpath(r.pred_dir, IMMUNO)
        if r.error:
            logger.error(f"{name}: {r.error}")
        else:
            logger.info(f"{name}: {r.rows:,} rows in {r.seconds:.1f}s")
    logger.info(
        f"warmed {len(results) - len(failures)}/{len(results)} directories "
        f"in {time.time() - started:.0f}s ({sum(r.rows for r in results):,} rows)"
    )
    if failures:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
