"""Populate the top-beam parquet cache for every benchmark's prediction directories.

A render reads each model's predictions through :func:`denovo_spectra.load_top_beam`, which caches its
normalised frame. Left to itself the first render after an inference campaign pays that cold cost
sequentially, one model at a time. Warming is embarrassingly parallel and the cost is filesystem
latency, so doing it up front with a pool turns a ~30 minute render into a ~5 minute one.

Safe to re-run: a directory whose fingerprint already matches its cache entry is skipped in
milliseconds, so this doubles as a check that every prediction directory is readable.
"""

import concurrent.futures
import glob
import os
import time
from dataclasses import dataclass

import typer
from loguru import logger

from experiments.immunopeptidomics.shared import denovo_spectra as ds

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"

# Every benchmark root that holds per-model prediction directories. Two layouts coexist: PXD006939
# HLA-I keeps AlphaNovo in ``predictions`` and competitors in ``predictions_<model>`` siblings, while
# the external benchmarks nest one directory per model under ``predictions/``.
BENCHMARK_ROOTS = (
    f"{IMMUNO}/pxd6939_hla1_bench",
    f"{IMMUNO}/external_bench/pxd6939",
    f"{IMMUNO}/external_bench/captan",
    f"{IMMUNO}/external_bench/abelin",
)

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class WarmResult:
    """Outcome of warming one prediction directory."""

    pred_dir: str
    rows: int
    seconds: float
    error: str | None


def prediction_dirs(roots: tuple[str, ...] = BENCHMARK_ROOTS) -> list[str]:
    """Every directory under ``roots`` that actually holds prediction CSVs.

    A directory is included only when it contains ``*_predictions.csv``: staging creates a model's
    output directory before its inference job writes anything, so existence is not evidence of a run.
    """
    found = set()
    for root in roots:
        for candidate in glob.glob(f"{root}/predictions*") + glob.glob(f"{root}/predictions/*"):
            if os.path.isdir(candidate) and glob.glob(f"{candidate}/*_predictions.csv"):
                found.add(candidate)
    return sorted(found)


def warm_one(pred_dir: str) -> WarmResult:
    """Load one directory through the cache, recording rows and elapsed time.

    Failures are captured rather than raised: one unreadable model must not abandon the other fifty,
    and the caller reports them together so a systematic problem is visible in one pass.
    """
    started = time.time()
    try:
        rows = len(ds.load_top_beam(pred_dir))
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        return WarmResult(pred_dir, 0, time.time() - started, f"{type(exc).__name__}: {exc}")
    return WarmResult(pred_dir, rows, time.time() - started, None)


@app.command()
def main(
    workers: int = typer.Option(6, help="Directories warmed concurrently."),
) -> None:
    """Warm the top-beam cache for every benchmark prediction directory."""
    dirs = prediction_dirs()
    if not dirs:
        raise FileNotFoundError(f"no prediction directories with CSVs under {BENCHMARK_ROOTS}")
    logger.info(f"warming {len(dirs)} prediction directories with {workers} workers")

    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(warm_one, dirs))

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
