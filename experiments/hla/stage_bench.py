"""Stage bench-model prediction CSVs into an AlphaNovo-compatible directory layout.

The bench root holds one directory per model variant. Each model directory
contains 12 run subdirectories (3 TYW2 + 3 wt for each of 10ms and 3ms).
This script flattens that into ``data/bench/<model>/<dataset>/`` with symlinks
to the original ``*_predictions.csv`` files, so the existing AlphaNovo loader
in ``run_comparison.py`` can consume each model+dataset pair unchanged.

Pipeline
--------
::

    bench/<model>/<run>/<run>_predictions.csv
                    |
                    v
        data/bench/<model>/<dataset>/<run>_predictions.csv  (symlink)

The dataset is inferred from the substring ``_10ms_`` or ``_3ms_`` in the
filename. Existing symlinks pointing at the same target are left in place;
broken or mismatched symlinks are replaced.
"""

from pathlib import Path

import typer
from loguru import logger

app = typer.Typer()

DEFAULT_BENCH_ROOT = Path("/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/DDA/bench")
DEFAULT_STAGE_ROOT = Path(__file__).parent / "data" / "bench"


def infer_dataset(filename: str) -> str | None:
    """Infer the injection-time dataset (``10ms`` or ``3ms``) from a filename.

    Parameters
    ----------
    filename : str
        Prediction CSV filename containing either ``_10ms_`` or ``_3ms_``.

    Returns
    -------
    str | None
        ``"10ms"``, ``"3ms"``, or ``None`` if neither marker is present.
    """
    if "_10ms_" in filename:
        return "10ms"
    if "_3ms_" in filename:
        return "3ms"
    return None


def stage_symlink(source: Path, target: Path) -> str:
    """Create or refresh a symlink from ``target`` to ``source``.

    Parameters
    ----------
    source : Path
        Absolute path to the real prediction CSV.
    target : Path
        Path where the symlink should live.

    Returns
    -------
    str
        ``"created"``, ``"kept"``, or ``"refreshed"``.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() == source.resolve():
            return "kept"
        target.unlink()
        target.symlink_to(source)
        return "refreshed"
    if target.exists():
        raise FileExistsError(f"{target} exists and is not a symlink")
    target.symlink_to(source)
    return "created"


@app.command()
def main(
    bench_root: Path = typer.Option(
        DEFAULT_BENCH_ROOT, "--bench-root", help="Source directory with one subdir per model"
    ),
    stage_root: Path = typer.Option(
        DEFAULT_STAGE_ROOT, "--stage-root", help="Destination directory for the symlink farm"
    ),
) -> None:
    """Stage bench predictions into ``<stage-root>/<model>/<dataset>/``."""
    if not bench_root.is_dir():
        logger.error(f"Bench root not found: {bench_root}")
        raise typer.Exit(code=1)

    models = sorted(p for p in bench_root.iterdir() if p.is_dir())
    if not models:
        logger.error(f"No model directories found under {bench_root}")
        raise typer.Exit(code=1)

    logger.info(f"Found {len(models)} model directories under {bench_root}")
    counts = {"created": 0, "kept": 0, "refreshed": 0, "skipped": 0}

    for model_dir in models:
        csvs = sorted(model_dir.rglob("*_predictions.csv"))
        if not csvs:
            logger.warning(f"{model_dir.name}: no *_predictions.csv files found")
            continue
        for csv in csvs:
            dataset = infer_dataset(csv.name)
            if dataset is None:
                logger.warning(f"  skip {csv.name}: cannot infer 10ms/3ms")
                counts["skipped"] += 1
                continue
            target = stage_root / model_dir.name / dataset / csv.name
            action = stage_symlink(csv.resolve(), target)
            counts[action] += 1
        logger.info(
            f"{model_dir.name}: {len(csvs)} csvs staged "
            f"(created={counts['created']}, kept={counts['kept']}, refreshed={counts['refreshed']})"
        )

    logger.info(
        f"Done. created={counts['created']} kept={counts['kept']} refreshed={counts['refreshed']} skipped={counts['skipped']}"
    )


if __name__ == "__main__":
    app()
