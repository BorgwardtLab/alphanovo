"""Re-index InstaNovo beam CSVs from 0-indexed to 1-indexed columns.

The HuggingFace InstaNovo beam CSVs use 0-indexed beam columns
(``preds_beam_0`` through ``preds_beam_49``). The calibration pipeline
expects 1-indexed columns (``preds_beam_1`` through ``preds_beam_50``).

This script rewrites only the CSV header line and streams the remaining
data bytes unchanged, so it handles arbitrarily large files (tested up
to 15.7 GB) without loading them into memory.

Usage
-----
    uv run python experiments/new_benchmark/01_data_preparation/reindex_instanovo_beams.py \\
        --input-dir winnow_splits/ \\
        --output-dir winnow_splits/reindexed/

    # Single file:
    uv run python experiments/new_benchmark/01_data_preparation/reindex_instanovo_beams.py \\
        --input-dir winnow_splits/ \\
        --output-dir winnow_splits/reindexed/ \\
        --pattern "general_train_beams.csv"
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import DATA_ROOT  # noqa: E402

app = typer.Typer(help="Re-index InstaNovo beam CSV columns from 0-indexed to 1-indexed.")

BEAM_COL_RE = re.compile(r"^(preds_beam_|log_probs_beam_|token_log_probs_)(\d+)$")


def build_rename_map(columns: list[str]) -> dict[str, str]:
    """Build a column rename mapping: shift beam indices by +1.

    Parameters
    ----------
    columns : list[str]
        Original column names from the CSV header.

    Returns
    -------
    dict[str, str]
        Mapping from old column name to new column name.
        Only beam-indexed columns are included.
    """
    rename = {}
    for col in columns:
        m = BEAM_COL_RE.match(col)
        if m:
            prefix, idx = m.group(1), int(m.group(2))
            rename[col] = f"{prefix}{idx + 1}"
    return rename


def reindex_file(input_path: Path, output_path: Path) -> None:
    """Rewrite the header of a beam CSV, streaming the rest unchanged.

    Parameters
    ----------
    input_path : Path
        Source CSV with 0-indexed beam columns.
    output_path : Path
        Destination CSV with 1-indexed beam columns.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_path, "rb") as fin:
        header_bytes = fin.readline()
        header = header_bytes.decode("utf-8").rstrip("\r\n")
        columns = header.split(",")

        rename_map = build_rename_map(columns)
        if not rename_map:
            logger.warning(
                "No beam columns found in {}, copying unchanged",
                input_path.name,
            )
            fin.seek(0)
            with open(output_path, "wb") as fout:
                shutil.copyfileobj(fin, fout)
            return

        new_columns = [rename_map.get(c, c) for c in columns]
        new_header = ",".join(new_columns) + "\n"

        logger.info(
            "Renaming {} beam columns in {} (e.g. {} -> {})",
            len(rename_map),
            input_path.name,
            list(rename_map.keys())[0],
            list(rename_map.values())[0],
        )

        with open(output_path, "wb") as fout:
            fout.write(new_header.encode("utf-8"))
            shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)

    input_size = input_path.stat().st_size
    output_size = output_path.stat().st_size
    logger.info(
        "  {} -> {} ({:.1f} GB)",
        input_path.name,
        output_path.name,
        output_size / 1e9,
    )
    if abs(input_size - output_size) > 1024:
        logger.warning(
            "  Size mismatch: input={} output={} (delta={})",
            input_size,
            output_size,
            output_size - input_size,
        )


def validate_reindexed(original: Path, reindexed: Path) -> bool:
    """Spot-check that re-indexing is correct.

    Reads the first few data rows and verifies that ``log_probs_beam_1``
    in the re-indexed file matches ``log_probs_beam_0`` in the original,
    and that ``log_probs_beam_1`` matches the ``log_probs`` column.

    Parameters
    ----------
    original : Path
        Original 0-indexed CSV.
    reindexed : Path
        Re-indexed 1-indexed CSV.

    Returns
    -------
    bool
        True if validation passes.
    """
    import pandas as pd

    n_check = 5
    orig = pd.read_csv(original, nrows=n_check)
    reidx = pd.read_csv(reindexed, nrows=n_check)

    if "log_probs_beam_0" not in orig.columns:
        logger.warning("Original has no log_probs_beam_0, skipping validation")
        return True

    if "log_probs_beam_1" not in reidx.columns:
        logger.error("Re-indexed file missing log_probs_beam_1")
        return False

    ok = True

    lp0_orig = orig["log_probs_beam_0"].values
    lp1_reidx = reidx["log_probs_beam_1"].values
    if not (lp0_orig == lp1_reidx).all():
        logger.error("log_probs_beam_0 (orig) != log_probs_beam_1 (reindexed)")
        ok = False

    if "log_probs" in reidx.columns:
        lp_top = reidx["log_probs"].values
        if not (lp_top == lp1_reidx).all():
            logger.warning("log_probs != log_probs_beam_1 (may differ for InstaNovo+)")

    beam_cols = [c for c in reidx.columns if BEAM_COL_RE.match(c)]
    beam_indices = sorted({int(BEAM_COL_RE.match(c).group(2)) for c in beam_cols})
    if beam_indices[0] != 1:
        logger.error("Lowest beam index is {}, expected 1", beam_indices[0])
        ok = False
    if 0 in beam_indices:
        logger.error("Beam index 0 still present after re-indexing")
        ok = False

    if ok:
        logger.info("  Validation passed for {}", reindexed.name)
    return ok


@app.command()
def reindex(
    input_dir: Annotated[
        Path,
        typer.Option(help="Directory containing *_beams.csv files"),
    ] = DATA_ROOT / "winnow_splits",
    output_dir: Annotated[
        Path,
        typer.Option(help="Output directory for re-indexed CSVs"),
    ] = DATA_ROOT / "winnow_splits" / "reindexed",
    pattern: Annotated[
        str,
        typer.Option(help="Glob pattern for beam CSV files"),
    ] = "*_beams.csv",
    validate: Annotated[
        bool,
        typer.Option(help="Run spot-check validation after re-indexing"),
    ] = True,
) -> None:
    """Re-index all beam CSVs in input-dir from 0-indexed to 1-indexed."""
    beam_files = sorted(input_dir.glob(pattern))
    if not beam_files:
        logger.error("No files matching '{}' in {}", pattern, input_dir)
        raise typer.Exit(1)

    logger.info("Found {} beam CSV files to re-index", len(beam_files))

    all_ok = True
    for bf in beam_files:
        out = output_dir / bf.name
        reindex_file(bf, out)

        if validate:
            if not validate_reindexed(bf, out):
                all_ok = False

    if all_ok:
        logger.info("All files re-indexed successfully")
    else:
        logger.error("Some validations failed")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
