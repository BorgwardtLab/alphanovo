"""Concatenate per-(model,cell) long tables into the master table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLS = ["model", "dataset", "species", "metric", "value"]


def build_master_table(longs: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate long tables, dropping empties, with stable column order.

    Parameters
    ----------
    longs : list[pd.DataFrame]
        List of long-format DataFrames with columns matching COLS.

    Returns
    -------
    pd.DataFrame
        Concatenated DataFrame with column order ["model","dataset","species","metric","value"].

    Raises
    ------
    ValueError
        If no metrics to aggregate (all inputs are None or empty).
    """
    frames = [df for df in longs if df is not None and not df.empty]
    if not frames:
        raise ValueError("no metrics to aggregate")
    return pd.concat(frames, ignore_index=True)[COLS]


def write_master(table: pd.DataFrame, root: Path) -> tuple[Path, Path]:
    """Write the master table as CSV + parquet under ``root``.

    Parameters
    ----------
    table : pd.DataFrame
        Master table to write.
    root : Path
        Output directory (created if it doesn't exist).

    Returns
    -------
    tuple[Path, Path]
        (csv_path, parquet_path).
    """
    root.mkdir(parents=True, exist_ok=True)
    csv, parq = root / "master_table.csv", root / "master_table.parquet"
    table.to_csv(csv, index=False)
    table.to_parquet(parq, index=False)
    return csv, parq
