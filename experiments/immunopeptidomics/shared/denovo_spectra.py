"""Load standardized backbone predictions for HLA motif analyses."""

from pathlib import Path

import pandas as pd

from experiments.benchmark.evaluation import ENTRY_KEYS
from experiments.immunopeptidomics.shared.input_evidence import entry_keys


def load_top_beam(path: str | Path) -> pd.DataFrame:
    """Read and validate formatted top-beam predictions.

    Parameters
    ----------
    path : str or Path
        Standardized prediction Parquet.

    Returns
    -------
    pd.DataFrame
        One prediction per supplied prepared entry with a numeric score and an
        I/L-normalized backbone for each valid emission.
    """
    frame = pd.read_parquet(path)
    required = {*ENTRY_KEYS, "pep_pred", "score", "emitted", "valid", "pred_masses"}
    if not required <= set(frame):
        raise ValueError(f"normalized prediction table is missing {sorted(required - set(frame))}")
    entry_keys(frame)
    if not frame[["emitted", "valid"]].isin([True, False]).all().all():
        raise ValueError("emitted and valid must be explicit boolean flags")
    if (frame.valid & ~frame.emitted).any():
        raise ValueError("an abstention cannot have a valid predicted backbone")
    if not frame.loc[frame.valid, "pep_pred"].str.fullmatch(r"[ACDEFGHKLMNPQRSTVWY]+").all():
        raise ValueError("valid backbones must be nonempty and I/L-normalized")
    if not frame.loc[~frame.valid, "pep_pred"].eq("").all():
        raise ValueError("invalid predictions must have no matchable backbone")
    frame["score"] = pd.to_numeric(frame.score, errors="raise")
    return frame
