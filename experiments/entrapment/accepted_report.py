"""DIA-NN report rows accepted by the plasma and Figure 6 analyses."""

from collections.abc import Collection
from pathlib import Path

import pandas as pd

from alphanovo.utils.dia_report import read_diann_report

LIMIT_COLUMNS = {"q_value_max": "Q.Value", "global_q_value_max": "Global.Q.Value", "pep_value_max": "PEP"}


def accepted_rows(frame: pd.DataFrame, policy: dict) -> pd.DataFrame:
    """Keep rows within every set confidence limit and at least the minimum peptide length.

    Parameters
    ----------
    frame : pandas.DataFrame
        DIA-NN report rows with ``Stripped.Sequence`` and the limited columns.
    policy : dict
        ``q_value_max``, ``global_q_value_max``, ``pep_value_max`` and ``min_peptide_length``, each
        inclusive. ``None`` turns one off.

    Returns
    -------
    pandas.DataFrame
        Accepted rows in their original order.
    """
    accepted = frame["Stripped.Sequence"].str.len().ge(policy["min_peptide_length"] or 0)
    for key, column in LIMIT_COLUMNS.items():
        if policy[key] is not None:
            accepted &= frame[column].le(policy[key])
    return frame.loc[accepted].copy()


def read_accepted_report(path: Path, policy: dict, columns: Collection[str]) -> pd.DataFrame:
    """Read the requested columns of a DIA-NN report and keep the rows :func:`accepted_rows` accepts."""
    limited = [column for key, column in LIMIT_COLUMNS.items() if policy[key] is not None]
    frame, _ = read_diann_report(path, sorted({*columns, *limited, "Stripped.Sequence"}))
    return accepted_rows(frame, policy)
