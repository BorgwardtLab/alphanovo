"""Plate-well samples of peptide predictions.

Predictions are grouped by sample, the plate well (A1 to H12) of the acquisition they come from.
A pooled prediction file names each row's acquisition in its ``raw_name`` column. A file of one
acquisition carries the well in its directory or file name.
"""

import re
from pathlib import Path

import pandas as pd

from alphanovo.utils.data import PREDICTION_COLUMN_ACQUISITION

WELL_POSITION_PATTERN = re.compile(r"_([A-H]\d{1,2})(?:_|$)")


def well_position(name: str) -> str | None:
    """Return the plate well named in an acquisition, directory or file name.

    Parameters
    ----------
    name : str
        Name containing the well as an underscore-delimited token, such as ``HumanP1_B3``.

    Returns
    -------
    str or None
        The well, or None when the name contains none.

    Example
    -------
    >>> from alphanovo.utils.plate_wells import well_position
    >>> well_position("20251126_OA3_Eno03_16p3min_MW_DDA_HumanP1_B3")
    'B3'
    >>> well_position("unknown_dir") is None
    True
    """
    match = WELL_POSITION_PATTERN.search(name)
    return match.group(1) if match else None


def file_sample(path: Path) -> str:
    """Return the sample of a prediction file holding one acquisition.

    The well is looked up in the parent directory name first, then in the file name without its
    ``_predictions`` suffix. Without a well, the parent directory name is the sample.

    Parameters
    ----------
    path : pathlib.Path
        Prediction CSV.

    Returns
    -------
    str
        Well position or parent directory name.

    Example
    -------
    >>> from pathlib import Path
    >>> from alphanovo.utils.plate_wells import file_sample
    >>> file_sample(Path("results/HumanP1_B3/predictions.csv"))
    'B3'
    >>> file_sample(Path("alphanovo/Mouse_A10_predictions.csv"))
    'A10'
    >>> file_sample(Path("unknown_dir/predictions.csv"))
    'unknown_dir'
    """
    return well_position(path.parent.name) or well_position(path.stem.replace("_predictions", "")) or path.parent.name


def row_samples(predictions: pd.DataFrame, path: Path) -> list[str]:
    """Return the sample of every prediction row.

    Rows of a pooled file take the well of their ``raw_name`` acquisition, or the acquisition name
    when it contains no well. Rows of a single-acquisition file share the sample of the file.

    Parameters
    ----------
    predictions : pandas.DataFrame
        Prediction rows, with a ``raw_name`` column when the file pools acquisitions.
    path : pathlib.Path
        Prediction CSV the rows were read from.

    Returns
    -------
    list of str
        One sample per row, in row order.

    Example
    -------
    >>> from pathlib import Path
    >>> import pandas as pd
    >>> from alphanovo.utils.plate_wells import row_samples
    >>> pooled = pd.DataFrame({"raw_name": ["20251126_OA3_DDA_HumanP1_C7", "blank_run"]})
    >>> row_samples(pooled, Path("pooled/predictions.csv"))
    ['C7', 'blank_run']
    >>> row_samples(pd.DataFrame({"uncalibrated_score": [0.9, 0.8]}), Path("HumanP1_D2/predictions.csv"))
    ['D2', 'D2']
    """
    if PREDICTION_COLUMN_ACQUISITION in predictions.columns:
        return [well_position(name) or name for name in predictions[PREDICTION_COLUMN_ACQUISITION].astype(str)]
    return [file_sample(path)] * len(predictions)
