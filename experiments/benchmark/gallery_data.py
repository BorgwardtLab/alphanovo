"""Load validated bootstrap evidence for benchmark figures."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from experiments.benchmark.bootstrap_metrics import validate_outputs


def load_bootstrap_evidence(prefixes: Sequence[Path]) -> pd.DataFrame:
    """Combine the direct summaries from validated bootstrap bundles.

    Parameters
    ----------
    prefixes : collections.abc.Sequence of pathlib.Path
        Prefixes identifying matching CSV, NPZ and JSON statistical products.

    Returns
    -------
    pandas.DataFrame
        One summary per dataset, species, model and metric.

    Raises
    ------
    ValueError
        If a bootstrap bundle is inconsistent or multiple bundles contain the same endpoint.
    """
    summaries = pd.concat([validate_outputs(Path(prefix).with_suffix("")) for prefix in prefixes], ignore_index=True)
    keys = summaries[["dataset", "species", "model", "metric"]]
    duplicates = keys.loc[keys.duplicated()]
    if not duplicates.empty:
        raise ValueError(f"duplicate bootstrap key: {tuple(duplicates.iloc[0])}")
    return summaries
