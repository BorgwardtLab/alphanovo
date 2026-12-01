"""Load validated bootstrap evidence for benchmark figures."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.benchmark.bootstrap_metrics import validate_outputs


@dataclass(frozen=True)
class BootstrapEvidence:
    """Validated direct summaries and raw replicates.

    Parameters
    ----------
    direct : pandas.DataFrame
        Validated per-model, per-metric bootstrap summaries.
    replicates : dict[tuple[str, str, str, str], numpy.ndarray]
        Replicate arrays keyed by dataset, species, model, and metric.
    """

    direct: pd.DataFrame
    replicates: dict[tuple[str, str, str, str], np.ndarray]


def load_bootstrap_evidence(prefixes: Sequence[Path]) -> BootstrapEvidence:
    """Validate and load direct summaries and raw replicate arrays.

    Parameters
    ----------
    prefixes : collections.abc.Sequence of pathlib.Path
        Bootstrap bundle prefixes. Each prefix identifies matching CSV, NPZ,
        and JSON files.

    Returns
    -------
    BootstrapEvidence
        Combined summaries and replicate arrays indexed by endpoint.

    Raises
    ------
    ValueError
        If bundle metadata, replicate arrays, or bootstrap keys are
        inconsistent or duplicated.
    """
    direct_frames: list[pd.DataFrame] = []
    replicates: dict[tuple[str, str, str, str], np.ndarray] = {}

    for supplied_prefix in prefixes:
        prefix = Path(supplied_prefix).with_suffix("")
        summary = validate_outputs(prefix)
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
            for row in summary.itertuples(index=False):
                key = (row.dataset, row.species, row.model, row.metric)
                if key in replicates:
                    raise ValueError(f"duplicate bootstrap key: {key}")
                replicates[key] = archive[f"{row.model}__{row.metric}"]
        direct_frames.append(summary)

    return BootstrapEvidence(pd.concat(direct_frames, ignore_index=True), replicates)
