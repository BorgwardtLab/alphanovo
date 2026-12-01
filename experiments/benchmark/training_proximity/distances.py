"""Measure exact minimum backbone edit distance to the full training reference."""

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein


def nearest_training(queries: list[str], reference: list[str], workers: int) -> pd.DataFrame:
    """Search every reference sequence and retain a minimum-distance witness.

    Parameters
    ----------
    queries, reference : list of str
        Nonempty I/L-normalized peptide backbones. Queries form one memory-bounded batch.
    workers : int
        Number of RapidFuzz worker threads.

    Returns
    -------
    pandas.DataFrame
        Query backbone, exact integer minimum distance and one training witness.
    """
    assert queries
    assert reference
    assert workers > 0
    assert all(queries)
    assert all(reference)
    assert max(map(len, queries + reference)) < np.iinfo(np.int16).max
    distances = process.cdist(queries, reference, scorer=Levenshtein.distance, dtype=np.int16, workers=workers)
    indices = distances.argmin(axis=1)
    distances_min = distances[np.arange(len(queries)), indices]
    witnesses = [reference[index] for index in indices]
    return pd.DataFrame({"seq_il": queries, "distance_min": distances_min, "training_witness": witnesses})
