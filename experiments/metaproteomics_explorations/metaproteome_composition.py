"""Compare genus composition between acquisitions in the same replicate series.

Inputs are accepted peptide-spectrum matches, their genus assignments and the
acquisition groups. Each acquisition's genus counts are divided by its total
number of genus-assigned matches. Bray-Curtis distances compare those relative
counts between acquisitions. Outputs include pairwise distances and the numbers
of accepted and genus-assigned matches in each acquisition.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

COHORT_GROUPS = (
    ("Technical", "Technical replicates"),
    ("Workflow", "Workflow replicates"),
    ("Intra", "Intra-individual"),
    ("Inter", "Inter-individual"),
)


def genus_psm_braycurtis(
    observations: Path, lca: pd.DataFrame, cohort: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare relative genus counts between acquisitions in each replicate series.

    Parameters
    ----------
    observations : Path
        Accepted target peptide-spectrum matches from the pooled search,
        passing the configured reported-probability threshold.
    lca : pandas.DataFrame
        One entry per distinct normalized peptide, with its taxonomy search ``status``
        and genus assignment from the shared ancestor of all protein hits.
    cohort : pandas.DataFrame
        Acquisition names in ``sample`` and replicate-series labels in ``group``.

    Returns
    -------
    tuple of pandas.DataFrame
        Pairwise Bray-Curtis distances and per-acquisition counts/fractions of
        accepted and genus-assigned peptide-spectrum matches. Composition uses
        genus-assigned matches as its denominator, so an acquisition without a
        genus assignment raises an error.
    """
    genera = lca.loc[lca["status"].eq("complete_hit"), ["norm", "genus", "genus_taxid"]].dropna()
    psms = pd.read_parquet(
        observations, columns=["run", "normalized_sequence"], filters=[("search", "==", "augmented")]
    ).merge(genera, left_on="normalized_sequence", right_on="norm", how="left")
    accepted = psms.groupby("run").size().reindex(cohort["sample"], fill_value=0).to_numpy()
    counts = pd.crosstab(psms["run"], psms["genus_taxid"]).reindex(cohort["sample"], fill_value=0).to_numpy()
    totals = counts.sum(axis=1)
    if (totals == 0).any():
        raise ValueError("Genus PSM composition is undefined for an acquisition with zero assigned PSMs")
    distance = squareform(pdist(counts / totals[:, None], metric="braycurtis"))
    samples = cohort["sample"].to_numpy()
    pairs = [
        (display, samples[a], samples[b], distance[a, b])
        for code, display in COHORT_GROUPS
        for a, b in combinations(np.flatnonzero(cohort["group"].eq(code)), 2)
    ]
    qc = cohort[["sample", "group"]].copy()
    qc["accepted_psms"], qc["genus_assigned_psms"] = accepted, totals
    qc["genus_assigned_psm_fraction"] = totals / accepted
    return pd.DataFrame(pairs, columns=["group", "sample_a", "sample_b", "braycurtis"]), qc
