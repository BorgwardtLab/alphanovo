"""Own-donor membership and counting units for the shuffled-query framework null."""

from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance.framework_matching import framework_pairs, ncbi_framework_pairs

REGION_COLUMNS = ["pair_id", "donors", "left_framework_region", "right_framework_region"]


def full_pair_library(airr_path: Path, ncbi_path: Path, donors: list[str]) -> tuple:
    """Deduplicate normalized sequence pairs and union their donor memberships.

    AIRR rows contribute the donors supporting that record. NCBI domains are
    shared by all donors, including when an identical pair also occurs in AIRR.
    """
    rows = (
        (
            pair.left_sequence,
            pair.right_sequence,
            ",".join(pair.donors) if pair.source_kind == "airr" else ",".join(donors),
            pair.left_framework_region,
            pair.right_framework_region,
            pair.source_kind,
        )
        for pair in chain(framework_pairs(airr_path), ncbi_framework_pairs(ncbi_path))
    )
    frame = pd.DataFrame.from_records(
        rows, columns=["left", "right", "donors", "left_framework_region", "right_framework_region", "source"]
    )
    normalized = [frame.pop(side).map(normalize_peptide_sequence) for side in ("left", "right")]
    codes, sequences = pd.factorize(pd.concat(normalized, ignore_index=True), sort=True)
    pair_index = pd.MultiIndex.from_arrays([codes[: len(frame)], codes[len(frame) :]])
    pair_ids, unique_pairs = pd.factorize(pair_index, sort=True)
    pairs = np.asarray(unique_pairs.tolist(), dtype=np.int32).reshape(-1, 2)
    frame.insert(0, "pair_id", pair_ids)
    memberships = [set() for _ in pairs]
    donor_index = {donor: i for i, donor in enumerate(donors)}
    labels = {group: tuple(donor_index[donor] for donor in group.split(",")) for group in frame.donors.unique()}
    for pair_id, group in zip(pair_ids, frame.donors, strict=True):
        memberships[pair_id].update(labels[group])
    return tuple(sequences), pairs, tuple(tuple(sorted(ids)) for ids in memberships), frame


def population_membership(peptides: tuple[str, ...], occurrences: pd.DataFrame, donors: list[str]) -> np.ndarray:
    """Return a peptide by sample-donor presence matrix, pooling repeat observations."""
    selected = occurrences[occurrences.peptide.isin(peptides) & occurrences.sample_donor.ne("")]
    membership = np.zeros((len(peptides), len(donors)), dtype=bool)
    membership[
        pd.Index(peptides).get_indexer(selected.peptide), pd.Index(donors).get_indexer(selected.sample_donor)
    ] = True
    return membership


def donor_library_sizes(annotations: pd.DataFrame, pairs: pd.DataFrame, donors: list[str]) -> pd.DataFrame:
    """Count the normalized framework sequences and ordered pairs searched for each donor.

    Parameters
    ----------
    annotations : pandas.DataFrame
        AIRR pair annotations with the donors supporting each region assignment.
    pairs : pandas.DataFrame
        Distinct ordered pairs with I/L-equivalent sequence IDs and combined donor memberships.
    donors : list of str
        Cohort roster, including donors without library entries.

    Returns
    -------
    pandas.DataFrame
        Counts by framework region, across all regions, and of ordered flank pairs.
    """
    annotated = annotations[[*REGION_COLUMNS, "source"]].merge(pairs[["pair_id", "left_id", "right_id"]], on="pair_id")
    memberships = pd.Index(annotated.donors.unique()).union(pairs.donors.unique())
    members = memberships.to_series().str.split(",").explode()
    rows = []
    for donor in [*donors, "NCBI"]:
        groups = members.index[members.eq(donor)]
        selected = (
            annotated[annotated.source.eq("ncbi")]
            if donor == "NCBI"
            else annotated[annotated.source.eq("airr") & annotated.donors.isin(groups)]
        )
        regions = pd.concat(
            [
                selected[[f"{side}_framework_region", f"{side}_id"]].set_axis(["region", "sequence_id"], axis=1)
                for side in ("left", "right")
            ],
            ignore_index=True,
        )
        region_counts = regions.groupby("region").sequence_id.nunique()
        rows.append(
            {
                "plasma_donor": donor,
                **{f"fr{i}_sequences": int(region_counts.get(f"FR{i}", 0)) for i in range(1, 5)},
                "distinct_framework_sequences": regions.sequence_id.nunique(),
                "distinct_flank_pairs": selected.pair_id.nunique(),
            }
        )
    return pd.DataFrame(rows)


def count_populations(maxima: np.ndarray, membership: np.ndarray, donors: list[str], thresholds: range) -> pd.DataFrame:
    """Count diagonal matches per donor, peptide-donor occurrences and unique peptides."""
    rows = []
    for threshold in thresholds:
        bridge = (maxima[:, :, 0] >= threshold) & membership
        overall = (maxima.max(axis=2) >= threshold) & membership
        selections = [
            ("donor", donor, overall[:, i], bridge[:, i], int(membership[:, i].sum())) for i, donor in enumerate(donors)
        ]
        selections.extend(
            [
                ("peptide_donor_occurrences", "", overall.ravel(), bridge.ravel(), int(membership.sum())),
                ("unique_peptides", "", overall.any(axis=1), bridge.any(axis=1), int(membership.any(axis=1).sum())),
            ]
        )
        for scope, donor, matched, bridged, population in selections:
            rows.append(
                (
                    scope,
                    donor,
                    threshold,
                    population,
                    int(matched.sum()),
                    int(bridged.sum()),
                    int((matched & ~bridged).sum()),
                )
            )
    return pd.DataFrame(
        rows, columns=["scope", "sample_donor", "threshold", "population", "overall", "bridge", "single_flank_only"]
    )
