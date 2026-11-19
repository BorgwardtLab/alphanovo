"""Own-donor membership and counting units for the shuffled-query framework null."""

from pathlib import Path

import numpy as np
import pandas as pd

from alphanovo.utils.peptides import normalize_peptide_sequence

REGION_COLUMNS = ["pair_id", "donors", "left_framework_region", "right_framework_region"]


def full_pair_library(path: Path, donors: list[str]) -> tuple:
    """Deduplicate complete normalized pairs while retaining donor and annotation rows.

    Parameters
    ----------
    path : Path
        AIRR paired-framework table. NCBI is deliberately not an input.
    donors : list of str
        Complete cohort donor labels, including donors without matches.

    Returns
    -------
    tuple
        Sequences, pair codes, donor-index memberships, original annotated rows,
        and library counts. Pair identity ignores locus/region annotations.
    """
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    required = [
        "left_sequence_aa",
        "right_sequence_aa",
        "donors",
        "donor_count",
        "locus",
        "left_framework_region",
        "right_framework_region",
        "cdr",
    ]
    if missing := set(required) - set(frame):
        raise ValueError(f"Framework table lacks {sorted(missing)}")
    normalized = []
    for column in ("left_sequence_aa", "right_sequence_aa"):
        if not frame[column].str.fullmatch("[A-Z]+").all():
            raise ValueError(f"Invalid complete framework sequence: {column}")
        normalized.append(frame[column].map(normalize_peptide_sequence))
    codes, sequences = pd.factorize(pd.concat(normalized, ignore_index=True), sort=True)
    pair_index = pd.MultiIndex.from_arrays([codes[: len(frame)], codes[len(frame) :]])
    pair_ids, unique_pairs = pd.factorize(pair_index, sort=True)
    pairs = np.asarray(unique_pairs.tolist(), dtype=np.int32).reshape(-1, 2)
    memberships = [set() for _ in pairs]
    donor_index = {donor: i for i, donor in enumerate(donors)}
    for pair_id, raw_labels, count in zip(pair_ids, frame.donors, frame.donor_count, strict=True):
        labels = raw_labels.split(",")
        if len(labels) != count or len(set(labels)) != count or not set(labels) <= donor_index.keys():
            raise ValueError(f"Invalid framework donor membership: {labels}")
        memberships[pair_id].update(donor_index[label] for label in labels)
    frame.insert(0, "pair_id", pair_ids)
    frame.insert(1, "source", "airr")
    return (
        tuple(sequences),
        pairs,
        tuple(tuple(sorted(x)) for x in memberships),
        frame,
        {
            "source": "airr",
            "source_rows": len(frame),
            "unique_full_pairs": len(pairs),
            "unique_full_sequences": len(sequences),
        },
    )


def population_membership(peptides: tuple[str, ...], occurrences: pd.DataFrame, donors: list[str]) -> np.ndarray:
    """Return a peptide by sample-donor presence matrix, pooling workflow duplicates."""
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
    annotated = annotations[REGION_COLUMNS].merge(pairs[["pair_id", "left_id", "right_id"]], on="pair_id")
    memberships = pd.Index(annotated.donors.unique()).union(pairs.donors.unique())
    members = memberships.to_series().str.split(",").explode()
    rows = []
    for donor in donors:
        groups = members.index[members.eq(donor)]
        selected = annotated.loc[annotated.donors.isin(groups)]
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
                **{f"fr{i}_sequences": int(region_counts.get(f"FWR{i}", 0)) for i in range(1, 5)},
                "distinct_framework_sequences": regions.sequence_id.nunique(),
                "distinct_flank_pairs": pairs.donors.isin(groups).sum(),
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
