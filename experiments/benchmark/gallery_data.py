"""Load validated bootstrap evidence for the benchmark gallery."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.benchmark.bootstrap_metrics import validate_outputs

_GROUP_METADATA_COLUMNS = ("dataset", "species", "num_replicates", "seed", "n_spectra")
_PROVENANCE_COLUMNS = (*_GROUP_METADATA_COLUMNS, "source_prefix")


@dataclass(frozen=True)
class BootstrapEvidence:
    """Validated direct summaries, raw replicates, and group provenance.

    Parameters
    ----------
    direct : pandas.DataFrame
        Validated per-model, per-metric bootstrap summaries.
    replicates : dict[tuple[str, str, str, str], numpy.ndarray]
        Replicate arrays keyed by dataset, species, model, and metric.
    provenance : pandas.DataFrame
        One provenance row per loaded dataset-species bundle.
    """

    direct: pd.DataFrame
    replicates: dict[tuple[str, str, str, str], np.ndarray]
    provenance: pd.DataFrame


def _validate_group_metadata(summary: pd.DataFrame, metadata: dict[str, object]) -> None:
    missing = object()
    for field in _GROUP_METADATA_COLUMNS:
        values = summary[field].drop_duplicates()
        if len(values) != 1 or values.iloc[0] != metadata.get(field, missing):
            raise ValueError(f"inconsistent bootstrap group metadata: {field}")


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
        Combined summaries, copied replicate arrays, and bundle provenance.

    Raises
    ------
    ValueError
        If bundle metadata, replicate arrays, or bootstrap keys are
        inconsistent or duplicated.
    """
    direct_frames: list[pd.DataFrame] = []
    replicates: dict[tuple[str, str, str, str], np.ndarray] = {}
    provenance_rows: list[dict[str, object]] = []

    for supplied_prefix in prefixes:
        prefix = Path(supplied_prefix).with_suffix("")
        summary = validate_outputs(prefix)
        metadata = json.loads(prefix.with_suffix(".json").read_text())
        _validate_group_metadata(summary, metadata)

        expected_arrays = {f"{row.model}__{row.metric}" for row in summary[["model", "metric"]].itertuples(index=False)}
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
            actual_arrays = set(archive.files)
            if archive.files != metadata.get("replicate_keys"):
                raise ValueError("bootstrap replicate keys do not match provenance")
            missing_arrays = expected_arrays - actual_arrays
            if missing_arrays:
                raise ValueError(f"missing bootstrap arrays: {sorted(missing_arrays)}")
            unexpected_arrays = actual_arrays - expected_arrays
            if unexpected_arrays:
                raise ValueError(f"unexpected bootstrap arrays: {sorted(unexpected_arrays)}")

            for row in summary[["dataset", "species", "model", "metric", "num_replicates"]].itertuples(index=False):
                key = (row.dataset, row.species, row.model, row.metric)
                if key in replicates:
                    raise ValueError(f"duplicate bootstrap key: {key}")
                array = archive[f"{row.model}__{row.metric}"]
                if array.ndim != 1 or len(array) != row.num_replicates:
                    raise ValueError(f"replicate count does not match provenance for bootstrap key: {key}")
                replicates[key] = array.copy()

        direct_frames.append(summary)
        provenance_rows.append(
            {
                **{field: metadata[field] for field in _GROUP_METADATA_COLUMNS},
                "source_prefix": str(prefix),
            }
        )

    return BootstrapEvidence(
        direct=pd.concat(direct_frames, ignore_index=True),
        replicates=replicates,
        provenance=pd.DataFrame(provenance_rows, columns=_PROVENANCE_COLUMNS),
    )


def _species_seed(seed: int, dataset: str, species: str) -> int:
    payload = f"{seed}:{dataset}:{species}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def aggregate_dataset_intervals(
    evidence: BootstrapEvidence,
    expected_species: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Aggregate species-stratified bootstrap evidence by dataset.

    Species contribute equally to each dataset aggregate. Missing expected
    species are excluded from the point and bootstrap means and reported as
    partial coverage.

    Parameters
    ----------
    evidence : BootstrapEvidence
        Validated direct summaries and raw replicate arrays.
    expected_species : collections.abc.Mapping[str, collections.abc.Sequence[str]]
        Expected species in deterministic aggregation order for each dataset.

    Returns
    -------
    pandas.DataFrame
        Per-model, per-dataset, per-metric aggregate intervals and coverage.
    """
    permutations: dict[tuple[str, str], np.ndarray] = {}
    rows: list[dict[str, object]] = []

    for (model, dataset, metric), group in evidence.direct.groupby(
        ["model", "dataset", "metric"],
        sort=True,
    ):
        rows_by_species = {row.species: row for row in group.itertuples(index=False)}
        observed_species = [species for species in expected_species[dataset] if species in rows_by_species]
        replicate_arrays: list[np.ndarray] = []

        for species in observed_species:
            row = rows_by_species[species]
            permutation_key = (dataset, species)
            if permutation_key not in permutations:
                permutations[permutation_key] = np.random.default_rng(
                    _species_seed(int(row.seed), dataset, species)
                ).permutation(int(row.num_replicates))
            replicates = evidence.replicates[(dataset, species, model, metric)]
            replicate_arrays.append(replicates[permutations[permutation_key]])

        aggregate = np.stack(replicate_arrays).mean(axis=0)
        point = np.mean([rows_by_species[species].point for species in observed_species])
        n_observed = len(observed_species)
        n_expected = len(expected_species[dataset])
        first_row = rows_by_species[observed_species[0]]
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "metric": metric,
                "point": float(point),
                "bootstrap_mean": float(aggregate.mean()),
                "bootstrap_std": float(aggregate.std(ddof=1)),
                "ci_low": float(np.percentile(aggregate, 2.5)),
                "ci_high": float(np.percentile(aggregate, 97.5)),
                "num_replicates": len(aggregate),
                "seed": int(first_row.seed),
                "n_observed": n_observed,
                "n_expected": n_expected,
                "coverage_status": "complete" if n_observed == n_expected else "partial",
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "dataset",
            "metric",
            "point",
            "bootstrap_mean",
            "bootstrap_std",
            "ci_low",
            "ci_high",
            "num_replicates",
            "seed",
            "n_observed",
            "n_expected",
            "coverage_status",
        ],
    )
