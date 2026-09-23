"""Load validated bootstrap evidence for the benchmark gallery."""

from __future__ import annotations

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


def aggregate_dataset_intervals(  # noqa: C901, PLR0912 - validate joint evidence before exposing macro estimates
    evidence: BootstrapEvidence,
    expected_species: Mapping[str, Sequence[str]],
    *,
    macro_prefixes: Mapping[str, Path] | None = None,
) -> pd.DataFrame:
    """Consume joint equal-stratum bootstrap bundles on an explicit common cohort.

    Direct per-stratum availability stays in ``evidence.direct``. Missing strata do not become
    zeros or an available-case macro estimate. Independently generated draws cannot establish
    cross-stratum covariance and are never permuted or averaged here.
    """
    rows = []
    for dataset, dataset_rows in evidence.direct.groupby("dataset", sort=True):
        cohort = list(expected_species[dataset])
        if not cohort or len(set(cohort)) != len(cohort):
            raise ValueError(f"{dataset}: macro cohort must be explicit, nonempty and unique")
        groups = list(dataset_rows.groupby(["model", "metric"], sort=True))
        if any(group.species.duplicated().any() for _, group in groups):
            raise ValueError(f"{dataset}: duplicate stratum rows in macro evidence")
        complete = all(set(group.species) >= set(cohort) for _, group in groups)
        joint = None
        if complete:
            if macro_prefixes is None or dataset not in macro_prefixes:
                raise ValueError(f"{dataset}: joint macro bootstrap bundle required; independent draws are invalid")
            prefix = Path(macro_prefixes[dataset]).with_suffix("")
            joint = validate_outputs(prefix)
            metadata = json.loads(prefix.with_suffix(".json").read_text())
            if set(metadata.get("species_order", [])) != set(cohort):
                raise ValueError(f"{dataset}: joint macro stratum cohort mismatch")
            if metadata.get("aggregation") != "equal_stratum_macro":
                raise ValueError(f"{dataset}: expected joint equal-stratum macro bootstrap")
            if metadata.get("resampling_unit") != "backbone":
                raise ValueError(f"{dataset}: macro uncertainty requires shared backbone clusters")
            if set(joint.model) != set(dataset_rows.model):
                raise ValueError(f"{dataset}: joint macro model cohort mismatch")
        for (model, metric), group in groups:
            selected = group[group.species.isin(cohort)]
            observed = sorted(set(selected.species))
            result = {
                "model": model,
                "dataset": dataset,
                "metric": metric,
                "point": np.nan,
                "bootstrap_mean": np.nan,
                "bootstrap_std": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "num_replicates": 0,
                "n_observed": len(observed),
                "n_expected": len(cohort),
                "observed_strata": json.dumps(observed),
                "expected_strata": json.dumps(cohort),
                "coverage_status": "complete" if len(observed) == len(cohort) else "partial",
                "interval_status": "unavailable_mismatched_cohort",
                "estimand": "equal_stratum_macro_of_spectrum_weighted_metrics",
                "resampling_unit": "backbone",
            }
            if joint is not None:
                match = joint[(joint.model == model) & (joint.metric == metric)]
                if len(match) != 1:
                    raise ValueError(f"{dataset}/{model}/{metric}: missing or duplicate joint macro row")
                row = match.iloc[0]
                if not np.isclose(float(row.point), selected.point.mean(), atol=5e-5, rtol=0, equal_nan=True):
                    raise ValueError(f"{dataset}/{model}/{metric}: stale joint macro point")
                for column in (
                    "point",
                    "bootstrap_mean",
                    "bootstrap_std",
                    "ci_low",
                    "ci_high",
                    "num_replicates",
                    "seed",
                    "n_spectra",
                    "n_backbones",
                    "interval_status",
                    "point_backbone_balanced",
                ):
                    if column in row:
                        result[column] = row[column]
            rows.append(result)
    return pd.DataFrame(rows)
