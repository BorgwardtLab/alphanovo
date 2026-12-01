"""Paired backbone-cluster uncertainty for model-independent benchmark scores."""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from alphanovo.peptides.annotations import RESIDUES
from alphanovo.utils.bootstrap import paired_cluster_sums, percentile_interval
from alphanovo.utils.mass_metrics import population_precision_recall, precision_recall_from_counts
from experiments.benchmark.evaluation import ACQUISITION_KEYS, ENTRY_KEYS

RACE_METRICS = ("pep_recall", "pep_precision", "aa_recall", "aa_precision")
OUTPUT_SCHEMA_VERSION = 7
COUNT_COLUMNS = ("pep_match", "pred_nonempty", "aa_matches", "aa_predicted", "aa_target")


type PeptideGroup = tuple[np.ndarray, np.ndarray, np.ndarray]
type PeptideGroups = dict[tuple[str, str], PeptideGroup]


def _reduce(arrays: dict[str, np.ndarray], weights: np.ndarray) -> dict[str, float]:
    assert all(values.shape == weights.shape for name, values in arrays.items() if name in COUNT_COLUMNS)
    values = precision_recall_from_counts(
        aa_target=float(np.dot(weights, arrays["aa_target"])),
        aa_predicted=float(np.dot(weights, arrays["aa_predicted"])),
        aa_matched=float(np.dot(weights, arrays["aa_matches"])),
        pep_target=float(weights.sum()),
        pep_emitted=float(np.dot(weights, arrays["pred_nonempty"])),
        pep_matched=float(np.dot(weights, arrays["pep_match"])),
    )
    return {
        "pep_recall": values["pep_recall"],
        "pep_precision": values["pep_precision"],
        "aa_recall": values["aa_recall"],
        "aa_precision": values["aa_prec"],
    }


def interval(samples: np.ndarray, point: float, n_units: int) -> tuple[float, float, str]:
    """Give the central 95% interval and its availability for an observed estimate.

    Parameters
    ----------
    samples : numpy.ndarray
        Bootstrap estimates in replicate order.
    point : float
        Direct estimate for the observed population.
    n_units : int
        Number of resampling units observed in this population.

    Returns
    -------
    tuple of float, float and str
        Lower and upper bounds and interval status. Unavailable bounds are NaN.
    """
    if not np.isfinite(point):
        return float("nan"), float("nan"), "undefined_point"
    if n_units < 2:
        return float("nan"), float("nan"), "insufficient_units"
    return percentile_interval(samples, n_units)


def cluster_layout(backbones: np.ndarray, resampling_unit: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Identify resampling units and equal-backbone weights for reference PSMs.

    Parameters
    ----------
    backbones : numpy.ndarray
        Reference backbone for each PSM in input order.
    resampling_unit : {"backbone", "entry"}
        Draw distinct backbones or individual benchmark entries.

    Returns
    -------
    tuple of numpy.ndarray, numpy.ndarray and int
        Unit index and inverse backbone frequency per PSM, and number of units.
    """
    if resampling_unit not in {"backbone", "entry"}:
        raise ValueError("resampling_unit must be 'backbone' or 'entry'")
    _, inverse, counts = np.unique(backbones, return_inverse=True, return_counts=True)
    balanced = 1.0 / counts[inverse]
    if resampling_unit == "entry":
        return np.arange(len(backbones)), balanced, len(backbones)
    return inverse, balanced, len(counts)


def _stratum_layout(references: list[np.ndarray], resampling_unit: str) -> tuple[list[np.ndarray], int]:
    membership, _, n_units = cluster_layout(np.concatenate(references), resampling_unit)
    offsets = np.cumsum([len(part) for part in references])[:-1]
    return np.split(membership, offsets), n_units


def _summary_row(  # noqa: PLR0913 - preserve explicit statistical axes and settings
    model: str,
    dataset: str,
    species: str,
    metric: str,
    point: float,
    balanced: float,
    samples: np.ndarray,
    *,
    n_psms: int,
    n_spectra: int,
    n_backbones: int,
    n_units: int,
    num_replicates: int,
    seed: int,
    resampling_unit: str,
    estimand: str = "psm_weighted",
) -> dict[str, object]:
    low, high, status = interval(samples, point, n_units)
    return {
        "model": model,
        "dataset": dataset,
        "species": species,
        "metric": metric,
        "point": point,
        "point_backbone_balanced": balanced,
        "estimand": estimand,
        "balanced_estimand": (
            "equal_backbone_psm_weighted_ratio"
            if estimand == "psm_weighted"
            else "equal_stratum_mean_of_equal_backbone_psm_weighted_ratios"
        ),
        "bootstrap_mean": float(samples.mean()),
        "bootstrap_std": float(samples.std(ddof=1)),
        "ci_low": low,
        "ci_high": high,
        "interval_status": status,
        "num_replicates": num_replicates,
        "n_psms": n_psms,
        "n_spectra": n_spectra,
        "n_backbones": n_backbones,
        "seed": seed,
        "resampling_unit": resampling_unit,
        "inference_scope": "backbone_cluster" if resampling_unit == "backbone" else "conditional_on_entries",
    }


def validate_arrays(arrays: dict[str, np.ndarray]) -> None:
    """Check aligned PSM counts against their peptide populations and backbone identities.

    Parameters
    ----------
    arrays : dict of str to numpy.ndarray
        Per-PSM count columns and I/L-normalized reference backbone identifiers.

    Raises
    ------
    ValueError
        If counts, populations or reference identities are invalid.
    """
    required = {*COUNT_COLUMNS, "backbone_id"}
    if not required <= arrays.keys():
        raise ValueError(f"scored PSM counts are missing: {sorted(required.difference(arrays))}")
    sizes = {len(arrays[name]) for name in required}
    if len(sizes) != 1 or sizes == {0} or any(arrays[name].ndim != 1 for name in required):
        raise ValueError("scored PSM counts must be nonempty aligned vectors")
    for name in COUNT_COLUMNS:
        values = arrays[name]
        if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{name} must contain nonnegative integer counts")
    if any(not np.isin(arrays[name], [0, 1]).all() for name in ("pep_match", "pred_nonempty")):
        raise ValueError("peptide correctness and emission must be binary")
    if (
        (arrays["pep_match"] > arrays["pred_nonempty"]).any()
        or (arrays["aa_matches"] > np.minimum(arrays["aa_target"], arrays["aa_predicted"])).any()
        or (arrays["aa_target"] == 0).any()
        or not np.array_equal(arrays["pred_nonempty"].astype(bool), arrays["aa_predicted"] > 0)
        or not np.array_equal(
            arrays["pep_match"].astype(bool),
            (arrays["aa_matches"] == arrays["aa_target"]) & (arrays["aa_predicted"] == arrays["aa_target"]),
        )
    ):
        raise ValueError("scored counts disagree with their peptide populations")
    backbones = arrays["backbone_id"]
    residues = RESIDUES - {"I"}
    if backbones.dtype.kind != "U" or any(not value or set(value) - residues for value in backbones):
        raise ValueError("scored backbone identities must be I/L-normalized reference peptides")


def _source_arrays(record: dict[str, object], bundle_dir: Path) -> list[dict[str, np.ndarray]]:
    records = record.get("members", [record])
    parts = []
    for member in records:
        if "members" in member:
            raise ValueError("bootstrap source members must name individual scored PSM tables")
        path = Path(str(member["cache_path"]))
        if path.is_absolute():
            raise ValueError(f"bootstrap count path {path} must be relative to its bundle {bundle_dir}")
        with np.load(bundle_dir / path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        validate_arrays(arrays)
        parts.append(arrays)
    if not parts:
        raise ValueError("bootstrap group has no scored reference PSMs")
    return parts


def _check_group(
    summary: pd.DataFrame, metadata: dict[str, object], bundle_dir: Path
) -> dict[str, list[dict[str, np.ndarray]]]:
    required = {
        "model",
        "metric",
        "point",
        "point_backbone_balanced",
        "ci_low",
        "ci_high",
        "interval_status",
        "dataset",
        "species",
        "num_replicates",
        "seed",
        "n_psms",
        "n_spectra",
        "n_backbones",
        "resampling_unit",
        "bootstrap_mean",
        "bootstrap_std",
        "estimand",
        "balanced_estimand",
        "inference_scope",
    }
    if not required <= set(summary) or summary.duplicated(["model", "metric"]).any():
        raise ValueError("bootstrap summary has missing columns or duplicate endpoints")
    models = metadata["model_order"]
    if (
        not isinstance(models, list)
        or not models
        or len(models) != len(set(models))
        or set(models) != set(summary["model"])
    ):
        raise ValueError("bootstrap model cohort does not match its summary")
    caches = metadata["caches"]
    if not isinstance(caches, dict) or set(caches) != set(models):
        raise ValueError("bootstrap models do not match their scored input tables")
    for name in ("dataset", "species", "num_replicates", "seed", "n_psms", "n_spectra", "resampling_unit"):
        if not summary[name].eq(metadata[name]).all():
            raise ValueError(f"bootstrap summary {name} does not match its settings")
    if any(not isinstance(model, str) for model in models):
        raise ValueError("bootstrap model names must be strings")
    parts = {str(model): _source_arrays(caches[model], bundle_dir) for model in models}
    first = parts[models[0]]
    for candidate in parts.values():
        if len(candidate) != len(first) or any(
            not np.array_equal(left["backbone_id"], right["backbone_id"])
            or not np.array_equal(left["aa_target"], right["aa_target"])
            or (
                any(
                    key in left and key in right and not np.array_equal(left[key], right[key])
                    for key in [*ENTRY_KEYS, "source_file", "source_spectrum_id"]
                )
            )
            for left, right in zip(first, candidate, strict=True)
        ):
            raise ValueError("bootstrap models do not share aligned references")
    return parts


def _point_parts(
    parts: list[dict[str, np.ndarray]], unit: str, *, macro: bool
) -> tuple[dict[str, float], dict[str, float], int, int, int]:
    if not macro:
        names = {*COUNT_COLUMNS, "backbone_id"}
        parts = [{name: np.concatenate([part[name] for part in parts]) for name in names}]
    direct, balanced, units = [], [], []
    for arrays in parts:
        _, weights, count = cluster_layout(arrays["backbone_id"], unit)
        direct.append(_reduce(arrays, np.ones(len(weights))))
        balanced.append(_reduce(arrays, weights))
        units.append(count)
    backbones = np.concatenate([part["backbone_id"] for part in parts])
    return (
        {metric: float(np.mean([part[metric] for part in direct])) for metric in RACE_METRICS},
        {metric: float(np.mean([part[metric] for part in balanced])) for metric in RACE_METRICS},
        min(units),
        len(backbones),
        len(np.unique(backbones)),
    )


def _check_endpoints(
    summary: pd.DataFrame,
    metadata: dict[str, object],
    parts: dict[str, list[dict[str, np.ndarray]]],
    archive: Mapping[str, np.ndarray],
) -> None:
    unit, macro = str(metadata["resampling_unit"]), bool(metadata.get("macro"))
    expected_keys = {f"{row.model}__{row.metric}" for row in summary.itertuples()}
    if set(archive) != expected_keys or list(archive) != metadata["replicate_keys"]:
        raise ValueError("bootstrap endpoints differ from their replicate arrays")
    for model, source_parts in parts.items():
        direct, balanced, units, psms, backbones = _point_parts(source_parts, unit, macro=macro)
        spectra = len(
            pd.concat(
                [pd.DataFrame({key: part[key] for key in ACQUISITION_KEYS}) for part in source_parts]
            ).drop_duplicates()
        )
        selected = summary.loc[summary["model"].eq(model)]
        if set(selected["metric"]) != set(RACE_METRICS):
            raise ValueError("bootstrap summary does not contain the reported metric set")
        for row in selected.itertuples():
            samples = archive[f"{model}__{row.metric}"]
            if samples.shape != (metadata["num_replicates"],) or np.isinf(samples).any():
                raise ValueError("bootstrap replicate count or values are invalid")
            low, high, status = interval(samples, direct[row.metric], units)
            actual = [
                row.point,
                row.point_backbone_balanced,
                row.bootstrap_mean,
                row.bootstrap_std,
                row.ci_low,
                row.ci_high,
            ]
            expected = [direct[row.metric], balanced[row.metric], samples.mean(), samples.std(ddof=1), low, high]
            if not np.allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True):
                raise ValueError("bootstrap summary disagrees with scored counts or replicate intervals")
            if (
                row.interval_status != status
                or row.n_psms != psms
                or row.n_spectra != spectra
                or row.n_backbones != backbones
            ):
                raise ValueError("bootstrap interval status or population counts disagree")


def validate_outputs(output_prefix: Path) -> pd.DataFrame:
    """Reconcile a saved uncertainty bundle with its scored PSM counts.

    Parameters
    ----------
    output_prefix : pathlib.Path
        Prefix of the configured CSV, NPZ and JSON statistical products.

    Returns
    -------
    pandas.DataFrame
        Summaries whose points, intervals and populations agree with the saved
        counts and replicates. Bundle count files resolve beside the JSON.
    """
    metadata = json.loads(output_prefix.with_suffix(".json").read_text())
    summary = pd.read_csv(output_prefix.with_suffix(".csv"))
    parts = _check_group(summary, metadata, output_prefix.parent)
    macro = bool(metadata.get("macro"))
    estimand = "equal_stratum_mean_of_psm_weighted_metrics" if macro else "psm_weighted"
    if not summary["estimand"].eq(estimand).all():
        raise ValueError("bootstrap summary has an inconsistent estimand")
    balanced = (
        "equal_stratum_mean_of_equal_backbone_psm_weighted_ratios" if macro else "equal_backbone_psm_weighted_ratio"
    )
    scope = "backbone_cluster" if metadata["resampling_unit"] == "backbone" else "conditional_on_entries"
    if not summary["balanced_estimand"].eq(balanced).all() or not summary["inference_scope"].eq(scope).all():
        raise ValueError("bootstrap summary has inconsistent sensitivity or sampling definitions")
    if macro and metadata["aggregation"] != "equal_stratum_macro":
        raise ValueError("macro uncertainty must use equal-stratum aggregation")
    with np.load(output_prefix.with_suffix(".npz"), allow_pickle=False) as archive:
        _check_endpoints(summary, metadata, parts, archive)
    return summary


def _scored_parts(frames: Mapping[str, pd.DataFrame]) -> tuple[list[str], dict[str, list[dict[str, np.ndarray]]]]:
    if not frames:
        raise ValueError("at least one scored model is required")
    first = next(iter(frames.values()))
    species = sorted(first["species"].unique())
    keys = [*ENTRY_KEYS, "source_file", "source_spectrum_id", "backbone_id", "aa_target"]
    parts = {}
    for model, frame in frames.items():
        if frame.duplicated(ENTRY_KEYS).any():
            raise ValueError("bootstrap inputs contain duplicate benchmark entry identities")
        if not frame[keys].reset_index(drop=True).equals(first[keys].reset_index(drop=True)):
            raise ValueError("bootstrap models must share the same reference entries and order")
        parts[model] = []
        for name in species:
            selected = frame.loc[frame["species"].eq(name)]
            arrays = {column: selected[column].to_numpy() for column in COUNT_COLUMNS}
            arrays["backbone_id"] = selected["backbone_id"].to_numpy(dtype=str)
            for key in [*ENTRY_KEYS, "source_file", "source_spectrum_id"]:
                arrays[key] = selected[key].to_numpy(dtype=str)
            validate_arrays(arrays)
            parts[model].append(arrays)
    return species, parts


def _draw_replicates(
    parts: dict[str, list[dict[str, np.ndarray]]],
    *,
    num_replicates: int,
    seed: int,
    resampling_unit: str,
    macro: bool,
) -> dict[str, np.ndarray]:
    references = [part["backbone_id"] for part in next(iter(parts.values()))]
    memberships, units = _stratum_layout(references, resampling_unit)
    if not macro:
        memberships = [np.concatenate(memberships)]
        parts = {
            model: [{name: np.concatenate([part[name] for part in sources]) for name in COUNT_COLUMNS}]
            for model, sources in parts.items()
        }
    counts = {}
    for model, sources in parts.items():
        for i, (membership, arrays) in enumerate(zip(memberships, sources, strict=True)):
            psms = np.ones(len(membership), dtype=np.int64)
            counts[model, i] = membership, np.column_stack([psms, *[arrays[name] for name in COUNT_COLUMNS]])
    sampled = paired_cluster_sums(counts, units, num_replicates, np.random.default_rng(seed))

    draws = {}
    for model, sources in parts.items():
        reductions = []
        for i in range(len(sources)):
            psms, matched, emitted, aa_matches, aa_predicted, aa_target = sampled[model, i].T
            values = precision_recall_from_counts(
                aa_target=aa_target,
                aa_predicted=aa_predicted,
                aa_matched=aa_matches,
                pep_target=psms,
                pep_emitted=emitted,
                pep_matched=matched,
            )
            metrics = np.column_stack(
                [values["pep_recall"], values["pep_precision"], values["aa_recall"], values["aa_prec"]]
            )
            metrics[psms == 0] = np.nan
            metrics[emitted == 0, 1] = np.nan
            metrics[emitted == 0, 3] = np.nan
            reductions.append(metrics)
        samples = np.stack(reductions, axis=-1).mean(axis=-1)
        for metric, values in zip(RACE_METRICS, samples.T, strict=True):
            draws[f"{model}__{metric}"] = values.copy()
    return draws


def _peptide_points(correct: np.ndarray, predicted: np.ndarray, backbones: np.ndarray) -> dict[str, object]:
    _, balanced, n_backbones = cluster_layout(backbones, "backbone")
    precision, recall = population_precision_recall(
        target=len(correct), emitted=float(predicted.sum()), matched=float(correct.sum())
    )
    balanced_precision, balanced_recall = population_precision_recall(
        target=float(balanced.sum()), emitted=float(balanced @ predicted), matched=float(balanced @ correct)
    )
    return {
        "pep_recall": recall,
        "pep_precision": precision,
        "pep_recall_backbone_balanced": balanced_recall,
        "pep_precision_backbone_balanced": balanced_precision,
        "n_psms": len(correct),
        "n_backbones": n_backbones,
        "estimand": "psm_weighted",
        "balanced_estimand": "equal_backbone_psm_weighted_ratio",
    }


def bootstrap_peptide_groups(
    groups: PeptideGroups, replicates: int, rng: np.random.Generator, resampling_unit: str
) -> pd.DataFrame:
    """Estimate paired peptide recall and precision for overlapping strata.

    Parameters
    ----------
    groups : dict
        Each (model, stratum) maps to aligned correctness, emission and reference
        backbone vectors. Models sharing a stratum must use the same PSM order.
    replicates : int
        Number of bootstrap draws, at least two.
    rng : numpy.random.Generator
        Caller-owned generator shared across models and strata.
    resampling_unit : {"backbone", "entry"}
        A backbone shared across strata receives one multiplicity per draw.
        Entry resampling assigns distinct units to the PSMs of each stratum.

    Returns
    -------
    pandas.DataFrame
        PSM-weighted estimates, backbone-balanced points and percentile
        intervals with availability statuses for each supplied model and stratum.
    """
    if replicates < 2:
        raise ValueError("replicates must be at least two")
    # One representative per stratum supplies the reference universe. Models
    # never multiply cluster counts, even if they happen to have identical errors.
    references = {}
    for (_, stratum), (_, _, backbones) in groups.items():
        if stratum in references and not np.array_equal(references[stratum], backbones):
            raise ValueError(f"model reference backbone alignment differs for {stratum}")
        references[stratum] = backbones
    strata = sorted(references)
    layout, n_units = _stratum_layout([references[stratum] for stratum in strata], resampling_unit)
    memberships = dict(zip(strata, layout, strict=True))
    # All models in a stratum share its integer PSM denominator.
    counts: dict[str | tuple[str, str], tuple[np.ndarray, np.ndarray]] = {
        stratum: (membership, np.ones((len(membership), 1), dtype=np.int64))
        for stratum, membership in memberships.items()
    }
    for (model, stratum), (correct, predicted, _) in groups.items():
        counts[model, stratum] = memberships[stratum], np.column_stack((correct, predicted)).astype(np.float64)
    sampled = paired_cluster_sums(counts, n_units, replicates, rng)
    records = []
    for (model, stratum), (correct, predicted, backbones) in groups.items():
        stats = _peptide_points(correct, predicted, backbones)
        n_local_units = stats["n_backbones"] if resampling_unit == "backbone" else len(correct)
        statuses = []
        total = sampled[stratum][:, 0]
        matched, answered = sampled[model, stratum].T
        for metric, denominator in (("pep_recall", total), ("pep_precision", answered)):
            samples = np.divide(matched, denominator, out=np.full(replicates, np.nan), where=denominator > 0)
            low, high, status = interval(samples, stats[metric], n_local_units)
            if metric == "pep_precision" and not predicted.any():
                status = "undefined_point"
            stats.update({f"{metric}_lo": low, f"{metric}_hi": high, f"{metric}_interval_status": status})
            statuses.append(status)
        records.append(
            {
                "model": model,
                "stratum": stratum,
                **stats,
                "interval_status": "estimable"
                if all(status == "estimable" for status in statuses)
                else "non_estimable",
                "resampling_unit": resampling_unit,
                "num_replicates": replicates,
                "inference_scope": "backbone_cluster" if resampling_unit == "backbone" else "conditional_on_entries",
            }
        )
    return pd.DataFrame(records)


def _write_counts(parts: dict[str, list[dict[str, np.ndarray]]], species: list[str], prefix: Path) -> dict[str, object]:
    directory = prefix.parent / "counts"
    directory.mkdir(parents=True, exist_ok=True)
    records = {}
    for model, arrays_list in parts.items():
        members = []
        for name, arrays in zip(species, arrays_list, strict=True):
            path = directory / f"{model}_{name}.npz"
            np.savez_compressed(path, **arrays)
            members.append({"cache_path": str(path.relative_to(prefix.parent)), "model": model, "species": name})
        records[model] = members[0] if len(members) == 1 else {"members": members}
    return records


def _summary_frame(
    parts: dict[str, list[dict[str, np.ndarray]]], draws: dict[str, np.ndarray], metadata: dict
) -> pd.DataFrame:
    rows = []
    macro = metadata["macro"]
    for model, sources in parts.items():
        direct, balanced, units, psms, backbones = _point_parts(sources, metadata["resampling_unit"], macro=macro)
        rows.extend(
            _summary_row(
                model,
                metadata["dataset"],
                metadata["species"],
                metric,
                point,
                balanced[metric],
                draws[f"{model}__{metric}"],
                n_psms=psms,
                n_spectra=metadata["n_spectra"],
                n_backbones=backbones,
                n_units=units,
                num_replicates=metadata["num_replicates"],
                seed=metadata["seed"],
                resampling_unit=metadata["resampling_unit"],
                estimand="equal_stratum_mean_of_psm_weighted_metrics" if macro else "psm_weighted",
            )
            for metric, point in direct.items()
        )
    return pd.DataFrame(rows)


def _save_bundle(
    prefix: Path, parts: dict[str, list[dict[str, np.ndarray]]], draws: dict[str, np.ndarray], metadata: dict
) -> pd.DataFrame:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    metadata["caches"] = _write_counts(parts, metadata["species_order"], prefix)
    if metadata["macro"]:
        metadata["aggregation"] = "equal_stratum_macro"
    if metadata["pooled"]:
        metadata["species_n_psms"] = {
            name: len(arrays["backbone_id"])
            for name, arrays in zip(metadata["species_order"], next(iter(parts.values())), strict=True)
        }
    summary = _summary_frame(parts, draws, metadata)
    summary.to_csv(prefix.with_suffix(".csv"), index=False)
    np.savez_compressed(prefix.with_suffix(".npz"), **draws)
    prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return summary


def bootstrap_group(  # noqa: PLR0913 - public scientific sampling controls
    frames: Mapping[str, pd.DataFrame],
    output_prefix: Path,
    *,
    num_replicates: int,
    seed: int,
    resampling_unit: str = "backbone",
    macro: bool = False,
    group_name: str | None = None,
) -> pd.DataFrame:
    """Estimate paired uncertainty from scored predictions on a common population.

    Parameters
    ----------
    frames : mapping of str to pandas.DataFrame
        Model names mapped to scored PSMs from one dataset in reference order.
    output_prefix : pathlib.Path
        Destination prefix for summary CSV, replicate NPZ and settings JSON.
    num_replicates, seed : int
        Number of resamples and reproducible random seed.
    resampling_unit : {"backbone", "entry"}
        Shared reference-backbone clusters, or conditional benchmark-entry resampling.
    macro : bool
        Average stratum metrics equally. Repeated backbones share one multiplicity
        across strata; an empty resampled stratum makes that replicate undefined.
    group_name : str, optional
        Explicit name for a PSM-weighted pooled group.

    Returns
    -------
    pandas.DataFrame
        PSM-weighted points and paired percentile uncertainty summaries.
    """
    datasets = {value for frame in frames.values() for value in frame["dataset"].unique()}
    if len(datasets) != 1:
        raise ValueError("bootstrap inputs must belong to one dataset")
    dataset = datasets.pop()
    species, parts = _scored_parts(frames)
    if macro and group_name is not None:
        raise ValueError("a pooled group name cannot replace the macro estimand")
    name = "macro" if macro else group_name or (species[0] if len(species) == 1 else "pooled")
    draws = _draw_replicates(
        parts,
        num_replicates=num_replicates,
        seed=seed,
        resampling_unit=resampling_unit,
        macro=macro,
    )
    metadata = {
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
        "dataset": dataset,
        "species": name,
        "species_order": species,
        "num_replicates": num_replicates,
        "seed": seed,
        "n_psms": len(next(iter(frames.values()))),
        "n_spectra": len(next(iter(frames.values())).drop_duplicates(ACQUISITION_KEYS)),
        "resampling_unit": resampling_unit,
        "model_order": list(frames),
        "metric_order": list(RACE_METRICS),
        "replicate_keys": list(draws),
        "macro": macro,
        "pooled": group_name is not None,
    }
    return _save_bundle(output_prefix, parts, draws, metadata)
