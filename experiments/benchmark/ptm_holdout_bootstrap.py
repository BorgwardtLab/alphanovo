"""Paired I/L-normalized backbone-cluster intervals for PTM-holdout metrics.

Primary points remain spectrum-weighted. Equal-backbone row-weighted points
are reported separately as a sensitivity estimand. Every compared model and
every overlapping stratum receives the same backbone multiplicity. Spectrum
resampling is an explicitly conditional diagnostic, not independence evidence.
Constant or incompletely supported empirical distributions have NaN bounds;
notably, seven successes out of seven do not imply a certain population rate.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger
from numpy.typing import ArrayLike

from experiments.benchmark.bootstrap_metrics import _cluster_layout, _interval
from experiments.benchmark.export_psm import psm_artifact_status
from experiments.benchmark.registry import CFG, load_datasets, load_models
from experiments.benchmark.staging import bench_root, prediction_dir, temporary_sibling

app = typer.Typer(add_completion=False, help=__doc__)
SCHEMA_VERSION = 3
METRICS = ("pep_recall", "pep_precision")
type _GroupArrays = tuple[np.ndarray, np.ndarray, np.ndarray]
type _Groups = dict[tuple[str, str], _GroupArrays]


def _boolean(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not np.isin(array, [False, True]).all():
        raise ValueError(f"{name} must be a non-null boolean emission/correctness mask")
    return array.astype(bool)


def _prepare(correct: ArrayLike, predicted: ArrayLike, backbones: ArrayLike) -> _GroupArrays:
    correct, predicted = _boolean(correct, "correct"), _boolean(predicted, "emitted")
    backbones = np.asarray(backbones, dtype=str)
    if correct.shape != predicted.shape or backbones.shape != correct.shape or not correct.size:
        raise ValueError("correct, emitted and backbone identities must have the same nonzero row count")
    if np.any(correct & ~predicted):
        raise ValueError("spectra are marked correct with no prediction")
    if any(not value or any(letter not in "ACDEFGHKLMNPQRSTVWY" for letter in value) for value in backbones):
        raise ValueError("backbone_id must be an authoritative nonempty I/L-normalized reference sequence")
    return correct, predicted, backbones


def _points(correct: np.ndarray, predicted: np.ndarray, backbones: np.ndarray) -> dict[str, object]:
    _, balanced, _ = _cluster_layout(backbones, "backbone")
    hits, emitted = float(correct.sum()), float(predicted.sum())
    balanced_emitted = float(balanced @ predicted)
    balanced_hits = float(balanced @ correct)
    return {
        "pep_recall": hits / len(correct),
        "pep_precision": hits / emitted if emitted else 0.0,
        "pep_recall_backbone_balanced": balanced_hits / balanced.sum(),
        "pep_precision_backbone_balanced": balanced_hits / balanced_emitted if balanced_emitted else 0.0,
        "n_spectra": len(correct),
        "n_backbones": len(np.unique(backbones)),
        "estimand": "spectrum_weighted",
        "balanced_estimand": "equal_backbone_row_weighted_ratio",
    }


def _bootstrap_groups(groups: _Groups, replicates: int, rng: np.random.Generator, resampling_unit: str) -> pd.DataFrame:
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
    all_backbones = np.concatenate([references[stratum] for stratum in strata])
    inverse, _, n_units = _cluster_layout(all_backbones, resampling_unit)
    offsets = np.cumsum([0, *[len(references[stratum]) for stratum in strata]])
    memberships = {
        stratum: inverse[left:right] for stratum, left, right in zip(strata, offsets[:-1], offsets[1:], strict=True)
    }
    reduced = {}
    for key, (correct, predicted, _) in groups.items():
        membership = memberships[key[1]]
        present, local = np.unique(membership, return_inverse=True)
        reduced[key] = (
            present,
            np.bincount(local),
            np.bincount(local, weights=correct),
            np.bincount(local, weights=predicted),
        )
    samples = {key: np.empty((replicates, 2)) for key in groups}
    probabilities = np.full(n_units, 1.0 / n_units)
    for start in range(0, replicates, 32):
        stop = min(start + 32, replicates)
        weights = rng.multinomial(n_units, probabilities, size=stop - start)
        for key, (present, sizes, hits, emitted) in reduced.items():
            local_weights = weights[:, present]
            total, matched, answered = local_weights @ sizes, local_weights @ hits, local_weights @ emitted
            recalls = np.divide(matched, total, out=np.full(stop - start, np.nan), where=total > 0)
            # An empty predicted set has no estimable precision, even though the
            # historical display convention for its direct point is zero.
            precision = np.divide(matched, answered, out=np.full(stop - start, np.nan), where=answered > 0)
            samples[key][start:stop] = np.column_stack((recalls, precision))
    records = []
    for (model, stratum), (correct, predicted, backbones) in groups.items():
        stats = _points(correct, predicted, backbones)
        n_local_units = stats["n_backbones"] if resampling_unit == "backbone" else len(correct)
        statuses = []
        for index, metric in enumerate(METRICS):
            low, high, status = _interval(samples[(model, stratum)][:, index], stats[metric], n_local_units)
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
                "inference_scope": "backbone_cluster" if resampling_unit == "backbone" else "conditional_on_spectra",
            }
        )
    return pd.DataFrame(records)


def bootstrap_stratum(  # noqa: PLR0913 - masks, identities and sampling policy are separate inputs
    correct: ArrayLike,
    predicted: ArrayLike,
    replicates: int,
    rng: np.random.Generator,
    *,
    backbone_ids: ArrayLike | None = None,
    resampling_unit: str = "backbone",
) -> dict[str, object]:
    """Bootstrap one stratum; authoritative backbone identities are required.

    Supplying spectrum mode does not remove the requirement: backbone counts
    and the balanced sensitivity estimand must remain observable.
    """
    if backbone_ids is None:
        raise ValueError("authoritative backbone_ids are required")
    prepared = _prepare(correct, predicted, backbone_ids)
    return _bootstrap_groups({("model", "stratum"): prepared}, replicates, rng, resampling_unit).iloc[0].to_dict()


def _load_groups(psm_dir: Path, cell: str) -> tuple[_Groups, list[Path]]:
    groups, identities = {}, {}
    paths = sorted(Path(psm_dir).glob(f"*_{cell}.csv"))
    for path in paths:
        model = path.name.removesuffix(f"_{cell}.csv")
        frame = pd.read_csv(path)
        required = {"species", "spectrum_id", "backbone_id", "is_correct", "emitted"}
        if not required.issubset(frame):
            raise ValueError(
                f"{path}: missing authoritative PSM fields {sorted(required.difference(frame))}; rebuild exports"
            )
        if frame[list(required)].isna().any().any() or frame.duplicated(["species", "spectrum_id"]).any():
            raise ValueError(f"{path}: null or duplicate reference identities")
        for stratum, unsorted_group in frame.groupby("species", sort=True):
            group = unsorted_group.sort_values("spectrum_id", kind="stable")
            ids = group["spectrum_id"].astype(str).to_numpy()
            if stratum in identities and not np.array_equal(ids, identities[stratum]):
                raise ValueError(f"model reference spectrum alignment differs for {stratum}")
            identities[stratum] = ids
            groups[(model, str(stratum))] = _prepare(group["is_correct"], group["emitted"], group["backbone_id"])
    if not groups:
        raise ValueError(f"no PSM tables matched *_{cell}.csv under {psm_dir}")
    return groups, paths


def bootstrap_cell(
    psm_dir: Path, cell: str, replicates: int, seed: int, *, resampling_unit: str = "backbone"
) -> pd.DataFrame:
    """Bootstrap all models/strata on one shared cluster stream, using emission masks."""
    groups, _ = _load_groups(psm_dir, cell)
    result = _bootstrap_groups(groups, replicates, np.random.default_rng(seed), resampling_unit)
    result["seed"] = seed
    return result


def _publication_sources(psm_dir: Path, cell: str) -> list[dict[str, str]]:
    """Record registered PSM paths after checking their publication state."""

    models, cells = load_models(CFG / "models.yaml"), load_datasets(CFG / "datasets.yaml")
    if cell not in cells:
        raise ValueError(f"unregistered PTM cell: {cell}")
    _, paths = _load_groups(psm_dir, cell)
    records = []
    for path in paths:
        model = path.name.removesuffix(f"_{cell}.csv")
        if model not in models:
            raise ValueError(f"unregistered PTM model: {model}")
        valid, reason = psm_artifact_status(
            psm_dir.parent, models[model], cells[cell], prediction_dir(psm_dir.parent, model, cell)
        )
        if not valid:
            raise ValueError(f"{model}/{cell}: unusable PSM provenance: {reason}")
        status = path.with_suffix(".status.json")
        records.append(
            {
                "path": str(path.resolve()),
                "status_path": str(status.resolve()),
            }
        )
    return records


def write_bootstrap_cell(  # noqa: PLR0913 - output identity and sampling controls stay explicit
    destination: Path, psm_dir: Path, cell: str, replicates: int, seed: int, *, resampling_unit: str = "backbone"
) -> pd.DataFrame:
    """Atomically publish a parquet plus source and sampling records."""
    sources = _publication_sources(psm_dir, cell)
    frame = bootstrap_cell(psm_dir, cell, replicates, seed, resampling_unit=resampling_unit)
    temporary = temporary_sibling(destination)
    sidecar = destination.with_suffix(".json")
    temporary_json = temporary_sibling(sidecar)
    try:
        frame.to_parquet(temporary, index=False)
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "cell": cell,
            "sources": sources,
            "psm_dir": str(psm_dir.resolve()),
            "num_replicates": replicates,
            "seed": seed,
            "resampling_unit": resampling_unit,
        }
        temporary_json.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, destination)
        os.replace(temporary_json, sidecar)
    finally:
        temporary.unlink(missing_ok=True)
        temporary_json.unlink(missing_ok=True)
    return validate_bootstrap_cell(destination)


def validate_bootstrap_cell(path: Path) -> pd.DataFrame:  # noqa: C901 - check the complete atomic generation
    """Reconcile schema, cohort, and primary/balanced points with source PSMs."""
    path = Path(path)
    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("PTM bootstrap artifact schema is invalid")
    psm_dir, cell = Path(metadata["psm_dir"]), metadata["cell"]
    if _publication_sources(psm_dir, cell) != metadata["sources"]:
        raise ValueError("PTM bootstrap source paths do not match its cohort record")
    groups, _ = _load_groups(psm_dir, cell)
    frame = pd.read_parquet(path)
    if frame.duplicated(["model", "stratum"]).any() or set(zip(frame["model"], frame["stratum"], strict=True)) != set(
        groups
    ):
        raise ValueError("PTM bootstrap model/stratum cohort does not match sources")
    for name in ("num_replicates", "seed", "resampling_unit"):
        if not frame[name].eq(metadata[name]).all():
            raise ValueError(f"PTM bootstrap {name} differs from provenance")
    for row in frame.to_dict("records"):
        points = _points(*groups[(row["model"], row["stratum"])])
        for name, expected in points.items():
            actual = row[name]
            if (isinstance(expected, str) and actual != expected) or (
                not isinstance(expected, str) and not np.isclose(actual, expected, rtol=1e-10, atol=1e-12)
            ):
                raise ValueError(f"PTM bootstrap {name} does not reconcile with sources")
        for metric in METRICS:
            bounds = np.asarray([row[f"{metric}_lo"], row[f"{metric}_hi"]], dtype=float)
            status = row[f"{metric}_interval_status"]
            if status == "estimable":
                if not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
                    raise ValueError("estimable PTM interval has invalid bounds")
            elif (
                status not in {"insufficient_units", "degenerate", "incomplete_support", "undefined_point"}
                or not np.isnan(bounds).all()
            ):
                raise ValueError("non-estimable PTM interval must have explicit status and NaN bounds")
    return frame


@app.command()
def main(  # noqa: PLR0913 - CLI options stay explicit
    runtag: str = typer.Option("20260628", help="Suite run tag"),
    cell: str = typer.Option("ptm_holdout", help="Dataset cell key"),
    replicates: int = typer.Option(5000, help="Paired cluster bootstrap replicate count"),
    seed: int = typer.Option(20260821, help="Shared cluster RNG seed"),
    out_path: Path = typer.Option(None, help="Parquet destination; defaults under the suite root"),
    resampling_unit: str = typer.Option("backbone", help="backbone, or spectrum conditional diagnostic"),
) -> None:
    """Write provenance-validated PTM points and conservative 95% intervals."""
    root = bench_root(runtag)
    destination = out_path or root / "metrics" / f"{cell}_bootstrap.parquet"
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = write_bootstrap_cell(destination, root / "psm", cell, replicates, seed, resampling_unit=resampling_unit)
    logger.info(f"{len(frame)} (model, stratum) intervals, {replicates} replicates -> {destination}")


if __name__ == "__main__":
    app()
