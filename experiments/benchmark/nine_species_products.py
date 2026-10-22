"""Render Nine Species composites from configured completed scientific products."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from experiments.benchmark.gallery_data import BootstrapEvidence
from experiments.benchmark.nine_species_composite import (
    BAR_METRICS,
    COMPARISON_BENCHMARKS,
    render_composites,
)
from experiments.benchmark.plotting import MAIN_FIGURE_EXCLUDED_MODELS
from experiments.benchmark.pr_reporting import PrCurveCatalog, load_mgf_spectrum_counts
from experiments.benchmark.registry import load_datasets, load_models

DEFAULT_CONFIG = Path(__file__).with_name("config") / "nine_species.json"
app = typer.Typer(add_completion=False)


def _load_bootstrap(root: Path, benchmark: str, counts: dict[str, int], models: list[str]) -> BootstrapEvidence:
    summaries, provenance, replicates = [], [], {}
    for species, count in counts.items():
        prefix = root / "bootstrap" / species / "bootstrap"
        summary = pd.read_csv(prefix.with_suffix(".csv"), float_precision="round_trip")
        expected = {(model, metric) for model in models for metric in BAR_METRICS}
        actual = set(summary[["model", "metric"]].itertuples(index=False, name=None))
        if summary.duplicated(["model", "metric"]).any() or actual != expected:
            raise ValueError(f"{benchmark}/{species}: bootstrap endpoint cohort disagrees with configured models")
        if not summary.dataset.eq(benchmark).all() or not summary.species.eq(species).all():
            raise ValueError(f"{benchmark}/{species}: bootstrap identities disagree with configured products")
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
            if set(archive.files) != {f"{model}__{metric}" for model, metric in expected}:
                raise ValueError(f"{benchmark}/{species}: stored bootstrap arrays disagree with summaries")
            for row in summary.itertuples(index=False):
                replicates[(benchmark, species, row.model, row.metric)] = archive[f"{row.model}__{row.metric}"].copy()
        summaries.append(summary)
        group = summary[["dataset", "species", "num_replicates", "seed", "n_spectra"]].drop_duplicates()
        if len(group) != 1 or group.iloc[0].n_spectra != count:
            raise ValueError(f"{benchmark}/{species}: bootstrap population disagrees with reference spectra")
        provenance.append({**group.iloc[0].to_dict(), "source_prefix": str(prefix)})

    return BootstrapEvidence(pd.concat(summaries, ignore_index=True), replicates, pd.DataFrame(provenance))


def _validate_points(root: Path, benchmark: str, counts: dict[str, int], direct: pd.DataFrame, model: str) -> None:
    predictions = pd.read_csv(
        root / "psm" / f"{model}_{benchmark}.csv",
        usecols=["species", "spectrum_id", "is_correct", "emitted"],
    )
    if (
        predictions.duplicated(["species", "spectrum_id"]).any()
        or predictions.groupby("species").size().to_dict() != counts
    ):
        raise ValueError(f"{model}/{benchmark}: scored spectrum population disagrees with references")
    if not predictions[["is_correct", "emitted"]].isin([True, False]).all().all():
        raise ValueError(f"{model}/{benchmark}: prediction correctness/emission flags must be boolean")
    if (predictions.is_correct & ~predictions.emitted).any():
        raise ValueError(f"{model}/{benchmark}: a correct prediction cannot be an abstention")
    grouped = predictions.groupby("species")[["is_correct", "emitted"]].sum()
    for species, count in counts.items():
        for metric in BAR_METRICS:
            denominator = count if metric == "pep_recall" else grouped.loc[species, "emitted"]
            point = grouped.loc[species, "is_correct"] / denominator if denominator else 1.0
            selected = direct.loc[direct.model.eq(model) & direct.species.eq(species) & direct.metric.eq(metric)]
            if not np.isclose(selected.iloc[0].point, point, rtol=0, atol=1e-15):
                raise ValueError(f"{model}/{benchmark}/{species}/{metric}: point disagrees with scored spectra")


def _load_curves(
    root: Path, benchmark: str, counts: dict[str, int], model: str
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    location = root / "curves" / model
    curves = {}
    for species, count in counts.items():
        frame = pd.read_csv(location / f"{species}.csv", float_precision="round_trip")
        frame.attrs.update(json.loads((location / f"{species}.attrs.json").read_text()))
        if any(
            frame.attrs[key] != value
            for key, value in {
                "n_total": count,
                "bootstrap_seed": 42,
                "bootstrap_replicates": 5000,
                "bootstrap_support_rule": "all_replicates",
            }.items()
        ):
            raise ValueError(f"{model}/{benchmark}/{species}: curve population or uncertainty policy disagrees")
        curves[species] = frame
    available = pd.read_csv(location / "availability.csv")
    if (
        not available.dataset.eq(benchmark).all()
        or not available.model.eq(model).all()
        or not available.status.eq("observed").all()
        or available.species.duplicated().any()
        or set(available.species) != set(counts)
    ):
        raise ValueError(f"{model}/{benchmark}: curve availability disagrees with configured cohort")
    return curves, available


def load_condition(
    root: Path, benchmark: str, counts: dict[str, int], models: list[str]
) -> tuple[BootstrapEvidence, PrCurveCatalog]:
    """Load saved curves and bootstrap draws, checking direct rates against scored spectra.

    Parameters
    ----------
    root : pathlib.Path
        Condition directory containing scored spectra, bootstrap draws and curves.
    benchmark : str
        Exact dataset identity in all configured products.
    counts : dict[str, int]
        Reference spectrum counts by species.
    models : list[str]
        Applicable canonical model identities.

    Returns
    -------
    tuple[BootstrapEvidence, PrCurveCatalog]
        Unchanged saved estimates, replicate arrays, curves and availability.
    """
    assert counts, "a condition requires reference spectra"
    assert models, "a condition requires applicable models"
    assert len(models) == len(set(models)), "model identities must be unique"
    evidence = _load_bootstrap(root, benchmark, counts, models)
    curves, availability = {species: {} for species in counts}, []
    for model in models:
        _validate_points(root, benchmark, counts, evidence.direct, model)
        species_curves, available = _load_curves(root, benchmark, counts, model)
        for species, frame in species_curves.items():
            curves[species][model] = frame
        availability.append(available)
    return evidence, PrCurveCatalog({benchmark: curves}, pd.concat(availability, ignore_index=True))


@app.command()
def main(output_dir: Path, config: Path = DEFAULT_CONFIG) -> None:
    """Rebuild paired composites without rerunning inference, scoring or bootstrap draws."""
    configuration = json.loads(config.read_text())
    root = Path(configuration["campaign_root"]).expanduser()
    assert root.is_absolute(), "campaign_root must be absolute"
    registries = root / configuration["registry_root"]
    models = load_models(registries / "models.yaml")
    datasets = load_datasets(registries / "datasets.yaml")
    assert set(configuration["condition_roots"]) == set(COMPARISON_BENCHMARKS)
    counts, evidence_parts, catalogs = {}, [], []
    for benchmark in COMPARISON_BENCHMARKS:
        counts[benchmark] = load_mgf_spectrum_counts(datasets[benchmark].mgf_dir)
        selected = [
            name
            for name, model in models.items()
            if name not in MAIN_FIGURE_EXCLUDED_MODELS and model.applies_to(benchmark)
        ]
        evidence, catalog = load_condition(
            root / configuration["condition_roots"][benchmark], benchmark, counts[benchmark], selected
        )
        evidence_parts.append(evidence)
        catalogs.append(catalog)
    evidence = BootstrapEvidence(
        pd.concat([part.direct for part in evidence_parts], ignore_index=True),
        {key: value for part in evidence_parts for key, value in part.replicates.items()},
        pd.concat([part.provenance for part in evidence_parts], ignore_index=True),
    )
    catalog = PrCurveCatalog(
        {key: value for part in catalogs for key, value in part.curves.items()},
        pd.concat([part.availability for part in catalogs], ignore_index=True),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "render.log")
    outputs = render_composites(catalog, evidence, counts, models, output_dir)
    evidence.direct.to_csv(output_dir / "peptide_bar_statistics.csv", index=False, float_format="%.17g")
    catalog.availability.to_csv(output_dir / "curve_availability.csv", index=False)
    logger.info("Wrote {} complete Nine Species composite bundles to {}", len(outputs), output_dir)


if __name__ == "__main__":
    app()
