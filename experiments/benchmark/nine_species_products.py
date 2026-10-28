"""Load saved Nine Species uncertainty and reconcile its scored populations."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.benchmark.gallery_data import BootstrapEvidence, load_bootstrap_evidence

BAR_METRICS = ("pep_recall", "pep_precision")


def _validate_points(root: Path, benchmark: str, counts: dict[str, int], direct: pd.DataFrame, model: str) -> None:
    predictions = pd.read_csv(
        root / "psm" / f"{model}_{benchmark}.csv",
        usecols=["species", "source_file", "source_spectrum_id", "is_correct", "emitted"],
        dtype={"source_file": str, "source_spectrum_id": str},
    )
    if (
        predictions.duplicated(["species", "source_file", "source_spectrum_id"]).any()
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


def load_bootstrap_products(
    root: Path, counts: dict[str, dict[str, int]], models: dict[str, list[str]]
) -> BootstrapEvidence:
    """Read standard suite bootstrap products and check their scored populations.

    Parameters
    ----------
    root : pathlib.Path
        Scored suite root containing ``psm/`` and ``bootstrap/results/``.
    counts : dict[str, dict[str, int]]
        Exact reference spectrum counts by benchmark and species.
    models : dict[str, list[str]]
        Explicit figure model selection for each benchmark.

    Returns
    -------
    BootstrapEvidence
        Saved summaries and replicate arrays for the selected model populations.
        Additional models in the scored suite remain outside this figure selection.
    """
    assert counts, "reference benchmarks must be configured"
    assert set(counts) == set(models), "reference and model selections must cover the same benchmarks"
    summaries, provenance, replicates = [], [], {}
    for benchmark, species_counts in counts.items():
        selected = models[benchmark]
        assert species_counts, "each benchmark requires reference spectra"
        assert selected, "each benchmark requires applicable models"
        assert len(selected) == len(set(selected)), "model identities must be unique"
        for species, count in species_counts.items():
            prefix = root / "bootstrap" / "results" / benchmark / species / "bootstrap"
            evidence = load_bootstrap_evidence([prefix])
            summary = evidence.direct
            if not summary.dataset.eq(benchmark).all() or not summary.species.eq(species).all():
                raise ValueError(f"{benchmark}/{species}: bootstrap identities disagree with configured products")
            if not summary.n_spectra.eq(count).all():
                raise ValueError(f"{benchmark}/{species}: bootstrap population disagrees with reference spectra")
            summary = summary.loc[summary.model.isin(selected)]
            peptide = summary.loc[summary.metric.isin(BAR_METRICS)]
            expected = {(model, metric) for model in selected for metric in BAR_METRICS}
            actual = set(peptide[["model", "metric"]].itertuples(index=False, name=None))
            if peptide.duplicated(["model", "metric"]).any() or actual != expected:
                raise ValueError(f"{benchmark}/{species}: bootstrap endpoint cohort disagrees with configured models")
            summaries.append(summary)
            provenance.append(evidence.provenance)
            replicates.update({key: value for key, value in evidence.replicates.items() if key[2] in selected})
    direct = pd.concat(summaries, ignore_index=True)
    for benchmark, selected in models.items():
        for model in selected:
            _validate_points(root, benchmark, counts[benchmark], direct.loc[direct.dataset.eq(benchmark)], model)
    return BootstrapEvidence(direct, replicates, pd.concat(provenance, ignore_index=True))
