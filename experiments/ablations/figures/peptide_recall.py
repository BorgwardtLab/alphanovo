"""Compute absolute peptide-recall intervals for species ablation panels."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from loguru import logger

from alphanovo.utils.bootstrap import BootstrapSettings, cluster_bootstrap
from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.inference_results import (
    InferenceSelection,
    PairedSpectrumCorrectness,
    load_aligned_panel,
)
from experiments.ablations.figures.statistics import write_statistics
from experiments.ablations.figures.study_inputs import panel_groups
from experiments.ablations.labels import LABELS
from experiments.ablations.species import NONTRYPTIC, TEST_REGIMES

MEASURE = "spectrum_weighted_absolute_peptide_recall"


@dataclass(frozen=True)
class BootstrapResult:
    """Store checkpoint recall intervals, paired draws and sampling settings.

    Parameters
    ----------
    rows : list of dict
        Absolute peptide recall and confidence intervals in percent per checkpoint.
    metadata : dict
        Sampling unit, replicate count, seeds and conditional inference scope.
    draws : numpy.ndarray
        Paired sampled values shaped ``(replicates, variants)``.
    """

    rows: list[dict]
    metadata: dict
    draws: np.ndarray


def _metadata(panel: PairedSpectrumCorrectness, n_groups: int, replicates: int, seed: int) -> dict:
    return {
        "num_replicates": replicates,
        "bootstrap_seed": seed,
        "resampling_unit": "unmodified_I_to_L_backbone",
        "draw_size": n_groups,
        "estimand": "spectrum_weighted_absolute_peptide_recall",
        "confidence_level": 0.95,
        "interval_method": "paired_percentile",
        "inference_scope": "evaluation_sample_conditional_on_fixed_trained_checkpoints",
        "training_seed": {
            variant: {dataset: settings[variant]["training_seed"] for dataset, settings in panel.metadata.items()}
            for variant in panel.variants
        },
        "metric": "recorded_mass_peptide_recall_with_score_ge_zero",
        "source_settings": panel.metadata,
        "reference": panel.reference,
    }


def absolute_bootstrap(panel: PairedSpectrumCorrectness, *, replicates: int = 2000, seed: int = 42) -> BootstrapResult:
    """Estimate absolute peptide recall with shared backbone-cluster draws.

    Parameters
    ----------
    panel : PairedSpectrumCorrectness
        Aligned per-spectrum successes and global reference backbone identities.
    replicates : int, default=2000
        Monte Carlo replicate count.
    seed : int, default=42
        Resampling RNG seed, independent of model training seeds.

    Returns
    -------
    BootstrapResult
        Spectrum-weighted absolute recall in percent and empirical percentile
        intervals for every checkpoint, including the reference.
    """
    n_spectra = len(panel.spectrum_ids)
    result = cluster_bootstrap(
        panel.correctness,
        panel.backbone_ids,
        settings=BootstrapSettings(replicates=replicates, seed=seed, confidence_level=0.95),
        scale=100,
    )
    rows = []
    for column, variant in enumerate(panel.variants):
        row = {
            "variant": variant,
            "panel": panel.name,
            "recall_percent": float(result.estimates[column]),
            "lower_percent": float(result.lower[column]),
            "upper_percent": float(result.upper[column]),
            "n_spectra": n_spectra,
            "n_groups": result.n_units,
            "status": result.statuses[column],
            "is_reference": variant == panel.reference,
        }
        rows.append(row)
    metadata = _metadata(panel, result.n_units, replicates, seed)
    return BootstrapResult(rows, metadata, result.draws)


def recall_groups(study: dict) -> list[tuple[str, str, list[str], dict[str, InferenceSelection], str]]:
    """Retain every original panel and add the pooled nontryptic sources.

    Parameters
    ----------
    study : dict
        Selected evaluation manifests and dataset cohorts.

    Returns
    -------
    list of tuple
        Comparisons, panel names, datasets, profile selections, and references.
    """
    groups = panel_groups(study)
    nontryptic = [
        (comparison, "Test: nontryptic", list(NONTRYPTIC), selections, reference)
        for comparison, name, _, selections, reference in groups
        if name == "Test: all four species"
    ]
    return [*groups, *nontryptic]


def _collect_statistics(study: dict) -> tuple[list, list, dict[str, np.ndarray]]:
    rows, sources, draws = [], [], {}
    for index, (comparison, name, datasets, selections, reference) in enumerate(recall_groups(study)):
        panel = load_aligned_panel(selections, name=name, datasets=datasets, reference=reference)
        result = absolute_bootstrap(panel, **study["bootstrap"])
        for row in result.rows:
            row.update(comparison=comparison, label=LABELS[row["variant"]])
        key = f"panel_{index}"
        rows.extend(result.rows)
        sources.append(
            {
                "comparison": comparison,
                "panel": name,
                "variants": list(panel.variants),
                "replicates_key": key,
                **result.metadata,
            }
        )
        draws[key] = result.draws
        logger.info("Computed absolute recall: {}, {}", comparison, name)
    return rows, sources, draws


def analyze_peptide_recall(study_path: Path, output_root: Path) -> dict:
    """Write absolute intervals from exact prediction sources and shared draws.

    Parameters
    ----------
    study_path : pathlib.Path
        Selected checkpoints, manifests and bootstrap settings.
    output_root : pathlib.Path
        Fresh artifact directory containing a new statistics subdirectory.

    Returns
    -------
    dict
        Absolute recall estimates, intervals, scientific settings and coverage.
    """
    study = json.loads(study_path.read_text())
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "recall.log")
    rows, sources, draws = _collect_statistics(study)
    direction_beams = {
        settings["total_beams"]
        for source in sources
        if source["comparison"] == "decoder_direction"
        for dataset in source["source_settings"].values()
        for settings in dataset.values()
    }
    if len(direction_beams) != 1:
        raise ValueError("Direction comparisons require one total beam budget across all datasets.")
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "study": str(study_path.resolve()),
        "measure": MEASURE,
        "bootstrap": study["bootstrap"],
        "direction_total_beams": direction_beams.pop(),
        "test_regimes": TEST_REGIMES,
        "training_seed_uncertainty": "not_estimated_one_seed_per_checkpoint",
        "rows": rows,
        "sources": sources,
    }
    write_statistics(report, draws, output_root / "statistics")
    return report
