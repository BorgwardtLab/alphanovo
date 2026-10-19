"""Export paired correctness transitions without rendering individual panels.

Adapted from AlphaNovo ``effect_plot.correctness_transitions`` and
``validate_effects``; the local export writes data and provenance only:
https://github.com/MannLabs/alphanovo/blob/35a2c0d2a8d2265bfd7471daebb98f4388bdb3dc/experiments/ablations/isolation_window/effect_plot.py
"""

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.benchmark.isolation_window.analysis import sha256

COHORTS = (
    "Monodelphis_domestica",
    "Chromera_Velia",
    "Oryzias_latipes",
    "Phaeodactylum_tricornutum",
    "N_crassa",
)
OPERATING_POINTS = ("score_ge_zero", "all_emitted")
STATES = ("both_correct", "window_gain", "window_loss", "neither_correct")


def correctness_transitions(spectra: pd.DataFrame) -> pd.DataFrame:
    """Count correct predictions under both modes using all reference spectra.

    Parameters
    ----------
    spectra : pandas.DataFrame
        Paired spectrum identifiers, native scores, emission and correctness flags.

    Returns
    -------
    pandas.DataFrame
        Correctness states for every cohort and operating point, retaining the
        full reference-spectrum denominator.
    """
    if spectra.empty or spectra.duplicated(["dataset", "spec_idx"]).any():
        raise ValueError("Require nonempty unique dataset/spec_idx spectrum entries.")
    if set(spectra["dataset"]) != set(COHORTS):
        raise ValueError("Paired effects require the complete five-species cohort.")
    records = []
    for dataset in COHORTS:
        group = spectra.loc[spectra["dataset"].eq(dataset)]
        for mode in ("ppm", "window"):
            for quantity in ("emitted", "correct"):
                values = group[f"{mode}_{quantity}"]
                if not pd.api.types.is_bool_dtype(values.dtype) or values.isna().any():
                    raise ValueError("Emission and correctness flags must be explicit booleans.")
            emitted, correct = group[f"{mode}_emitted"], group[f"{mode}_correct"]
            if (correct & ~emitted).any() or not np.isfinite(group.loc[emitted, f"{mode}_score"]).all():
                raise ValueError("Require finite emitted scores and no correct empty predictions.")
        for point in OPERATING_POINTS:
            correct = {
                mode: group[f"{mode}_correct"] & (group[f"{mode}_score"].ge(0) if point == "score_ge_zero" else True)
                for mode in ("ppm", "window")
            }
            ppm, window = correct["ppm"], correct["window"]
            records.append(
                {
                    "dataset": dataset,
                    "operating_point": point,
                    "n_spectra": len(group),
                    "both_correct": int((ppm & window).sum()),
                    "window_gain": int((~ppm & window).sum()),
                    "window_loss": int((ppm & ~window).sum()),
                    "neither_correct": int((~ppm & ~window).sum()),
                }
            )
    result = pd.DataFrame(records)
    assert result[list(STATES)].sum(axis=1).eq(result.n_spectra).all()
    assert not result.duplicated(["dataset", "operating_point"]).any()
    return result


def validate_effects(differences: pd.DataFrame, transitions: pd.DataFrame) -> pd.DataFrame:
    """Validate saved effect intervals against the paired correctness counts.

    Parameters
    ----------
    differences : pandas.DataFrame
        Completed paired-bootstrap differences and interval availability.
    transitions : pandas.DataFrame
        Correctness-state counts for both operating points.

    Returns
    -------
    pandas.DataFrame
        Validated recall and precision differences for every cohort.
    """
    effects = differences.loc[differences.metric.isin(["precision", "recall"])].copy()
    expected = {
        (dataset, point, metric)
        for dataset in COHORTS
        for point in OPERATING_POINTS
        for metric in ("precision", "recall")
    }
    keys = ["dataset", "operating_point", "metric"]
    if len(effects) != len(expected) or set(effects[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Require both supplied metrics and operating points for every cohort.")
    counts = transitions.set_index(["dataset", "operating_point"], verify_integrity=True)
    for row in effects.itertuples(index=False):
        count = counts.loc[(row.dataset, row.operating_point)]
        if row.n_spectra != count.n_spectra:
            raise ValueError("Supplied effects and paired spectra have different denominators.")
        if row.metric == "recall" and not np.isclose(
            row.delta_pp, 100 * (count.window_gain - count.window_loss) / count.n_spectra, atol=1e-10, rtol=0
        ):
            raise ValueError("Supplied recall effect disagrees with paired correctness gains/losses.")
        bounds = np.asarray([row.lower_pp, row.upper_pp], dtype=float)
        if row.status == "estimable":
            if not np.isfinite(bounds).all() or bounds[0] > bounds[1] or row.undefined_replicates:
                raise ValueError("Estimable intervals require finite ordered supplied bounds.")
        elif not np.isnan(bounds).all():
            raise ValueError("Unavailable intervals must remain undefined.")
    assert effects.n_spectra.gt(0).all()
    return effects


def export_transitions(analysis_root: Path, output_root: Path) -> pd.DataFrame:
    """Verify completed analysis inputs and export correctness transitions.

    Parameters
    ----------
    analysis_root : pathlib.Path
        Completed paired analysis containing its audit and source CSV files.
    output_root : pathlib.Path
        Fresh destination for the transition CSV and input identity receipt.

    Returns
    -------
    pandas.DataFrame
        Exported cohort and operating-point correctness counts.
    """
    if output_root.exists():
        raise FileExistsError(f"Choose a fresh transition output directory: {output_root}")
    audit_path = analysis_root / "pairing_audit.json"
    audit = json.loads(audit_path.read_text())
    identities = {}
    for filename in ("differences.csv", "paired_spectra.csv"):
        path = analysis_root / filename
        digest = sha256(path)
        if digest != audit["artifacts"][filename]:
            raise ValueError(f"Completed analysis changed: {filename}")
        identities[filename] = {"path": str(path.resolve()), "sha256": digest}
    spectra = pd.read_csv(analysis_root / "paired_spectra.csv")
    result = correctness_transitions(spectra)
    validate_effects(pd.read_csv(analysis_root / "differences.csv"), result)
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "transitions.log")
    result.to_csv(output_root / "correctness_transitions.csv", index=False)
    receipt = {
        "pairing_audit": {"path": str(audit_path.resolve()), "sha256": sha256(audit_path)},
        "artifacts": identities,
    }
    (output_root / "source.json").write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Exported paired correctness counts for {} cohorts", result.dataset.nunique())
    assert result[list(STATES)].sum(axis=1).eq(result.n_spectra).all()
    return result


def run(
    analysis_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output_root: Annotated[Path, typer.Option()],
) -> None:
    """Export paired correctness gains and losses without creating figure panels."""
    export_transitions(analysis_root, output_root)
