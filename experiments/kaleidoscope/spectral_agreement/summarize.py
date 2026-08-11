"""Validate and plot the predicted-versus-observed spectrum cosine comparison."""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger

from experiments.kaleidoscope.spectral_agreement.analysis import (
    CDS_CONTROL_GROUP,
    NON_CDS_GROUP,
    _prediction_source_name,
    accepted_spectrum_groups,
)

mpl.use("Agg")
import matplotlib.pyplot as plt

app = typer.Typer(add_completion=False)
GROUP_COLOURS = ((NON_CDS_GROUP, "#bf616a"), (CDS_CONTROL_GROUP, "#5e81ac"))
# At the 4,000-peptide cap, 1,024 resamples keep each temporary matrix below 32 MiB.
_BOOTSTRAP_BLOCK_REPLICATES = 1_024


def _distribution_summary(subset: pd.DataFrame) -> dict[str, float | int]:
    return {
        "n": len(subset),
        "cosine_min": float(subset["cosine"].min()),
        "cosine_q25": float(subset["cosine"].quantile(0.25)),
        "cosine_median": float(subset["cosine"].median()),
        "cosine_q75": float(subset["cosine"].quantile(0.75)),
        "cosine_max": float(subset["cosine"].max()),
        "matched_fragments_min": int(subset["matched_fragments"].min()),
        "matched_fragments_median": float(subset["matched_fragments"].median()),
    }


def _attach_samples(scored: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    required = {"sample", "predictions"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")
    source_to_sample = manifest.assign(source_file=manifest["predictions"].map(_prediction_source_name)).set_index(
        "source_file"
    )["sample"]
    if source_to_sample.index.duplicated().any():
        raise ValueError("manifest prediction source names must be unique")

    result = scored.copy()
    result["sample"] = result["source_file"].map(source_to_sample)
    if result["sample"].isna().any():
        raise ValueError("a scored spectrum source is absent from the cohort manifest")
    return result


def _eligible_comparison(scored: pd.DataFrame, min_matched: int) -> pd.DataFrame:
    eligible = scored[scored["matched_fragments"].ge(min_matched)].copy()
    groups = set(eligible["group"])
    if groups != {NON_CDS_GROUP, CDS_CONTROL_GROUP}:
        raise ValueError(f"eligible rows must contain exactly both comparison groups, found {sorted(groups)}")
    composition = pd.crosstab([eligible["nAA"], eligible["charge"]], eligible["group"])
    if not composition[NON_CDS_GROUP].eq(composition[CDS_CONTROL_GROUP]).all():
        raise ValueError("non-CDS and CDS controls do not have equal length/charge composition")
    return eligible


def _bootstrap_medians(
    values: np.ndarray,
    rng: np.random.Generator,
    replicates: int,
) -> np.ndarray:
    medians = np.empty(replicates)
    for start in range(0, replicates, _BOOTSTRAP_BLOCK_REPLICATES):
        stop = min(start + _BOOTSTRAP_BLOCK_REPLICATES, replicates)
        samples = rng.choice(values, size=(stop - start, len(values)), replace=True)
        medians[start:stop] = np.median(samples, axis=1)
    return medians


def _bootstrap_median_difference(
    non_cds: np.ndarray,
    cds_control: np.ndarray,
    replicates: int,
) -> list[float]:
    rng = np.random.default_rng(0)
    non_cds_medians = _bootstrap_medians(non_cds, rng, replicates)
    control_medians = _bootstrap_medians(cds_control, rng, replicates)
    differences = non_cds_medians - control_medians
    return [float(value) for value in np.quantile(differences, [0.025, 0.975])]


def build_summary(
    scored: pd.DataFrame,
    psms: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    min_matched: int,
    bootstrap_replicates: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Check the comparison contract and return its statistics and eligible rows."""
    required = {"source_file", "spec_idx", "key", "group", "nAA", "charge", "cosine", "matched_fragments"}
    missing = required - set(scored.columns)
    if missing:
        raise ValueError(f"scored table is missing columns: {sorted(missing)}")
    if min_matched < 1:
        raise ValueError("min_matched must be at least 1")
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be at least 1")

    scored = _attach_samples(scored, manifest)
    accepted_calls = accepted_spectrum_groups(psms)
    accepted_keys = set(accepted_calls[["sample", "spec_idx", "key", "group"]].itertuples(index=False, name=None))
    selected_keys = set(scored[["sample", "spec_idx", "key", "group"]].itertuples(index=False, name=None))
    if not selected_keys <= accepted_keys:
        raise ValueError("a selected representative is not an accepted cohort call in its reported group")
    accepted_dark = accepted_calls[accepted_calls["group"].eq(NON_CDS_GROUP)]

    eligible = _eligible_comparison(scored, min_matched)
    values = {
        group: eligible.loc[eligible["group"].eq(group), "cosine"].to_numpy()
        for group in (NON_CDS_GROUP, CDS_CONTROL_GROUP)
    }
    summary: dict[str, object] = {
        "cohort_accepted_dark_spectra": len(accepted_dark),
        "cohort_accepted_dark_peptides": accepted_dark["key"].nunique(),
        "scored_dark_representatives": len(eligible[eligible["group"].eq(NON_CDS_GROUP)]),
        "scored_representatives_are_accepted_calls": True,
        "length_charge_composition_equal": True,
        "minimum_matched_fragments": min_matched,
        "excluded_below_minimum_matched_fragments": len(scored) - len(eligible),
        "non_cds": _distribution_summary(eligible[eligible["group"].eq(NON_CDS_GROUP)]),
        "cds_control": _distribution_summary(eligible[eligible["group"].eq(CDS_CONTROL_GROUP)]),
        "median_difference_non_cds_minus_control": float(
            np.median(values[NON_CDS_GROUP]) - np.median(values[CDS_CONTROL_GROUP])
        ),
        "median_difference_bootstrap_95_ci": _bootstrap_median_difference(
            values[NON_CDS_GROUP],
            values[CDS_CONTROL_GROUP],
            bootstrap_replicates,
        ),
    }
    return summary, eligible


def plot_distributions(scored: pd.DataFrame, out_dir: Path) -> None:
    """Write overlaid cosine histograms for the two matched groups."""
    figure, axis = plt.subplots(figsize=(5.2, 3.2), dpi=200)
    bins = np.linspace(0, 1, 41)
    for group, colour in GROUP_COLOURS:
        values = scored.loc[scored["group"].eq(group), "cosine"].dropna()
        axis.hist(
            values,
            bins=bins,
            alpha=0.55,
            color=colour,
            density=True,
            label=f"{group} (n={len(values):,}, median {values.median():.2f})",
        )
    axis.set_xlabel("cosine similarity, predicted vs observed MS2")
    axis.set_ylabel("density")
    axis.legend(frameon=False, fontsize=7)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    for suffix in (".png", ".pdf"):
        figure.savefig((out_dir / "spectral_agreement").with_suffix(suffix), bbox_inches="tight")
    plt.close(figure)


@app.command()
def run(  # noqa: PLR0913
    scored_tsv: Path = typer.Option(..., exists=True, dir_okay=False),
    cohort_results: Path = typer.Option(..., exists=True, dir_okay=False),
    manifest_path: Path = typer.Option(..., "--manifest", exists=True, dir_okay=False),
    out_dir: Path = typer.Option(...),
    min_matched: int = typer.Option(3, min=1),
    bootstrap_replicates: int = typer.Option(50_000, min=1),
) -> None:
    """Verify the comparison, write its summary, and draw its distribution plot."""
    summary, eligible = build_summary(
        pd.read_csv(scored_tsv, sep="\t"),
        pd.read_parquet(cohort_results),
        pd.read_csv(manifest_path, sep="\t"),
        min_matched=min_matched,
        bootstrap_replicates=bootstrap_replicates,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_distributions(eligible, out_dir)
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
