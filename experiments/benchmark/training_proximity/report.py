"""Summarize peptide precision and recall by training relatives and edit distance."""

from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from alphanovo.utils.figures.bands import validate_stroke_widths
from alphanovo.utils.figures.baselines import BASELINE_COLORS, BASELINE_MARKERS, ordered_models
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from alphanovo.utils.figures.layout import check_artwork
from experiments.benchmark.bootstrap_metrics import bootstrap_peptide_groups
from experiments.immunopeptidomics.shared.panel_style import (
    BACKDROP_COLOR,
    compact_facet_rows,
    count_backdrop,
    model_handles,
)

__all__ = [
    "_attach_intervals",
    "_distance_groups",
    "_subset_masks",
    "confidence_intervals",
    "draw_distances",
]

COHORTS = ("HLA-I", "HLA-II", "Non-tryptic")
KEYS = ["cohort", "species", "raw_name", "spec_idx"]
METRICS = ("peptide_recall", "peptide_precision")
RELATIVES = {
    "exact": "Identical backbone",
    "edit1": "One-edit relative",
    "shared9": "Shared 9-residue segment",
    "nested80": "Nested relative (at least 9 residues)",
    "nested80_min8": "Nested relative (at least 8 residues)",
    "shared8": "Shared 8-residue segment",
}


def _subset_masks(group: pd.DataFrame) -> list[tuple[dict[str, str], pd.Series]]:
    selections = [
        (
            {"subset": "all", "relationship": "All reference PSMs", "membership": "all"},
            pd.Series(data=True, index=group.index),
        )
    ]
    for column, label in RELATIVES.items():
        selections.extend(
            (
                {"subset": column, "relationship": label, "membership": "present" if present else "absent"},
                group[column].eq(present),
            )
            for present in (True, False)
        )
    selections.append(
        (
            {
                "subset": "unfamiliar",
                "relationship": "No exact, one-edit or shared-8 relative",
                "membership": "present",
            },
            ~group.exact & ~group.edit1 & ~group.shared8,
        )
    )
    for metadata, _ in selections:
        metadata["stratum"] = f"subset:{metadata['subset']}:{metadata['membership']}"
    return selections


def _distance_groups(
    frame: pd.DataFrame, distance_max_separate: int
) -> Iterator[tuple[dict[str, str | int], pd.DataFrame]]:
    assert distance_max_separate >= 0
    assert frame.distance_min.notna().all()
    assert frame.distance_min.ge(0).all()
    assert frame.distance_min.eq(np.floor(frame.distance_min)).all()
    bins = frame.distance_min.clip(upper=distance_max_separate + 1).astype(int)
    for bin_key, group in frame.groupby(bins, sort=True):
        distance = int(bin_key)
        label = str(distance) if distance <= distance_max_separate else f">{distance_max_separate}"
        yield {"stratum": f"distance:{distance}", "distance_bin": distance, "distance_label": label}, group


def confidence_intervals(frame: pd.DataFrame, replicates: int, seed: int, distance_max_separate: int) -> pd.DataFrame:
    """Bootstrap models, overlapping subsets and distance bins on shared draws.

    Parameters
    ----------
    frame : pandas.DataFrame
        Aligned model scores with training-relative flags and exact distances.
    replicates : int
        Number of paired backbone-cluster bootstrap draws within each cohort.
    seed : int
        Seed for the shared random stream.
    distance_max_separate : int
        Largest separate distance bin; larger distances are pooled before resampling.

    Returns
    -------
    pandas.DataFrame
        PSM-weighted estimates and 95% percentile intervals. Unavailable bounds
        remain NaN with explicit statuses. Empty subsets are omitted.
    """
    assert not frame.empty
    assert not frame.duplicated(["model", *KEYS]).any()
    rng = np.random.default_rng(seed)
    records = []
    for cohort, population in frame.groupby("cohort", sort=True):
        groups = {}
        identities = None
        for model, unsorted in population.groupby("model", sort=True):
            group = unsorted.sort_values(KEYS).reset_index(drop=True)
            reference = group[[*KEYS, "seq_il", *RELATIVES, "distance_min"]]
            if identities is not None:
                assert reference.equals(identities), "Models must use the same ordered reference PSMs and bins"
            identities = reference
            selections = [(metadata["stratum"], group.loc[mask]) for metadata, mask in _subset_masks(group)]
            selections.extend(
                (metadata["stratum"], selected) for metadata, selected in _distance_groups(group, distance_max_separate)
            )
            for stratum, selected in selections:
                if not selected.empty:
                    groups[(model, stratum)] = (
                        selected.pep_match.to_numpy(dtype=bool),
                        selected.pred_nonempty.to_numpy(dtype=bool),
                        selected.seq_il.to_numpy(dtype=str),
                    )
        result = bootstrap_peptide_groups(groups, replicates, rng, "backbone")
        result["cohort"] = cohort
        records.append(result)
        logger.info("Bootstrapped {}: {} model/subset estimates, {} draws", cohort, len(result), replicates)
    result = pd.concat(records, ignore_index=True)
    result = result.rename(columns={column: column.replace("pep_", "peptide_") for column in result})
    result["seed"] = seed
    result["confidence_level"] = 0.95
    return result


def _attach_intervals(points: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "cohort", "stratum"]
    result = points.merge(intervals, on=keys, how="left", validate="one_to_one", suffixes=("", "_bootstrap"))
    populated = result.psms.gt(0)
    assert result.loc[populated, "psms"].eq(result.loc[populated, "n_psms"]).all()
    assert result.loc[populated, "backbones"].eq(result.loc[populated, "n_backbones"]).all()
    for metric in METRICS:
        np.testing.assert_allclose(result.loc[populated, metric], result.loc[populated, f"{metric}_bootstrap"])
        result.loc[~populated, f"{metric}_interval_status"] = "empty_subset"
    result["num_replicates"] = int(intervals.num_replicates.iloc[0])
    result["seed"] = int(intervals.seed.iloc[0])
    result["confidence_level"] = 0.95
    result["resampling_unit"] = "backbone"
    columns = [
        *points.columns,
        *[f"{metric}_{suffix}" for metric in METRICS for suffix in ("lo", "hi", "interval_status")],
        "num_replicates",
        "seed",
        "confidence_level",
        "resampling_unit",
    ]
    assert result.loc[populated, [f"{metric}_interval_status" for metric in METRICS]].notna().all().all()
    return result[columns].drop(columns="stratum")


def _place_count_labels(figure: plt.Figure, regions: dict[plt.Axes, list[np.ndarray]]) -> None:
    """Place count labels in measured gaps between both models' intervals and connecting lines."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    clearance_px = (
        (np.sqrt(plot_settings.marker_areas["small"]) / 2 + plot_settings.axes["label_pad"]) * figure.dpi / 72
    )
    for axis, intervals in regions.items():
        curves = [
            (*axis.transData.transform(bounds[:, :2]).T, axis.transData.transform(bounds[:, [0, 2]])[:, 1])
            for bounds in intervals
        ]
        for label in axis.texts:
            box = label.get_window_extent(renderer)
            edges_px = np.array([box.x0 - clearance_px, box.x1 + clearance_px])
            low = np.concatenate(
                [
                    [*lower[(x >= edges_px[0]) & (x <= edges_px[1])], *np.interp(edges_px, x, lower)]
                    for x, lower, _ in curves
                ]
            )
            high = np.concatenate(
                [
                    [*upper[(x >= edges_px[0]) & (x <= edges_px[1])], *np.interp(edges_px, x, upper)]
                    for x, _, upper in curves
                ]
            )
            candidates = [box.y0, *(high + clearance_px), *(low - clearance_px - box.height)]
            for bottom in sorted(candidates, key=lambda value: abs(value - box.y0)):
                if bottom < axis.bbox.y0 or bottom + box.height > axis.bbox.y1:
                    continue
                if np.any((bottom < high + clearance_px) & (bottom + box.height > low - clearance_px)):
                    continue
                label.set_y(axis.transAxes.inverted().transform((box.x0, bottom))[1])
                break


def _draw_model_distances(
    axis: plt.Axes, selected: pd.DataFrame, model: str, metric: str, positions: np.ndarray
) -> np.ndarray:
    """Draw the model's estimates and return their vertical bounds for count-label placement."""
    point = selected[metric].to_numpy()
    estimable = selected[f"{metric}_interval_status"].eq("estimable").to_numpy()
    low = selected[f"{metric}_lo"].to_numpy()
    high = selected[f"{metric}_hi"].to_numpy()
    color = BASELINE_COLORS[model]
    axis.plot(positions, point, color=color, linewidth=plot_settings.linewidths["large"], zorder=5)
    # Draw absolute percentile endpoints: a percentile interval need
    # not contain the direct estimate, so asymmetric yerr can be negative.
    axis.vlines(
        positions[estimable],
        low[estimable],
        high[estimable],
        color=color,
        linewidth=plot_settings.linewidths["medium"],
        zorder=5,
    )
    for endpoint in (low, high):
        axis.hlines(
            endpoint[estimable],
            positions[estimable] - 0.09,
            positions[estimable] + 0.09,
            color=color,
            linewidth=plot_settings.linewidths["medium"],
            zorder=5,
        )
    for available in (True, False):
        mask = np.isfinite(point) & (estimable == available)
        axis.scatter(
            positions[mask],
            point[mask],
            marker=BASELINE_MARKERS[model],
            s=plot_settings.marker_areas["small"],
            facecolors=color if available else "white",
            edgecolors=color,
            linewidths=plot_settings.linewidths["medium"],
            zorder=6,
            clip_on=False,
        )
    return np.column_stack((positions, np.fmin(point, low), np.fmax(point, high)))


def draw_distances(metrics: pd.DataFrame, models: list[str], width: str, height_mm: float) -> plt.Figure:
    """Draw recall and precision with labelled reference-PSM count backdrops.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Observed distance-bin metrics for all three supplement cohorts.
    models : list of str
        Models to display in the shared benchmark order.
    width : str
        Shared figure-width preset.
    height_mm : float
        Explicit authored canvas height in millimetres.

    Returns
    -------
    matplotlib.figure.Figure
        Two metric panels per cohort, with integer bins and a pooled upper tail.
    """
    assert set(metrics.cohort) == set(COHORTS)
    assert set(metrics.model) == set(models)
    assert len(models) == len(set(models))
    models = ordered_models(models)
    figure, axes = create_figure(2, 3, figsize=(plot_settings.preset_sizes[width] / 25.4, height_mm / 25.4))
    handles = model_handles(models, markers=True)
    for handle in handles:
        handle.set_markersize(np.sqrt(plot_settings.marker_areas["small"]))
        handle.set_linewidth(plot_settings.linewidths["large"])
    figure.legend(
        handles=[*handles, Patch(facecolor=BACKDROP_COLOR, label="Reference PSMs")],
        loc="outside lower center",
        ncol=len(models) + 1,
        frameon=False,
    )
    regions = {}
    for column, cohort in enumerate(COHORTS):
        data = metrics.loc[metrics.cohort.eq(cohort)]
        populations = data.pivot(index="distance_bin", columns="model", values="psms")  # noqa: PD010 - reject duplicate model/bin estimates
        assert populations.notna().all().all()
        assert populations.nunique(axis=1).eq(1).all()
        distances = np.arange(int(populations.index.min()), int(populations.index.max()) + 1)
        labels = data.drop_duplicates("distance_bin").set_index("distance_bin").distance_label.to_dict()
        counts = populations[models[0]].reindex(distances).fillna(0).to_numpy(dtype=int)
        positions = np.arange(len(distances))
        for row, (metric, denominator) in enumerate(
            (("peptide_recall", "all reference PSMs"), ("peptide_precision", "emitted predictions"))
        ):
            axis = axes[row, column]
            regions[axis] = []
            for model in models:
                selected = data.loc[data.model.eq(model)].set_index("distance_bin").reindex(distances)
                regions[axis].append(_draw_model_distances(axis, selected, model, metric, positions))
            count_backdrop(axis, counts, label_rotation=90 if len(distances) > 8 else 0)
            for label in axis.texts:
                x, y = label.get_position()
                label.set_position((x, max(y, 0.12)))
            axis.set_ylim(0, 1.03)
            axis.set_xlim(-0.6, len(distances) - 0.4)
            axis.set_xticks(positions, [labels.get(distance, str(distance)) for distance in distances])
            axis.set_yticks(np.linspace(0, 1, 5))
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            if column == 0:
                axis.set_ylabel(f"{metric.replace('_', ' ').capitalize()}\n({denominator})")
            if row == 0:
                axis.set_title(cohort)
            else:
                axis.set_xlabel("Minimum edit distance to\nAlphaNovo training peptides")
    compact_facet_rows(figure)
    _place_count_labels(figure, regions)
    figure.canvas.draw()
    check_artwork(figure)
    validate_stroke_widths(figure)
    return figure
