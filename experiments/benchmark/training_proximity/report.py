"""Summarize peptide precision and recall by training relatives and edit distance."""

import json
from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
import yaml
from loguru import logger
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from alphanovo.utils.figures.layout import check_artwork
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_metrics import precision_recall_from_counts
from experiments.benchmark.bootstrap_metrics import _validate_arrays
from experiments.benchmark.ptm_holdout_bootstrap import _bootstrap_groups
from experiments.immunopeptidomics.shared.panel_style import (
    BACKDROP_COLOR,
    MODEL_DISPLAY,
    compact_facet_rows,
    count_backdrop,
    model_color,
    model_handles,
    model_marker,
    save_figure_formats,
)

COHORTS = ("HLA-I", "HLA-II", "Non-tryptic")
KEYS = ["cohort", "species", "raw_name", "spec_idx"]
METRICS = ("peptide_recall", "peptide_precision")
app = typer.Typer(add_completion=False, help=__doc__)
RELATIVES = {
    "exact": "Identical backbone",
    "edit1": "One-edit relative",
    "shared9": "Shared 9-residue segment",
    "nested80": "Nested relative (at least 9 residues)",
    "nested80_min8": "Nested relative (at least 8 residues)",
    "shared8": "Shared 8-residue segment",
}


def align_scores(scores: pd.DataFrame, outcomes: pd.DataFrame, model: str) -> pd.DataFrame:
    """Validate and order a model's scores against the complete frozen population.

    Parameters
    ----------
    scores, outcomes : pandas.DataFrame
        Model mass scores and original supplement reference PSM identities.
    model : str
        Expected model name in the scored input.

    Returns
    -------
    pandas.DataFrame
        Scores in canonical reference order, including every abstention.
    """
    identity_columns = [*KEYS, "seq_il"]
    assert not outcomes.empty
    assert not outcomes.duplicated(KEYS).any()
    assert not scores[identity_columns].isna().any().any()
    assert not scores.duplicated(KEYS).any()
    scores = scores.sort_values(KEYS).reset_index(drop=True)
    assert scores[identity_columns].equals(outcomes[identity_columns].sort_values(KEYS).reset_index(drop=True)), (
        "Mass scores must retain every original supplement PSM and reference backbone"
    )
    assert scores.model.eq(model).all()
    _validate_arrays(
        {
            **{
                column: scores[column].to_numpy()
                for column in ("pep_match", "pred_nonempty", "aa_matches", "aa_predicted", "aa_target")
            },
            "backbone_id": scores.seq_il.to_numpy(dtype=str),
        }
    )
    return scores


def summarize(frame: pd.DataFrame) -> dict[str, int | float]:
    """Reduce mass-match counts without removing abstentions or repeated PSMs.

    Parameters
    ----------
    frame : pandas.DataFrame
        Selected reference PSMs with current benchmark match counts and ``seq_il``.

    Returns
    -------
    dict
        PSM, backbone, emitted and matched counts, peptide recall and precision.
        Empty subsets have undefined rates; nonempty subsets with no emissions
        retain the benchmark's precision convention of one.
    """
    values = precision_recall_from_counts(
        aa_target=int(frame.aa_target.sum()),
        aa_predicted=int(frame.aa_predicted.sum()),
        aa_matched=int(frame.aa_matches.sum()),
        pep_target=len(frame),
        pep_emitted=int(frame.pred_nonempty.sum()),
        pep_matched=int(frame.pep_match.sum()),
    )
    assert 0 <= frame.pep_match.sum() <= frame.pred_nonempty.sum() <= len(frame)
    return {
        "psms": len(frame),
        "backbones": frame.seq_il.nunique(),
        "predictions_emitted": int(frame.pred_nonempty.sum()),
        "psms_matched": int(frame.pep_match.sum()),
        "peptide_recall": values["pep_recall"],
        "peptide_precision": values["pep_precision"] if len(frame) else np.nan,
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


def subset_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize overlapping relative categories and their complements per cohort.

    Parameters
    ----------
    frame : pandas.DataFrame
        Scored PSMs joined to complete training-relative flags.

    Returns
    -------
    pandas.DataFrame
        Descriptive PSM-weighted metrics for all PSMs, each relative category,
        its complement and the supplement's unfamiliar-peptide sensitivity.
    """
    assert frame[list(RELATIVES)].isin([True, False]).all().all()
    records = []
    for (model, cohort), group in frame.groupby(["model", "cohort"], sort=False):
        for metadata, mask in _subset_masks(group):
            records.append({"model": model, "cohort": cohort, **metadata, **summarize(group.loc[mask])})
    return pd.DataFrame(records)


def _distance_groups(
    frame: pd.DataFrame, distance_max_separate: int
) -> Iterator[tuple[dict[str, str | int], pd.DataFrame]]:
    assert distance_max_separate >= 0
    assert frame.distance_min.notna().all()
    assert frame.distance_min.ge(0).all()
    assert frame.distance_min.eq(np.floor(frame.distance_min)).all()
    bins = frame.distance_min.clip(upper=distance_max_separate + 1).astype(int)
    for distance, group in frame.groupby(bins, sort=True):
        label = str(distance) if distance <= distance_max_separate else f">{distance_max_separate}"
        yield {"stratum": f"distance:{distance}", "distance_bin": int(distance), "distance_label": label}, group


def distance_metrics(frame: pd.DataFrame, distance_max_separate: int) -> pd.DataFrame:
    """Summarize integer distance bins with a pooled upper tail.

    Parameters
    ----------
    frame : pandas.DataFrame
        Scored reference PSMs with integer ``distance_min`` and cohort labels.
    distance_max_separate : int
        Largest distance retained separately. All larger distances share a bin.

    Returns
    -------
    pandas.DataFrame
        Metrics and reference PSM populations for each observed bin. The pooled
        tail has index ``distance_max_separate + 1`` and an explicit label.
    """
    result = pd.DataFrame(
        [
            {
                "model": model,
                "cohort": cohort,
                **metadata,
                **summarize(group),
            }
            for (model, cohort), population in frame.groupby(["model", "cohort"], sort=True)
            for metadata, group in _distance_groups(population, distance_max_separate)
        ]
    )
    assert result.psms.sum() == len(frame)
    return result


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
        result = _bootstrap_groups(groups, replicates, rng, "backbone")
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


def draw_distances(metrics: pd.DataFrame, models: list[str], width: str, height_mm: float) -> plt.Figure:
    """Draw recall and precision with labelled reference-PSM count backdrops.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Observed distance-bin metrics for all three supplement cohorts.
    models : list of str
        Model keys in legend and drawing order.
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
                point = selected[metric].to_numpy()
                estimable = selected[f"{metric}_interval_status"].eq("estimable").to_numpy()
                low = selected[f"{metric}_lo"].to_numpy()
                high = selected[f"{metric}_hi"].to_numpy()
                color = model_color(model)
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
                        marker=model_marker(model),
                        s=plot_settings.marker_areas["small"],
                        facecolors=color if available else "white",
                        edgecolors=color,
                        linewidths=plot_settings.linewidths["medium"],
                        zorder=6,
                        clip_on=False,
                    )
                regions[axis].append(np.column_stack((positions, np.fmin(point, low), np.fmax(point, high))))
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
    return figure


def _load_data(config: dict) -> pd.DataFrame:
    outcomes = pd.read_parquet(config["outcomes"], columns=[*KEYS, "seq_il"])
    assert set(outcomes.cohort) == set(COHORTS)
    scores = pd.concat(
        [align_scores(pd.read_parquet(path), outcomes, model) for model, path in config["scores"].items()],
        ignore_index=True,
    )
    similarity = pd.read_parquet(config["similarity"], columns=["seq_il", *RELATIVES])
    nearest = pd.read_parquet(Path(config["output"]) / "nearest_training.parquet")
    assert set(scores.seq_il) == set(similarity.seq_il) == set(nearest.seq_il)
    data = scores.merge(similarity, on="seq_il", how="left", validate="many_to_one")
    data = data.merge(nearest, on="seq_il", how="left", validate="many_to_one")
    assert len(data) == len(scores)
    assert data.exact.eq(data.distance_min.eq(0)).all()
    assert data.loc[~data.exact, "edit1"].eq(data.loc[~data.exact, "distance_min"].eq(1)).all()
    return data


@app.command()
def analyze(config_path: Path) -> None:
    """Write paired subset and edit-distance metrics with confidence intervals.

    Parameters
    ----------
    config_path : pathlib.Path
        Workflow YAML naming saved mass scores, training-relative flags, distances
        and the output directory. Run from the repository root.
    """
    config = yaml.safe_load(config_path.read_text())
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    configure_logging(output / "report.log")
    data = _load_data(config)
    distance_max_separate = config["distance"]["distance_max_separate"]
    intervals = confidence_intervals(
        data, config["bootstrap"]["replicates"], config["bootstrap"]["seed"], distance_max_separate
    )
    subsets = _attach_intervals(subset_metrics(data), intervals)
    distances = _attach_intervals(distance_metrics(data, distance_max_separate), intervals)
    subsets.to_csv(output / "subset_metrics.csv", index=False)
    distances.to_csv(output / "edit_distance_metrics.csv", index=False)
    subsets.loc[subsets.subset.eq("all")].to_csv(output / "cohort_metrics.csv", index=False)
    methods = {
        "models": [MODEL_DISPLAY[model] for model in config["scores"]],
        "inputs": {name: config[name] for name in ("outcomes", "scores", "similarity", "training_backbones")},
        "distance": "Exact minimum unit-cost Levenshtein distance to every AlphaNovo training backbone; identical reference PSM bins for both models, not distance to InstaNovo+ training. I/L collapsed; modifications ignored for proximity only. Cached exact and one-edit relationships reused after membership and witness verification.",
        "correctness": "Current benchmark Novor mass alignment, cumulative difference <0.5 Da and residue difference <0.1 Da, including reference and predicted modifications.",
        "precision": "Matched PSMs / emitted predictions; no score threshold; unknown-token predictions discarded under the benchmark rule.",
        "recall": "Matched PSMs / all reference PSMs in the subset or bin.",
        "subsets": "Overlapping training-relative categories; present and absent populations reported separately. Nested relatives require contiguous containment and shorter/longer >=0.8.",
        "empty_subsets": "Zero PSMs and undefined rates. Nonempty subsets with zero emissions retain precision=1 under the benchmark convention.",
        "distance_bins": f"Integer distances through {distance_max_separate} remain separate; all distances >{distance_max_separate} are pooled before calculating rates and bootstrap intervals. Saved nearest-training distances remain exact.",
        "bars": "All reference PSMs in each distance bin; labels give their counts. Gray-bar scales are independent of metric scales.",
        "bootstrap": {**config["bootstrap"], "confidence_level": 0.95, "resampling_unit": "backbone"},
        "uncertainty": "95% percentile intervals from paired I/L-normalized backbone-cluster bootstrap within each cohort. Every PSM for a sampled backbone receives its multiplicity; models, overlapping subsets and distance bins share draws. Rates remain PSM-weighted. No hypothesis tests or simultaneous coverage adjustment.",
        "unavailable_intervals": "Bounds are NaN for empty subsets, fewer than two backbones, constant bootstrap estimates or undefined bootstrap denominators. Hollow markers retain these point estimates without implying zero uncertainty.",
    }
    (output / "methods.json").write_text(json.dumps(methods, indent=2) + "\n")
    logger.info("Saved {} subset estimates and {} cohort-distance bins", len(subsets), len(distances))


@app.command()
def render(config_path: Path) -> None:
    """Render saved estimates and intervals without repeating the bootstrap.

    Parameters
    ----------
    config_path : pathlib.Path
        Workflow YAML naming the output directory, models and figure dimensions.
    """
    config = yaml.safe_load(config_path.read_text())
    output = Path(config["output"])
    configure_logging(output / "render.log")
    metrics = pd.read_csv(output / "edit_distance_metrics.csv")
    figure = draw_distances(metrics, list(config["scores"]), config["figure"]["width"], config["figure"]["height_mm"])
    save_figure_formats(figure, output, "precision_recall_vs_edit_distance")
    plt.close(figure)


if __name__ == "__main__":
    app()
